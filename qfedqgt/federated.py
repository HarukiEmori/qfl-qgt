"""Federated training loop, local updates, and aggregation rules.

One protocol serves every backend.  A client only sees measurement counts, and the
server only sees what the clients report.  All circuits of a training step are first
collected as :class:`Request` objects and then handed to an *executor*, so that an
emulator can run the circuits of all clients and all compared methods in a few jobs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo
from . import sim
from .model import VQC

__all__ = ["Request", "LocalBackend", "LocalExecutor", "SharedExecutor", "Client", "Method", "RunConfig", "METHODS",
           "method_spec", "run_dict", "step_scale", "minibatch_indices", "FIRST_REVISION_SCENARIOS",
           "run_federated", "random_effects_weights", "between_client_variance", "fisher_aggregate",
           "efficiency_ratio"]


# --------------------------------------------------------------------------- execution
@dataclass
class Request:
    """A batch of circuits sharing one template, to be run on one device.

    ``counts`` is filled by the executor with an array of shape (split, C, D): the
    outcome counts of ``split`` disjoint groups of ``shots / split`` shots.
    Circuits of requests with different ``group`` values are never packed into the same
    program, so that the programs of one federated run do not depend on the other runs
    that are executed with it.
    """
    device: object
    template: sim.Template
    A: np.ndarray
    shots: int
    split: int = 1
    tag: str = ""
    counts: np.ndarray | None = None
    group: int = 0

    @property
    def n_circuits(self) -> int:
        return self.A.shape[0]


class LocalBackend:
    """Exact simulation of the outcome distribution followed by multinomial sampling."""

    def __init__(self, noise: sim.NoiseModel | None = None, seed: int = 0):
        self.noise = noise or sim.NoiseModel()
        self.rng = np.random.default_rng(seed)

    def probs(self, template: sim.Template, A: np.ndarray) -> np.ndarray:
        if self.noise.is_noiseless:
            return np.abs(sim.statevector(template, A)) ** 2
        return sim.probabilities(sim.density(template, A, self.noise), self.noise, template.n)

    def counts(self, template: sim.Template, A: np.ndarray, shots: int, split: int = 1) -> np.ndarray:
        if shots % split:
            raise ValueError("shots must be divisible by split")
        p = self.probs(template, np.atleast_2d(A))
        return np.stack([sim.sample_counts(p, shots // split, self.rng) for _ in range(split)])


class LocalExecutor:
    """Runs every request on the :class:`LocalBackend` stored in ``request.device``."""

    def __init__(self):
        self.n_circuits = 0
        self.n_shots = 0

    def describe(self) -> dict:
        return dict(kind="local simulation (exact outcome distributions of the gate-level noise model, "
                         "multinomial sampling of the shots)")

    def run(self, requests: list) -> None:
        for req in requests:
            req.counts = req.device.counts(req.template, req.A, req.shots, req.split)
            self.n_circuits += req.n_circuits
            self.n_shots += req.n_circuits * req.shots


class SharedExecutor:
    """Lets several federated runs advance in lockstep and executes their circuits together.

    Every run works in its own thread and owns a view (``view(i)``) of this object.  When all
    runs have handed in the requests of their current step, the requests are executed in one
    call of the underlying executor, in the order of the run indices.  The order is fixed so
    that a restarted campaign builds the same programs and finds its results in the cache.
    On an emulator, the circuits of all runs then wait in the queue once per step.

    With ``separate=True`` the circuits of different runs are never packed into the same
    program (``Request.group``), so that runs can be added to or removed from a campaign
    without invalidating the cache.  The default packs the runs together, which gives fewer
    and longer programs; the emulator executes these faster.
    """

    def __init__(self, executor, parties: int, separate: bool = False):
        import threading

        self.executor = executor
        self.parties = parties
        self.separate = separate
        self._pending = [None] * parties
        self._barrier = threading.Barrier(parties, action=self._flush)
        self.error = None
        self.steps = 0

    def _flush(self) -> None:
        requests = [req for part in self._pending for req in part]
        self._pending = [None] * self.parties
        try:
            self.executor.run(requests)
        except BaseException as exc:      # the barrier breaks and every run stops
            self.error = exc
            raise
        self.steps += 1

    def view(self, index: int) -> "_SharedView":
        return _SharedView(self, index)


class _SharedView:
    def __init__(self, shared: SharedExecutor, index: int):
        self.shared, self.index = shared, index

    def run(self, requests: list) -> None:
        import threading

        if self.shared.separate:
            for req in requests:
                req.group = self.index
        self.shared._pending[self.index] = list(requests)
        try:
            self.shared._barrier.wait()
        except threading.BrokenBarrierError:
            raise RuntimeError(f"shared execution stopped: {self.shared.error!r}") from self.shared.error

    def __getattr__(self, name):          # usage counters of the underlying executor
        return getattr(self.shared.executor, name)


# --------------------------------------------------------------------------- configuration
@dataclass
class Client:
    X: np.ndarray
    y: np.ndarray
    device: object            # LocalBackend, or a device profile understood by the executor
    shots: int                # shots per circuit (even)
    name: str = ""


@dataclass(frozen=True)
class Method:
    """A federated scheme = local preconditioner + aggregation rule.

    ``precond``: ``"euclid"`` (plain gradient), ``"pure"`` (pure-state quantum natural
    gradient, device independent), ``"bures"`` (natural gradient with the client's own
    Bures metric) or ``"qgt"`` (natural gradient with the client's own Bures metric,
    multiplied by the attenuation ``chi`` of the incompatibility ratio; both parts of the
    mixed-state quantum geometric tensor).
    ``weights``: ``"data"`` (data shares), ``"shots"`` (data share times shots),
    ``"fisher"`` (parameter-wise empirical Fisher average), ``"invvar"`` (inverse
    variance) or ``"re"`` (bias-variance optimal weights with the estimated
    between-client variance).
    ``features``: the loss derivative is evaluated at the ``"measured"`` features, at
    the ``"calibrated"`` features (measured features divided by their attenuation), or at
    the ``"exact"`` features of the noiseless circuit (a check of the theory only).
    ``attenuation``: source of the attenuation of the features, see below.
    """
    name: str
    precond: str
    weights: str
    lr: float
    eps: float = 0.05
    features: str = "measured"   # "calibrated": the loss derivative is evaluated at the features divided by the attenuation
    attenuation: str = "purity"  # attenuation of the features from the echo: "purity" (all-zero frequency) or
                                 # "polarization" (polarization of the measured qubits after the echo)


METHODS = {
    "QFedAvg": dict(precond="euclid", weights="data"),
    "QFedFisher": dict(precond="euclid", weights="fisher"),
    # QFedQGT of the paper: natural gradient calibrated with both parts of the mixed-state quantum geometric tensor
    # (see ``_finish_step``), loss derivative at the calibrated features, weights proportional to the estimated precisions
    "QFedQGT": dict(precond="qgt", weights="invvar", features="calibrated", attenuation="polarization"),
    # variants of QFedQGT: data shares in place of the precisions, and the attenuation of the features from the purity
    "QFedQGT-data": dict(precond="qgt", weights="data", features="calibrated", attenuation="polarization"),
    "QFedQGT-purity": dict(precond="qgt", weights="invvar", features="calibrated", attenuation="purity"),
    # the same update with the exact loss derivative of the noiseless model (unbiased gradient estimate; used by
    # scripts/convergence_check.py to test the convergence theorem under its assumptions)
    "QFedQGT-exact-u": dict(precond="qgt", weights="invvar", features="exact", attenuation="polarization"),
    "QFedQGT-data-exact-u": dict(precond="qgt", weights="data", features="exact", attenuation="polarization"),
    # rules of the first revision of the paper (Bures metric without the calibration; see ``FIRST_REVISION_SCENARIOS``)
    "QFedQGT-r1": dict(precond="bures", weights="re"),
    "QFedAvg-shots": dict(precond="euclid", weights="shots"),
    "QNG+data": dict(precond="pure", weights="data"),
    "Bures+data": dict(precond="bures", weights="data"),
    "Euclid+re": dict(precond="euclid", weights="re"),
    "QFedQGT-invvar": dict(precond="bures", weights="invvar"),
}

# Scenarios of the first revision.  In their results the name "QFedQGT" denotes the rule of that revision, the natural
# gradient with the Bures metric and random-effects weights ("QFedQGT-r1"), so that the stored results stay reproducible.
FIRST_REVISION_SCENARIOS: set = set()          # filled by qfedqgt.scenarios
FIRST_REVISION_RULES = {"QFedQGT": "QFedQGT-r1"}


def method_spec(name: str, scenario: str | None = None) -> dict:
    """Definition of the rule ``name`` (text after "@" is a label), as used in the results of ``scenario``."""
    base = name.split("@")[0]
    if scenario in FIRST_REVISION_SCENARIOS:
        base = FIRST_REVISION_RULES.get(base, base)
    return METHODS[base]


@dataclass
class RunConfig:
    rounds: int = 20
    batch: int = 8
    local_steps: int = 1
    echo_shots: int = 20              # shots of each purity (echo) circuit
    server_lr: float = 1.0
    fisher_delta: float = 0.01        # threshold of the QFedFisher mask
    p_max: float = 0.9                # cap of the estimated depolarizing strength (bounds the preconditioner)
    eval_shots: int = 100
    eval_every: int = 1
    seed: int = 0
    metric_inputs: int = 8            # number of inputs over which the metric is averaged
    metric_fixed: bool = False        # True: the first ``metric_inputs`` local inputs of the client; False: minibatch inputs
    record_data: bool = False         # True: the history also holds the updates, the measured features and their
                                      # Jacobians, and the minibatches of every client
    lagged: bool = True               # weights of round t use the statistics reported up to round t - 1
    smoothing: float = 0.5            # weight of the newest report in the running (log-domain) variances
    lr_halflife: float = 0.0          # > 0: the step size of round t is lr / (1 + (t - 1) / lr_halflife)
    balanced: bool = False            # True: a minibatch holds the same number of images of every class


SECOND_REVISION_FIELDS = ("metric_fixed", "record_data", "lr_halflife", "balanced")
SECOND_DESIGN_RUN_FIELDS = ("lr_halflife", "balanced")        # added with the second design of the demonstration


def step_scale(cfg: "RunConfig", r: int) -> float:
    """Factor of the step sizes of all methods in round ``r`` (1 for a constant step size)."""
    return 1.0 if cfg.lr_halflife <= 0 else 1.0 / (1.0 + (r - 1) / cfg.lr_halflife)


def minibatch_indices(y: np.ndarray, batch: int, balanced: bool, rng: np.random.Generator) -> np.ndarray:
    """Indices of a minibatch of the local labels ``y``, drawn without replacement.

    With ``balanced`` every class contributes ``batch / n_classes`` images (classes with fewer images
    contribute all of them, and a remainder is drawn from all remaining images).
    """
    size = min(batch, len(y))
    if not balanced:
        return rng.choice(len(y), size=size, replace=False)
    classes = np.unique(y)
    per = size // len(classes)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(per, int((y == c).sum())), replace=False)
                          for c in classes])
    if len(idx) < size:
        rest = np.setdiff1d(np.arange(len(y)), idx)
        idx = np.concatenate([idx, rng.choice(rest, size=size - len(idx), replace=False)])
    return rng.permutation(idx)


def run_dict(cfg: RunConfig, omit=SECOND_REVISION_FIELDS) -> dict:
    """``cfg`` as a dictionary.  Fields added in the second revision are left out while they have their default
    values, so that the records of the runs of the first revision are reproduced unchanged.  With
    ``omit=SECOND_DESIGN_RUN_FIELDS`` only the fields of the second design are left out (records of
    ``scripts/run_federated.py``)."""
    from dataclasses import asdict, fields

    out = asdict(cfg)
    defaults = {f.name: f.default for f in fields(RunConfig)}
    for name in omit:
        if out[name] == defaults[name]:
            del out[name]
    return out


# --------------------------------------------------------------------------- aggregation rules
def between_client_variance(updates: np.ndarray, sigma2: np.ndarray, raw: bool = False) -> float:
    """Moment estimate of the between-client variance tau^2 of the client updates.

    With precisions ``a_k = 1 / sigma_k^2`` and ``Q = sum_k a_k |Delta_k - mean_a|^2``,
    ``E[Q] = (K - 1) + tau^2 (A - sum_k a_k^2 / A)`` with ``A = sum_k a_k``; ``sigma_k^2``
    and ``tau^2`` are total (trace) variances of the update vectors.  The estimate is
    truncated at zero unless ``raw`` is set.
    """
    a = 1.0 / np.maximum(sigma2, 1e-300)
    A = a.sum()
    mean = (a[:, None] * updates).sum(axis=0) / A
    Q = float((a * ((updates - mean) ** 2).sum(axis=1)).sum())
    denom = A - (a ** 2).sum() / A
    if denom <= 0:
        return 0.0
    est = (Q - (len(a) - 1)) / denom
    return est if raw else max(0.0, est)


def random_effects_weights(share: np.ndarray, sigma2: np.ndarray, zeta2: float) -> np.ndarray:
    """Minimizer of ``zeta^2 chi^2(w || p) + sum_k w_k^2 sigma_k^2`` on the simplex."""
    w = share / (zeta2 + share * sigma2)
    return w / w.sum()


def efficiency_ratio(share: np.ndarray, sigma2: np.ndarray) -> float:
    """Variance of data-share averaging divided by the minimal variance of a weighted average."""
    return float((share ** 2 * sigma2).sum() * (1.0 / sigma2).sum())


def fisher_aggregate(thetas: np.ndarray, grads: np.ndarray, share: np.ndarray, blocks, delta: float):
    """Parameter-wise empirical-Fisher average of Bhatia and Kais (QFedFisher).

    ``F_kj = g_kj^2`` is min-max normalized inside every layer of every client; parameters
    whose summed Fisher value is below ``delta`` fall back to the data-share average.
    """
    F = grads ** 2
    Fn = np.zeros_like(F)
    for b in blocks:
        b = list(b)
        lo = F[:, b].min(axis=1, keepdims=True)
        hi = F[:, b].max(axis=1, keepdims=True)
        Fn[:, b] = (F[:, b] - lo) / np.maximum(hi - lo, 1e-300)
    Fs = Fn.sum(axis=0)
    avg = (share[:, None] * thetas).sum(axis=0)
    out = np.where(Fs < delta, avg, (Fn * thetas).sum(axis=0) / np.maximum(Fs, 1e-300))
    return out, Fn


# --------------------------------------------------------------------------- client side
def _mean_metric(model: VQC, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Block-diagonal pure-state metric averaged over the inputs."""
    t = model.template
    Q = sim.pure_qgt(t, t.angles(X, theta))
    return geo.block_diagonal(np.real(Q).mean(axis=0), t.blocks)


@dataclass
class _ClientState:
    """Running state of one client for one method."""
    theta: np.ndarray
    sigma2: float = 0.0
    loss: float = 0.0
    grad: np.ndarray | None = None
    echo_hits: float = 0.0        # cumulative echo survival counts (device characterization)
    echo_total: float = 0.0
    echo_z: float = 0.0           # cumulative sum of the outcomes +1/-1 of the measured qubits after the echo
    p_hat: float = np.nan
    kappa_hat: float = 1.0
    alpha_hat: float = np.nan     # attenuation of the features used for the calibration
    features: np.ndarray | None = None    # measured features of the minibatch (B, C)
    jacobian: np.ndarray | None = None    # measured Jacobian of the features (B, d, C)
    batch: np.ndarray | None = None       # indices of the minibatch in the local dataset
    pending: dict = field(default_factory=dict)


def _needs_purity(method: Method) -> bool:
    return method.precond in ("bures", "qgt")


def _prepare_step(model: VQC, client: Client, st: _ClientState, method: Method, cfg: RunConfig,
                  rng: np.random.Generator) -> list:
    """Requests of one local step: purity (echo) circuits and parameter-shift circuits."""
    t = model.template
    idx = minibatch_indices(client.y, cfg.batch, cfg.balanced, rng)
    Xb, yb = client.X[idx], client.y[idx]
    reqs = [Request(client.device, t, model.gradient_angles(Xb, st.theta), client.shots, tag="grad")]
    if _needs_purity(method):
        e = t.echo()
        reqs.append(Request(client.device, e, e.angles(Xb, st.theta), cfg.echo_shots, tag="echo"))
    st.pending = dict(Xb=Xb, yb=yb, reqs=reqs)
    st.batch = idx
    return reqs


def _finish_step(model: VQC, client: Client, st: _ClientState, method: Method, cfg: RunConfig,
                 lr_scale: float = 1.0) -> None:
    """Turn the measured counts into a local update and into the reported statistics.

    ``lr_scale`` multiplies the step size of the method in this round (:func:`step_scale`).
    """
    t = model.template
    lr = method.lr * lr_scale
    d, N = t.n_params, t.dim
    Xb, yb, reqs = st.pending["Xb"], st.pending["yb"], st.pending["reqs"]
    B = len(yb)
    P = np.eye(d)
    if method.precond in ("pure", "bures", "qgt"):
        Xg = client.X[: cfg.metric_inputs] if cfg.metric_fixed else Xb[: cfg.metric_inputs]
        G = _mean_metric(model, Xg, st.theta)
        P = geo.regularized_inverse(G, method.eps)
    if _needs_purity(method):
        c = reqs[1].counts[0]
        st.echo_hits += float(c[:, 0].sum())
        st.echo_total += float(c.sum())
        gamma = st.echo_hits / st.echo_total
        st.p_hat = float(min(geo.depolarizing_from_purity(gamma, N), cfg.p_max))
        st.kappa_hat = float(geo.kappa(st.p_hat, N))
        P = P / st.kappa_hat
        # attenuation of the features: 1 - p_hat from the purity or, for "polarization", the square root of the
        # polarization of the measured qubits after the echo (both equal 1 - p under global depolarizing noise)
        st.echo_z += float((c @ model.obs).sum())
        st.alpha_hat = 1.0 - st.p_hat
        if method.attenuation == "polarization":
            pol = st.echo_z / (st.echo_total * model.obs.shape[1])
            st.alpha_hat = float(max(np.sqrt(max(pol, 0.0)), 1.0 - cfg.p_max))
        if method.precond == "qgt":
            # calibration with the attenuation chi = kappa / alpha of the incompatibility ratio (mean Uhlmann curvature).
            # The step of the Bures metric alone exceeds the noiseless natural gradient by 1 / chi; with chi the
            # preconditioner is chi (G_k + kappa eps)^-1 = (G + eps)^-1 / alpha.
            P = P * (st.kappa_hat / st.alpha_hat)
    scale = 1.0 / st.alpha_hat if (method.features == "calibrated" and _needs_purity(method)) else 1.0
    gb, loss = model.per_sample_gradients(reqs[0].counts[0], yb, client.shots, feature_scale=scale)   # (B, d), (B,)
    if method.features == "exact":
        # loss derivative of the noiseless model at the exact features (a check of the theory, not a rule for a device):
        # the gradient estimate is then linear in the measured Jacobian and unbiased under global depolarizing noise
        _, J = model.per_sample_jacobian(reqs[0].counts[0], B, client.shots)
        loss, u = model.loss_and_dphi(model.features_exact(Xb, st.theta), yb)
        gb = np.einsum("bdf,bf->bd", J, u)
    if cfg.record_data:
        st.features, st.jacobian = model.per_sample_jacobian(reqs[0].counts[0], B, client.shots)
    g = gb.mean(axis=0)
    step = -lr * P @ g
    # within-client variance of the step (shots and minibatch): squared standard error of the mean
    dev = (gb - g) @ P.T
    st.sigma2 += lr ** 2 * float(np.sum(dev ** 2)) / (B * max(B - 1, 1))
    losses = [loss.mean()]
    st.theta = st.theta + step
    st.loss += float(np.mean(losses)) / cfg.local_steps
    st.grad = g
    st.pending = {}


# --------------------------------------------------------------------------- server side
def _aggregate(method: Method, theta: np.ndarray, states: list, share: np.ndarray, shots: np.ndarray,
               blocks, cfg: RunConfig, memory: dict):
    """Server update of one method.

    For the precision-weighted rules the weights are *predictable*: with ``cfg.lagged`` the
    weights applied in a round are computed from the statistics that the clients reported in
    earlier rounds (running averages kept in ``memory``).  The first round then only collects
    statistics and leaves the parameters unchanged (calibration round).
    """
    deltas = np.array([st.theta - theta for st in states])
    sigma2 = np.array([st.sigma2 for st in states])
    zeta2 = np.nan
    if method.weights == "fisher":
        thetas = np.array([st.theta for st in states])
        grads = np.array([st.grad for st in states])
        agg, Fn = fisher_aggregate(thetas, grads, share, blocks, cfg.fisher_delta)
        w = Fn.sum(axis=1) / max(Fn.sum(), 1e-300)        # effective client weights (for the record)
        return theta + cfg.server_lr * (agg - theta), w, sigma2, zeta2
    if method.weights == "data":
        w = share.copy()
        return theta + cfg.server_lr * (w[:, None] * deltas).sum(axis=0), w, sigma2, zeta2
    if method.weights == "shots":
        w = share * shots
        w = w / w.sum()
        return theta + cfg.server_lr * (w[:, None] * deltas).sum(axis=0), w, sigma2, zeta2
    if method.weights not in ("invvar", "re"):
        raise ValueError(method.weights)
    s2_now = np.maximum(sigma2, 1e-300)
    z2_raw = 0.0
    if method.weights == "re":
        z2_raw = between_client_variance(deltas, s2_now, raw=True) * (1.0 - float((share ** 2).sum()))
    if cfg.lagged:
        w = memory.get("w")                     # determined before this round
        zeta2 = memory.get("zeta2", np.nan)
        # running statistics -> weights of the next round.  The variances are averaged in the
        # logarithmic domain and the between-client variance by the median of the untruncated
        # estimates, which keeps single outliers from changing the weights.
        rho = cfg.smoothing
        log_now = np.log(s2_now)
        memory["log_s2"] = log_now if "log_s2" not in memory else (1 - rho) * memory["log_s2"] + rho * log_now
        memory.setdefault("z2_raw", []).append(z2_raw)
        memory["zeta2"] = max(0.0, float(np.median(memory["z2_raw"])))
        memory["w"] = random_effects_weights(share, np.exp(memory["log_s2"]), memory["zeta2"])
        if w is None:                           # calibration round: statistics only
            return theta.copy(), share.copy(), sigma2, np.nan
    else:
        zeta2 = max(0.0, z2_raw)
        w = random_effects_weights(share, s2_now, zeta2)
    return theta + cfg.server_lr * (w[:, None] * deltas).sum(axis=0), w, sigma2, zeta2


def run_federated(model: VQC, clients: list, methods: list, cfg: RunConfig, theta0: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray, executor=None, eval_device=None,
                  verbose: bool = False, on_round=None) -> dict:
    """Run all ``methods`` in lockstep for ``cfg.rounds`` rounds; returns ``{name: history}``.

    Every method starts from ``theta0`` and sees the same minibatches.  The circuits of
    all methods and clients of a step are executed together by ``executor``.
    """
    executor = executor or LocalExecutor()
    K = len(clients)
    sizes = np.array([len(c.y) for c in clients], float)
    share = sizes / sizes.sum()
    shots = np.array([c.shots for c in clients], float)
    t = model.template
    theta = {m.name: theta0.copy() for m in methods}
    carry = {m.name: [(0.0, 0.0, 0.0)] * K for m in methods}  # cumulative echo statistics per client
    memory = {m.name: {} for m in methods}                    # running statistics of the server
    keys = ("round", "acc_exact", "loss_exact", "acc_shots", "weights", "sigma2", "zeta2", "p_hat",
            "kappa_hat", "train_loss", "theta")
    if cfg.record_data:
        keys += ("deltas", "alpha_hat", "features", "jacobians", "batches")
    hist = {m.name: {k: [] for k in keys} for m in methods}
    for m in methods:
        hist[m.name]["theta"].append(theta0.copy())

    def evaluate(r):
        reqs = {}
        if eval_device is not None:
            for m in methods:
                reqs[m.name] = Request(eval_device, t, t.angles(X_test, theta[m.name]), cfg.eval_shots, tag="eval")
            executor.run(list(reqs.values()))
        for m in methods:
            h = hist[m.name]
            h["round"].append(r)
            h["acc_exact"].append(model.accuracy_exact(X_test, y_test, theta[m.name]))
            h["loss_exact"].append(model.loss_exact(X_test, y_test, theta[m.name]))
            if eval_device is not None:
                phi = reqs[m.name].counts[0] @ model.obs / cfg.eval_shots
                h["acc_shots"].append(float((model.predict(phi) == y_test).mean()))
            else:
                h["acc_shots"].append(np.nan)

    evaluate(0)
    for r in range(1, cfg.rounds + 1):
        states = {m.name: [_ClientState(theta[m.name].copy(), echo_hits=carry[m.name][k][0],
                                        echo_total=carry[m.name][k][1], echo_z=carry[m.name][k][2])
                           for k in range(K)] for m in methods}
        for step in range(cfg.local_steps):
            reqs = []
            for m in methods:
                for k, client in enumerate(clients):
                    rng = np.random.default_rng([cfg.seed, r, k, step])   # same minibatches for every method
                    reqs += _prepare_step(model, client, states[m.name][k], m, cfg, rng)
            executor.run(reqs)
            for m in methods:
                for k, client in enumerate(clients):
                    _finish_step(model, client, states[m.name][k], m, cfg, step_scale(cfg, r))
        for m in methods:
            sts = states[m.name]
            new_theta, w, sigma2, zeta2 = _aggregate(m, theta[m.name], sts, share, shots, t.blocks, cfg, memory[m.name])
            if cfg.record_data:
                h = hist[m.name]
                h["deltas"].append(np.array([st.theta - theta[m.name] for st in sts]))     # update of every client
                h["alpha_hat"].append([st.alpha_hat for st in sts])
                h["features"].append(np.array([st.features for st in sts]))
                h["jacobians"].append(np.array([st.jacobian for st in sts]))
                h["batches"].append(np.array([st.batch for st in sts]))
            theta[m.name] = new_theta
            carry[m.name] = [(st.echo_hits, st.echo_total, st.echo_z) for st in sts]
            h = hist[m.name]
            h["weights"].append(w)
            h["sigma2"].append(sigma2)
            h["zeta2"].append(zeta2)
            h["p_hat"].append([st.p_hat for st in sts])
            h["kappa_hat"].append([st.kappa_hat for st in sts])
            h["train_loss"].append(float(np.dot(share, [st.loss for st in sts])))
            h["theta"].append(new_theta.copy())
        if r % cfg.eval_every == 0 or r == cfg.rounds:
            evaluate(r)
            if verbose:
                for m in methods:
                    h = hist[m.name]
                    print(f"[{m.name}] round {r:3d}  acc {h['acc_exact'][-1]:.3f}  loss {h['loss_exact'][-1]:.3f}"
                          f"  w {np.round(h['weights'][-1], 3)}", flush=True)
        if on_round is not None:
            on_round(r, theta, hist)
    out = {}
    for m in methods:
        out[m.name] = {k: np.array(v) for k, v in hist[m.name].items()}
        out[m.name]["method"] = m.name
        out[m.name]["lr"] = m.lr
    out["_usage"] = dict(n_circuits=getattr(executor, "n_circuits", None), n_shots=getattr(executor, "n_shots", None))
    return out
