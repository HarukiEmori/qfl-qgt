"""Calibrated natural-gradient step of QFedQGT (second revision) and the bookkeeping around it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qfedqgt import geometry as geo, sim                       # noqa: E402
from qfedqgt import scenarios as S                             # noqa: E402
from qfedqgt.experiment import make_methods                    # noqa: E402
from qfedqgt.federated import (Client, LocalBackend, LocalExecutor, METHODS, RunConfig, _ClientState,   # noqa: E402
                               _finish_step, _mean_metric, _prepare_step, method_spec, run_dict, run_federated)
from qfedqgt.model import VQC                                  # noqa: E402


class ExactBackend(LocalBackend):
    """Returns the expected counts (outcome probability times shots) in place of sampled counts."""

    def counts(self, template, A, shots, split=1):
        return np.stack([self.probs(template, np.atleast_2d(A)) * (shots // split) for _ in range(split)])


def _setup(n=3, layers=1, n_samples=6, seed=3):
    rng = np.random.default_rng(seed)
    t = sim.layered_ansatz(n, layers)
    model = VQC(t, 2, beta=4.0)
    X = rng.uniform(-1, 1, size=(n_samples, t.n_data))
    y = rng.integers(0, 2, size=n_samples)
    theta = rng.uniform(-0.5, 0.5, size=t.n_params)
    return model, X, y, theta


def _step(model, X, y, theta, name, p, cfg, lr=1.0):
    """Step of one client with global depolarizing noise of strength ``p``, from exact expectation values."""
    client = Client(X, y, ExactBackend(sim.NoiseModel(global_p=p)), shots=1000)
    method = make_methods({name: lr})[0]
    st = _ClientState(theta.copy())
    reqs = _prepare_step(model, client, st, method, cfg, np.random.default_rng(0))
    LocalExecutor().run(reqs)
    _finish_step(model, client, st, method, cfg)
    return st.theta - theta, st


def test_calibrated_step_does_not_depend_on_the_noise():
    """Theorem (noise-invariant update): the step of QFedQGT equals the natural-gradient step of the noiseless model."""
    model, X, y, theta = _setup()
    cfg = RunConfig(batch=len(y), echo_shots=1000, metric_fixed=True, metric_inputs=len(y))
    G = _mean_metric(model, X, theta)
    exact = -np.linalg.solve(G + 0.05 * np.eye(len(theta)), model.gradient_exact(X, y, theta))
    N = model.template.dim
    for p in (0.0, 0.3, 0.6, 0.85):
        step, st = _step(model, X, y, theta, "QFedQGT", p, cfg)
        assert np.allclose(step, exact, atol=1e-9), p
        assert abs(st.alpha_hat - (1 - p)) < 1e-9 and abs(st.p_hat - p) < 1e-9
        # attenuation from the purity alone: the same step under global depolarizing noise
        step_purity, _ = _step(model, X, y, theta, "QFedQGT-purity", p, cfg)
        assert np.allclose(step_purity, exact, atol=1e-9)


def test_step_of_the_bures_metric_alone_is_longer_by_one_over_chi():
    model, X, y, theta = _setup()
    cfg = RunConfig(batch=len(y), echo_shots=1000, metric_fixed=True, metric_inputs=len(y))
    N = model.template.dim
    p = 0.6
    # the rule of the first revision evaluates the loss derivative at the measured features; a loss derivative that
    # does not depend on the features isolates the factor of the preconditioner
    calibrated, _ = _step(model, X, y, theta, "QFedQGT", p, cfg)
    method = make_methods({"QFedQGT": 1.0})[0]
    bures = type(method)(name="b", precond="bures", weights="invvar", lr=1.0, features="calibrated", attenuation="polarization")
    client = Client(X, y, ExactBackend(sim.NoiseModel(global_p=p)), shots=1000)
    st = _ClientState(theta.copy())
    reqs = _prepare_step(model, client, st, bures, cfg, np.random.default_rng(0))
    LocalExecutor().run(reqs)
    _finish_step(model, client, st, bures, cfg)
    assert np.allclose(st.theta - theta, calibrated / geo.chi(p, N), atol=1e-9)
    assert abs(1 / geo.chi(p, N) - (1 + 2 * p / (N * (1 - p)))) < 1e-12


def test_plain_gradient_is_attenuated():
    model, X, y, theta = _setup()
    cfg = RunConfig(batch=len(y), echo_shots=1000)
    p = 0.5
    client = Client(X, y, ExactBackend(sim.NoiseModel(global_p=p)), shots=1000)
    counts = client.device.counts(model.template, model.gradient_angles(X, theta), 1000)[0]
    phi, J = model.per_sample_jacobian(counts, len(y), 1000)
    counts0 = ExactBackend(sim.NoiseModel()).counts(model.template, model.gradient_angles(X, theta), 1000)[0]
    phi0, J0 = model.per_sample_jacobian(counts0, len(y), 1000)
    assert np.allclose(phi, (1 - p) * phi0, atol=1e-12) and np.allclose(J, (1 - p) * J0, atol=1e-12)


def test_rules_of_the_first_revision_keep_their_name_in_its_scenarios():
    assert method_spec("QFedQGT", "emulator2_iid") == METHODS["QFedQGT-r1"]
    assert method_spec("QFedQGT@0.1", "shots_and_noise") == METHODS["QFedQGT-r1"]
    assert method_spec("QFedQGT", "demonstration") == METHODS["QFedQGT"]
    assert method_spec("QFedQGT") == METHODS["QFedQGT"]
    assert "demonstration" not in __import__("qfedqgt.federated", fromlist=["x"]).FIRST_REVISION_SCENARIOS
    assert METHODS["QFedQGT"] == dict(precond="qgt", weights="invvar", features="calibrated", attenuation="polarization")
    # run configurations of the first revision are written as before
    assert "metric_fixed" not in run_dict(S.EMULATOR2_RUN) and "record_data" not in run_dict(S.EMULATOR2_RUN)
    assert run_dict(S.DEMO_RUN)["metric_fixed"] is True and run_dict(S.DEMO_RUN)["record_data"] is True


def test_recorded_data_have_the_documented_shapes():
    model, X, y, theta = _setup(n=2, n_samples=12)
    K, B, T = 3, 4, 3
    clients = [Client(X[4 * k:4 * k + 4], y[4 * k:4 * k + 4], LocalBackend(sim.NoiseModel(global_p=0.1 + 0.2 * k), seed=k), shots=8)
               for k in range(K)]
    cfg = RunConfig(rounds=T, batch=B, echo_shots=10, metric_fixed=True, record_data=True)
    out = run_federated(model, clients, make_methods({"QFedQGT": 0.1, "QFedAvg": 0.5}), cfg, theta, X, y)
    d, C = model.template.n_params, 2
    for name in ("QFedQGT", "QFedAvg"):
        h = out[name]
        assert h["deltas"].shape == (T, K, d) and h["features"].shape == (T, K, B, C)
        assert h["jacobians"].shape == (T, K, B, d, C) and h["batches"].shape == (T, K, B)
    assert np.isfinite(out["QFedQGT"]["alpha_hat"]).all() and np.isnan(out["QFedAvg"]["alpha_hat"]).all()
    # the first round of the precision-weighted rule only collects the reports
    assert np.allclose(out["QFedQGT"]["theta"][1], out["QFedQGT"]["theta"][0])
    # without the flag the history has the keys of the first revision
    plain = run_federated(model, clients, make_methods({"QFedAvg": 0.5}), RunConfig(rounds=1, batch=B), theta, X, y)
    assert "deltas" not in plain["QFedAvg"]
