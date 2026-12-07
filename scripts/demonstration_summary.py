#!/usr/bin/env python
"""Analysis of the demonstration (scenario ``demonstration2``): accuracies and the check of the update rule.

Input: the result files ``results/<name>/<scenario>-seed<seed>.npz`` of a campaign of
``scripts/run_emulator.py`` (on the emulator, or with ``--backend local`` in the gate-level model).

1. Accuracy.  Final test accuracy of every method measured on the device, and the accuracy of the noiseless
   circuit with the trained parameters for every round; means and standard errors over the seeds, and the paired
   differences between QFedQGT and the other methods.
2. Update rule (Theorem 1 of the paper).  Every client records the features and the Jacobian that it measured.
   For every round and client the script computes, with the exact loss derivative ``u`` of the noiseless model
   for the same minibatch, three directions from the measured Jacobian ``J_k``:

       plain gradient              J_k^T u
       Bures metric alone          (G_k + kappa_k eps)^-1 J_k^T u,           G_k = kappa_k G
       both parts of the tensor    chi_k (G_k + kappa_k eps)^-1 J_k^T u,     chi_k = kappa_k / alpha_k

   and compares each with the direction of the noiseless circuit (``J^T u`` for the plain gradient and
   ``(G + eps)^-1 J^T u`` for the other two).  The comparison is the least-squares slope
   ``sum <d_k, d> / sum <d, d>`` over the rounds and the clients of a group, computed for every seed.
   The factors ``kappa_k`` (from the purity) and ``alpha_k`` (from the polarization of the measured qubits after
   the echo) are those that the client estimated in the same round.  The directions are linear in the measured
   data, so that the comparison has no bias from the nonlinearity of the loss.
3. Attenuation of the features: slope of the measured features against the features of the noiseless circuit,
   for all features together and for every feature (readout qubit) separately.
4. Weights of the server and the efficiency of averaging (Theorem 2).

    python scripts/demonstration_summary.py --name demonstration-H2-2E          # demonstration on the emulator
    python scripts/demonstration_summary.py --name demonstration-H2-2E-local    # the same runs in the gate-level model

Output: ``results/<name>-summary.json`` (compared with the stored file when ``--check`` is given).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qfedqgt import geometry as geo                       # noqa: E402
from qfedqgt import scenarios as S                        # noqa: E402
from qfedqgt.experiment import build                      # noqa: E402
from qfedqgt.federated import _mean_metric                # noqa: E402

METHODS = ("QFedAvg", "QFedFisher", "QFedQGT")
SCENARIO = "demonstration2"       # set by main() to the scenario of the campaign
EPS = 0.05


def mean_se(x) -> tuple:
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def load(name: str) -> dict:
    """{seed: {key: array}} of a campaign folder."""
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", name, f"{SCENARIO}-seed*.npz"))):
        seed = int(os.path.basename(path).split("seed")[1].split(".")[0])
        out[seed] = dict(np.load(path))
    return out


def accuracy(runs: dict, tail: int) -> dict:
    res = dict(seeds=sorted(runs), device={}, noiseless={}, curves={}, difference={})
    for m in METHODS:
        dev = [float(np.mean(runs[s][f"{m}/acc_device"])) for s in sorted(runs) if f"{m}/acc_device" in runs[s]
               and len(runs[s][f"{m}/acc_device"])]
        ex = np.array([runs[s][f"{m}/acc_exact"] for s in sorted(runs)])            # (seeds, T + 1)
        res["noiseless"][m] = dict(per_seed=ex[:, -tail:].mean(axis=1).tolist())
        res["noiseless"][m]["mean"], res["noiseless"][m]["se"] = mean_se(res["noiseless"][m]["per_seed"])
        res["curves"][m] = dict(mean=ex.mean(axis=0).tolist(), se=(ex.std(axis=0, ddof=1) / np.sqrt(len(ex))).tolist())
        if dev:
            res["device"][m] = dict(per_seed=dev)
            res["device"][m]["mean"], res["device"][m]["se"] = mean_se(dev)
    for kind in ("device", "noiseless"):
        if "QFedQGT" not in res[kind]:
            continue
        ours = np.array(res[kind]["QFedQGT"]["per_seed"])
        for m in METHODS[:2]:
            d = 100 * (ours - np.array(res[kind][m]["per_seed"]))
            mu, se = mean_se(d)
            res["difference"][f"{kind}:{m}"] = dict(mean=mu, se=se, ratio=mu / se, higher=int((d > 0).sum()),
                                                    lower=int((d < 0).sum()), n=len(d))
    return res


def update_rule(runs: dict) -> dict:
    """Check of Theorem 1 from the recorded Jacobians, and attenuation of the measured features."""
    sc, cfg = S.SCENARIOS[SCENARIO], S.run_config(SCENARIO)
    groups = dict(reference=[k for k, s in enumerate(sc.gate_scales) if s == 1.0],
                  noisy=[k for k, s in enumerate(sc.gate_scales) if s != 1.0])
    rules = ("plain", "bures", "both")
    slope = {g: {r: [] for r in rules} for g in groups}
    feat = {m: {g: [] for g in groups} for m in METHODS}
    feat_q = {m: {g: [] for g in groups} for m in METHODS}       # attenuation of every feature (readout qubit)
    factors = {g: dict(purity=[], alpha=[], alpha_purity=[], kappa=[], chi=[]) for g in groups}
    N = 2 ** sc.n_qubits
    for seed in sorted(runs):
        run = runs[seed]
        model, clients, theta0, ds, _ = build(sc, seed)
        d = model.template.n_params
        # attenuation of the measured features of every method
        for m in METHODS:
            if f"{m}/features" not in run:
                continue
            thetas, F, batches = run[f"{m}/theta"], run[f"{m}/features"], run[f"{m}/batches"]
            C = F.shape[-1]
            num = {g: np.zeros(C) for g in groups}; den = {g: np.zeros(C) for g in groups}
            for r in range(F.shape[0]):
                for g, ks in groups.items():
                    for k in ks:
                        phi = model.features_exact(clients[k].X[batches[r, k]], thetas[r])
                        num[g] += np.sum(F[r, k] * phi, axis=0); den[g] += np.sum(phi * phi, axis=0)
            for g in groups:
                feat[m][g].append(float(num[g].sum() / den[g].sum()))
                feat_q[m][g].append((num[g] / den[g]).tolist())
        m = "QFedQGT"
        if f"{m}/jacobians" not in run:
            continue
        thetas, J, batches = run[f"{m}/theta"], run[f"{m}/jacobians"], run[f"{m}/batches"]
        alpha, kappa = run[f"{m}/alpha_hat"], run[f"{m}/kappa_hat"]
        p_hat = run[f"{m}/p_hat"]
        num = {g: np.zeros(3) for g in groups}; den = {g: np.zeros(3) for g in groups}
        for r in range(J.shape[0]):
            th = thetas[r]
            for g, ks in groups.items():
                for k in ks:
                    c = clients[k]
                    Xb, yb = c.X[batches[r, k]], c.y[batches[r, k]]
                    _, u = model.loss_and_dphi(model.features_exact(Xb, th), yb)       # exact loss derivative (B, C)
                    e_plain = model.gradient_exact(Xb, yb, th)
                    P = geo.regularized_inverse(_mean_metric(model, c.X[: cfg.metric_inputs], th), EPS)
                    e_nat = P @ e_plain
                    g_meas = np.einsum("bdf,bf->d", J[r, k], u) / len(yb)             # measured Jacobian, exact u
                    dirs = (g_meas, P @ g_meas / kappa[r, k], P @ g_meas / alpha[r, k])
                    refs = (e_plain, e_nat, e_nat)
                    for i in range(3):
                        num[g][i] += float(dirs[i] @ refs[i]); den[g][i] += float(refs[i] @ refs[i])
        for g, ks in groups.items():
            for i, rname in enumerate(rules):
                slope[g][rname].append(num[g][i] / den[g][i])
            last = slice(-S.tail(SCENARIO), None)
            factors[g]["purity"].append(float(geo.purity_of_depolarized(p_hat[last][:, ks], N).mean()))
            factors[g]["alpha"].append(float(alpha[last][:, ks].mean()))
            factors[g]["alpha_purity"].append(float((1 - p_hat[last][:, ks]).mean()))
            factors[g]["kappa"].append(float(kappa[last][:, ks].mean()))
            factors[g]["chi"].append(float((kappa[last][:, ks] / alpha[last][:, ks]).mean()))
    out = dict(slope={}, features={}, factors={})
    for g in groups:
        out["slope"][g] = {}
        for rname in rules:
            if slope[g][rname]:
                mu, se = mean_se(slope[g][rname])
                out["slope"][g][rname] = dict(mean=mu, se=se, per_seed=slope[g][rname])
        out["factors"][g] = {k: dict(zip(("mean", "se"), mean_se(v))) for k, v in factors[g].items() if v}
    out["features_by_qubit"] = {}
    for m in METHODS:
        out["features"][m] = {g: dict(zip(("mean", "se"), mean_se(v))) for g, v in feat[m].items() if v}
        out["features_by_qubit"][m] = {}
        for g, v in feat_q[m].items():
            if v:
                arr = np.array(v)                                   # (seeds, C)
                out["features_by_qubit"][m][g] = dict(
                    qubits=list(sc.readout) if sc.readout else list(range(arr.shape[1])),
                    mean=arr.mean(axis=0).tolist(),
                    se=(arr.std(axis=0, ddof=1) / np.sqrt(len(arr))).tolist() if len(arr) > 1 else None)
    return out


def weights(runs: dict) -> dict:
    sc = S.SCENARIOS[SCENARIO]
    ref = [k for k, s in enumerate(sc.gate_scales) if s == 1.0]
    noisy = [k for k, s in enumerate(sc.gate_scales) if s != 1.0]
    tail = S.tail(SCENARIO)
    w_ref, w_noisy, ratio, eff = [], [], [], []
    for seed in sorted(runs):
        run = runs[seed]
        w = run["QFedQGT/weights"][-tail:]
        s2 = run["QFedQGT/sigma2"][-tail:]
        w_ref.append(float(w[:, ref].mean())); w_noisy.append(float(w[:, noisy].mean()))
        ratio.append(float(np.exp(np.mean(np.log(s2[:, noisy]))) / np.exp(np.mean(np.log(s2[:, ref])))))
        if "QFedQGT/alpha_hat" in run:
            a = run["QFedQGT/alpha_hat"][-tail:].mean(axis=0)
            v = np.exp(np.log(s2).mean(axis=0)) * a ** 2                 # variance without calibration
            q = np.full(len(a), 1.0 / len(a))
            eff.append(float((q * a).sum() ** 2 / ((q ** 2 * v).sum() * (a ** 2 / v).sum())))
    out = dict(weight_reference=dict(zip(("mean", "se"), mean_se(w_ref))),
               weight_noisy=dict(zip(("mean", "se"), mean_se(w_noisy))),
               variance_ratio_noisy_to_reference=dict(zip(("mean", "se"), mean_se(ratio))))
    if eff:
        out["efficiency_of_averaging"] = dict(zip(("mean", "se"), mean_se(eff)))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="demonstration-H2-2E", help="campaign folder in results/")
    ap.add_argument("--check", action="store_true", help="compare with the stored summary instead of writing it")
    a = ap.parse_args(argv)
    global SCENARIO
    SCENARIO = S.campaign_scenarios(a.name)[0]
    runs = load(a.name)
    if not runs:
        sys.exit(f"no result files in results/{a.name}")
    res = dict(name=a.name, scenario=SCENARIO, tail=S.tail(SCENARIO), accuracy=accuracy(runs, S.tail(SCENARIO)),
               update_rule=update_rule(runs), weights=weights(runs))
    acc = res["accuracy"]
    print(f"{a.name}: {len(runs)} seeds")
    for kind in ("device", "noiseless"):
        if acc[kind]:
            print(f"  final accuracy ({kind}): " + "  ".join(f"{m} {acc[kind][m]['mean']:.3f} ± {acc[kind][m]['se']:.3f}" for m in METHODS if m in acc[kind]))
    for key, v in acc["difference"].items():
        print(f"  QFedQGT minus {key}: {v['mean']:+.1f} ± {v['se']:.1f} points ({v['ratio']:.1f} standard errors; higher in {v['higher']} of {v['n']} seeds)")
    ur = res["update_rule"]
    for g, v in ur["slope"].items():
        print(f"  update of the {g} clients relative to the noiseless update: " + "  ".join(f"{k} {x['mean']:.3f} ± {x['se']:.3f}" for k, x in v.items()))
    for g, v in ur["factors"].items():
        print(f"  factors of the {g} clients: " + "  ".join(f"{k} {x['mean']:.3f}" for k, x in v.items()))
    for m, v in ur["features"].items():
        print(f"  measured features against noiseless features, {m}: " + "  ".join(f"{g} {x['mean']:.3f} ± {x['se']:.3f}" for g, x in v.items()))
    for g, x in ur["features_by_qubit"].get("QFedQGT", {}).items():
        print(f"  the same for every readout qubit {x['qubits']}, QFedQGT, {g}: " + "  ".join(f"{v:.3f}" for v in x["mean"]))
    print("  weights:", json.dumps(res["weights"]))
    path = os.path.join(ROOT, "results", f"{a.name}-summary.json")
    if a.check:
        with open(path) as f:
            stored = json.load(f)
        same = json.dumps(stored, sort_keys=True) == json.dumps(json.loads(json.dumps(res)), sort_keys=True)
        print("the stored summary is reproduced" if same else "THE STORED SUMMARY DIFFERS")
        sys.exit(0 if same else 1)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("written", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
