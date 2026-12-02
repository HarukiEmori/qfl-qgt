#!/usr/bin/env python
"""Check of the convergence theorem in the design of the demonstration (local gate-level model).

Theorem 3 of the paper bounds the averaged squared gradient of the objective by an optimization term that
decreases with the number of rounds and a statistical term proportional to the variance of the aggregate,

    S = sum_k w_k^2 sigma_k^2 .

The theorem assumes unbiased directions.  The script therefore uses the exact loss derivative of the noiseless
model, so that the gradient estimate is linear in the measured Jacobian (rules ``QFedQGT-exact-u`` and
``QFedQGT-data-exact-u``); the Jacobians are measured with shots on the devices of the gate-level model.  It
runs the calibrated natural-gradient update with two aggregation rules, the precision weights and the data
shares, for several numbers of shots per circuit, all with the same step size, and records for every run

    * the squared gradient of the noiseless objective, averaged over the last rounds, and
    * the variance S of the aggregated direction, averaged over the same rounds, computed from the variances
      that the clients reported and the weights that the server used.

The stored result (40 rounds, step size 0.05, eight seeds) shows two things.  The variance S of the aggregate is
smaller with the precision weights than with the data shares for every number of shots, by a factor between 1.3
(128 shots) and 3.1 (4 shots), as Theorem 2 states for the exact precisions.  The squared gradient of the late
rounds lies between 0.010 and 0.016 for both rules and all numbers of shots, with standard errors of 0.002 to
0.004, and does not resolve the statistical term of the bound: after 40 rounds the optimization term still
dominates.  The paper therefore does not use this run as a test of Theorem 3.

    python scripts/convergence_check.py --workers 12       # writes results/convergence-check.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import sys                                                        # noqa: E402
import warnings                                                   # noqa: E402
from concurrent.futures import ProcessPoolExecutor                # noqa: E402
from dataclasses import replace                                   # noqa: E402

import numpy as np                                                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qfedqgt import scenarios as S                                # noqa: E402
from qfedqgt.experiment import build, make_methods                # noqa: E402
from qfedqgt.federated import LocalExecutor, run_federated        # noqa: E402

RULES = ("QFedQGT-exact-u", "QFedQGT-data-exact-u")
SHOTS = (4, 8, 16, 32, 64, 128)
SEEDS = tuple(range(300, 308))
ROUNDS, LATE, LR = 40, 20, 0.05


def _run(args):
    shots, rule, seed = args
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    base = S.SCENARIOS["demonstration"]
    sc = replace(base, shots=(shots,) * base.n_clients)
    cfg = replace(S.run_config("demonstration"), rounds=ROUNDS, record_data=False, seed=seed)
    model, clients, theta0, ds, _ = build(sc, seed)
    h = run_federated(model, clients, make_methods({rule: LR}, scenario=sc.name), cfg, theta0, ds.X_test, ds.y_test,
                      LocalExecutor(), None)[rule]
    X = np.concatenate([c.X for c in clients]); y = np.concatenate([c.y for c in clients])
    thetas = h["theta"]                                               # (T + 1, d); theta[r] after round r
    grad2 = [float(np.sum(model.gradient_exact(X, y, thetas[r]) ** 2)) for r in range(ROUNDS - LATE, ROUNDS)]
    w = np.asarray(h["weights"])[ROUNDS - LATE:]                      # weights used in the rounds
    s2 = np.asarray(h["sigma2"])[ROUNDS - LATE:] / LR ** 2            # reported variances of the directions
    return dict(shots=shots, rule=rule, seed=seed, grad2=float(np.mean(grad2)), S=float(np.mean((w ** 2 * s2).sum(axis=1))),
                loss=float(np.mean(h["loss_exact"][-LATE:])), accuracy=float(np.mean(h["acc_exact"][-LATE:])))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    tasks = [(m, r, s) for m in SHOTS for r in RULES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        runs = list(pool.map(_run, tasks, chunksize=2))
    rows = []
    for m in SHOTS:
        for r in RULES:
            sel = [x for x in runs if x["shots"] == m and x["rule"] == r]
            row = dict(shots=m, rule=r)
            for key in ("grad2", "S", "loss", "accuracy"):
                v = np.array([x[key] for x in sel])
                row[key] = float(v.mean()); row[key + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
            rows.append(row)
            print(f"{m:4d} shots  {r:13s}  S = {row['S']:8.3f} +- {row['S_se']:.3f}   |grad F|^2 = {row['grad2']:.4f} +- {row['grad2_se']:.4f}"
                  f"   loss {row['loss']:.3f}   accuracy {row['accuracy']:.3f}")
    out = dict(scenario="demonstration", rounds=ROUNDS, late_rounds=LATE, step_size=LR, seeds=list(SEEDS), rows=rows, runs=runs)
    path = os.path.join(ROOT, "results", "convergence-check.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("written", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
