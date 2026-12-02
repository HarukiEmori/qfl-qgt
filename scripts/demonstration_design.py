#!/usr/bin/env python
"""Design of the demonstration in the local gate-level model: dependence on the number of shots.

The scenario ``demonstration`` (two reference clients, six clients with the matched multiplier of the local model,
minibatch of 8 images, 10 rounds) is run with 8, 16 and 64 shots per circuit for all clients.  For every number of
shots the step size of every method is selected on the tuning seeds, and the methods are compared on the design
seeds.  Neither set of seeds is used in the demonstration on the emulator.

    python scripts/demonstration_design.py --workers 12     # writes results/demonstration-design.json

Output: for every number of shots the selected step sizes and the final test accuracy (evaluation on the reference
device, all test images, mean over the last rounds) of every design seed and method.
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
from qfedqgt.experiment import simulate                           # noqa: E402

METHODS = ("QFedAvg", "QFedFisher", "QFedQGT")
SHOTS = (8, 16, 64)


def _run(args):
    shots, seed, method, lr = args
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    base = S.SCENARIOS["demonstration"]
    sc = replace(base, shots=(shots,) * base.n_clients)
    cfg = replace(S.run_config("demonstration"), record_data=False)
    h = simulate(sc, {method: lr}, cfg, seed)[method]
    return shots, seed, method, lr, float(np.mean(h["acc_shots"][-S.tail("demonstration"):]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    tune = [(m, s, meth, lr) for m in SHOTS for s in S.DEMO_TUNING_SEEDS for meth in METHODS for lr in S.grid(meth)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        res = list(pool.map(_run, tune, chunksize=4))
    out = dict(scenario="demonstration", tuning_seeds=list(S.DEMO_TUNING_SEEDS), design_seeds=list(S.DEMO_DESIGN_SEEDS),
               candidates=[])
    selected = {}
    for m in SHOTS:
        for meth in METHODS:
            score = {lr: float(np.mean([r[4] for r in res if r[0] == m and r[2] == meth and r[3] == lr])) for lr in S.grid(meth)}
            selected[(m, meth)] = (max(score, key=score.get), score)
    design = [(m, s, meth, selected[(m, meth)][0]) for m in SHOTS for s in S.DEMO_DESIGN_SEEDS for meth in METHODS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        runs = list(pool.map(_run, design, chunksize=4))
    for m in SHOTS:
        acc = {meth: [r[4] for r in sorted(runs, key=lambda r: r[1]) if r[0] == m and r[2] == meth] for meth in METHODS}
        out["candidates"].append(dict(shots=m, step_sizes={meth: selected[(m, meth)][0] for meth in METHODS},
                                      tuning={meth: {f"{lr:g}": v for lr, v in selected[(m, meth)][1].items()} for meth in METHODS},
                                      accuracy=acc))
        d = {meth: 100 * (np.array(acc["QFedQGT"]) - np.array(acc[meth])) for meth in METHODS[:2]}
        print(f"{m:3d} shots: " + "  ".join(f"{meth} {np.mean(acc[meth]):.3f}" for meth in METHODS) + "  | QFedQGT minus: "
              + "  ".join(f"{meth} {d[meth].mean():+.1f} +- {d[meth].std(ddof=1) / np.sqrt(len(d[meth])):.1f}" for meth in d))
    path = os.path.join(ROOT, "results", "demonstration-design.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("written", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
