#!/usr/bin/env python
"""Design of the second demonstration in the local gate-level model: numbers of shots and of rounds.

The scenario ``demonstration2`` (two reference clients, six noisy clients, minibatch of 8 images, square loss)
is run for several pairs of shot numbers (shots per circuit of the reference clients, of the noisy clients).
For every pair and every number of rounds the step size of every method is selected on the tuning seeds,
and the methods are compared on the design seeds.  Neither set of seeds is used in the demonstration on the
emulator.

    python scripts/demonstration2_design.py --workers 12     # writes results/demonstration2-design.json
    python scripts/demonstration2_design.py --variants       # writes results/demonstration2-variants.json

With ``--variants`` the script compares QFedQGT with two variants, the natural gradient without the calibration
(``QNG+data``) and QFedQGT with data shares in place of the precision weights (``QFedQGT-data``), for the shot
numbers of the demonstration and for equal shot numbers.

Output: for every pair of shot numbers and every number of rounds the selected step sizes and the final test
accuracy (evaluation on the reference device, all test images, mean over the last rounds) of every design seed
and method.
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

SCENARIO = "demonstration2"
METHODS = ("QFedAvg", "QFedFisher", "QFedQGT")
# shots per circuit of the reference clients and of the noisy clients; the first pair is that of the demonstration
SHOTS = ((64, 4), (64, 8), (64, 16), (64, 64), (16, 16))
ROUNDS = (10, 15, 20)      # numbers of rounds at which the methods are compared (one run of max(ROUNDS) rounds)
VARIANTS = ("QNG+data", "QFedQGT-data", "QFedQGT")       # the last entry is the reference of the differences
VARIANT_SHOTS = ((64, 4), (16, 16))


def _run(args):
    shots, seed, method, lr = args
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    base = S.SCENARIOS[SCENARIO]
    n_ref = sum(1 for s in base.gate_scales if s == 1.0)
    sc = replace(base, shots=(shots[0],) * n_ref + (shots[1],) * (base.n_clients - n_ref))
    cfg = replace(S.run_config(SCENARIO), record_data=False, rounds=max(ROUNDS))
    h = simulate(sc, {method: lr}, cfg, seed)[method]
    acc = np.asarray(h["acc_shots"], float)                        # accuracy on the reference device after every round
    tail = S.tail(SCENARIO)
    return shots, seed, method, lr, [float(acc[T - tail + 1:T + 1].mean()) for T in ROUNDS]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--variants", action="store_true", help="compare QFedQGT with its variants instead of the three methods")
    a = ap.parse_args(argv)
    global METHODS, SHOTS
    if a.variants:
        METHODS, SHOTS = VARIANTS, VARIANT_SHOTS
    tune = [(m, s, meth, lr) for m in SHOTS for s in S.DEMO2_TUNING_SEEDS for meth in METHODS
            for lr in S.grid(meth, SCENARIO)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        res = list(pool.map(_run, tune, chunksize=4))
    selected = {}
    for m in SHOTS:
        for ti, T in enumerate(ROUNDS):
            for meth in METHODS:
                score = {lr: float(np.mean([r[4][ti] for r in res if r[0] == m and r[2] == meth and r[3] == lr]))
                         for lr in S.grid(meth, SCENARIO)}
                selected[(m, T, meth)] = (max(score, key=score.get), score)
    design = sorted({(m, s, meth, selected[(m, T, meth)][0]) for m in SHOTS for T in ROUNDS for meth in METHODS
                     for s in S.DEMO2_DESIGN_SEEDS})
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        runs = list(pool.map(_run, design, chunksize=4))
    out = dict(scenario=SCENARIO, tuning_seeds=list(S.DEMO2_TUNING_SEEDS), design_seeds=list(S.DEMO2_DESIGN_SEEDS),
               rounds=list(ROUNDS), candidates=[])
    for m in SHOTS:
        for ti, T in enumerate(ROUNDS):
            lrs = {meth: selected[(m, T, meth)][0] for meth in METHODS}
            acc = {meth: [r[4][ti] for r in sorted(runs, key=lambda r: r[1])
                          if r[0] == m and r[2] == meth and r[3] == lrs[meth]] for meth in METHODS}
            out["candidates"].append(dict(
                shots_reference=m[0], shots_noisy=m[1], rounds=T, step_sizes=lrs,
                tuning={meth: {f"{lr:g}": v for lr, v in selected[(m, T, meth)][1].items()} for meth in METHODS},
                accuracy=acc))
            d = {meth: 100 * (np.array(acc["QFedQGT"]) - np.array(acc[meth])) for meth in METHODS[:2]}
            print(f"shots {m[0]:3d}/{m[1]:<3d} T={T}: " + "  ".join(f"{meth} {np.mean(acc[meth]):.3f} (lr {lrs[meth]:g})" for meth in METHODS)
                  + "  | QFedQGT minus: " + "  ".join(f"{meth} {d[meth].mean():+.1f} +- {d[meth].std(ddof=1) / np.sqrt(len(d[meth])):.1f}" for meth in d),
                  flush=True)
    path = os.path.join(ROOT, "results", "demonstration2-variants.json" if a.variants else "demonstration2-design.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("written", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
