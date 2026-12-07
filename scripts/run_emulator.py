#!/usr/bin/env python
"""Federated training on the Quantinuum emulator: several scenarios and seeds in lockstep.

Every (scenario, seed) is one federated run of the compared methods.  The runs advance round by
round together, and the circuits of all runs, clients and methods of a round are submitted at
once, so that they wait in the queue of the emulator once per round.  After the last round the
models of the last rounds are evaluated on the reference profile of the emulator.

Backends
--------
``local``   the gate-level noise model of this repository (the multipliers ``local_scales`` of the scenario)
``aer``     noiseless Aer simulation of the same packed programs (checks the program path)
``nexus``   Quantinuum emulator through Quantinuum Nexus (requires ``qnx login``)

    python scripts/run_emulator.py --backend local --name emulator-local             # prediction of the local model
    python scripts/run_emulator.py --backend nexus --device reimei-SC --rounds 1 --name emulator-syntax-check
    python scripts/run_emulator.py --backend nexus --device reimei-E --name emulator-reimei-E
    python scripts/run_emulator.py --backend nexus --device reimei-E --name emulator-reimei-E-2 --segments 816 --programs-per-job 1

The seeds of the two campaigns are listed in ``qfedqgt/scenarios.py`` (``EMULATOR_CAMPAIGNS``).
The run is resumable: finished jobs are read from the cache and unfinished jobs are re-attached, so
the same command continues an interrupted campaign.  A job that was cancelled, or programs whose jobs failed
three times, end the run with the exit status 76, and ``scripts/emulator_campaign.sh`` then does not
start it again.  Output in ``results/<name>/``: one ``.npz`` per
run, ``summary.json``, the job log and the shot tables (``cache/``), and the run record
``provenance.json`` (which program, when, on which device; shown when the script ends).

With ``--cached-only`` the script never submits a job.  It replays the campaign from the cache and compares
the outcome with the stored result files.  With ``--cached-only --rewrite`` it writes the result files anew
instead (used after a result of the cache was replaced, see ``scripts/nexus_redownload.py``): the duration
and the charged cost of the stored summary are kept, the record ``provenance.json`` of the run on the device
is kept, and the record of the rewriting run is ``provenance-rewrite.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qfedqgt import provenance                                              # noqa: E402
from qfedqgt import scenarios as S                                          # noqa: E402
from qfedqgt.experiment import build, make_methods, scenario_dict           # noqa: E402
from qfedqgt.federated import LocalExecutor, Request, SharedExecutor, run_dict, run_federated   # noqa: E402

METHODS = ("QFedAvg", "QFedFisher", "QFedQGT")


def eval_indices(y: np.ndarray, n_classes: int, per_class: int, block: int = 0) -> np.ndarray:
    """Indices of a class-balanced block of test images: the images ``block * per_class`` to
    ``(block + 1) * per_class - 1`` of every class (wrapping around at the end of a class)."""
    out = []
    for c in range(n_classes):
        pool = np.flatnonzero(y == c)
        out.append(pool[(block * per_class + np.arange(per_class)) % len(pool)])
    return np.sort(np.concatenate(out))


def changed_arrays(path: str, arrays: dict) -> list:
    """Names of the arrays that differ from the stored file ``path`` (all names if the file does not exist)."""
    if not os.path.exists(path):
        return sorted(arrays)
    stored = np.load(path)
    out = sorted(set(stored.files) ^ set(arrays))
    for key, val in arrays.items():
        val = np.asarray(val)
        if key in stored.files and not np.array_equal(stored[key], val, equal_nan=val.dtype.kind == "f"):
            out.append(key)
    return sorted(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=None, choices=sorted(S.SCENARIOS),
                    help="scenarios of the runs (default: those of the experiment that the campaign belongs to)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="seeds of the runs (default: the seeds stored with the campaign, else those of the first campaign)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--backend", default="local", choices=["local", "aer", "nexus"])
    ap.add_argument("--device", default=None, help="Nexus device (default: the emulator of the scenarios)")
    ap.add_argument("--project", default="QFedQGT", help="Nexus project name")
    ap.add_argument("--name", default=None, help="results sub-directory (default: emulator-<backend or device>)")
    ap.add_argument("--rounds", type=int, default=None, help="override the number of rounds (for tests)")
    ap.add_argument("--segments", type=int, default=None,
                    help="circuits packed into one program (default: the value stored with the campaign, else that of the experiment)")
    ap.add_argument("--no-eval", action="store_true", help="skip the evaluation of the final models on the device")
    ap.add_argument("--eval-inputs", type=int, default=None,
                    help="test images used for the evaluation on the device (the same number from every class; "
                         "default: the value of the experiment)")
    ap.add_argument("--programs-per-job", type=int, default=None,
                    help="programs of one Nexus job (default: the value of the experiment)")
    ap.add_argument("--segments-schedule", nargs="*", default=[], metavar="CALL:SEGMENTS",
                    help="change of the packing during a campaign: from the given execution step on (1-based; one step "
                         "per round, then the evaluation), programs hold SEGMENTS circuits")
    ap.add_argument("--separate-runs", action="store_true",
                    help="never pack circuits of different runs into one program (runs can then be added later)")
    ap.add_argument("--timeout", type=float, default=12 * 3600.0,
                    help="seconds to wait for one job; a job that is still queued or running then stays attached, and the next start waits for it again")
    ap.add_argument("--budget", type=float, default=None,
                    help="upper limit of the credits (HQC) of all jobs of the campaign (default: that of the experiment)")
    ap.add_argument("--stall-timeout", type=float, default=600.0,
                    help="seconds without an answer to a request after which the process ends with status 75, so that "
                         "scripts/emulator_campaign.sh starts it again (0: never)")
    ap.add_argument("--cached-only", action="store_true", help="never submit a job; fail if a result is not in the cache")
    ap.add_argument("--rewrite", action="store_true",
                    help="with --cached-only: write the result files anew from the cache instead of comparing them "
                         "with the stored files")
    a = ap.parse_args(argv)
    if a.rewrite and not a.cached_only:
        ap.error("--rewrite requires --cached-only")
    compare = a.cached_only and not a.rewrite          # a replay that compares with the stored result files

    name = a.name or ("emulator-" + ((a.device or "nexus") if a.backend == "nexus" else a.backend))
    out_dir = os.path.join(ROOT, "results", name)
    os.makedirs(out_dir, exist_ok=True)
    # the settings of a campaign (seeds and packing) are stored with its results, so that the same command
    # with only the name of the campaign reproduces it from the cache
    packing_file = os.path.join(out_dir, "packing.json")
    stored = {}
    if os.path.exists(packing_file):
        with open(packing_file) as f:
            stored = json.load(f)
    if a.scenarios is None:
        a.scenarios = list(stored.get("scenarios", S.campaign_scenarios(name)))
    if a.eval_inputs is None:
        a.eval_inputs = S.eval_inputs(a.scenarios[0])
    if a.seeds is None:
        a.seeds = list(stored.get("seeds", S.campaign_seeds(name)))
    experiment = S.experiment_of(a.scenarios[0])
    if a.budget is None:
        a.budget = experiment.get("budget")
    if a.backend == "nexus":
        emulators = sorted({S.SCENARIOS[sc].device for sc in a.scenarios})
        if a.device is None and len(emulators) == 1:
            a.device = emulators[0]
        if emulators != [a.device]:
            ap.error(f"the scenarios {', '.join(a.scenarios)} are defined for {', '.join(emulators)}, not for {a.device}")
    if a.programs_per_job is None:
        a.programs_per_job = experiment["programs_per_job"]
    if stored and not a.segments_schedule and a.segments is None:
        a.segments, a.segments_schedule = stored["segments"], stored["segments_schedule"]
    else:
        a.segments = experiment["segments"] if a.segments is None else a.segments
    if a.backend == "nexus" and not a.cached_only and not stored:
        with open(packing_file, "w") as f:
            json.dump(dict(scenarios=list(a.scenarios), seeds=list(a.seeds), segments=a.segments,
                           segments_schedule=list(a.segments_schedule)), f, indent=1)
    runs = [(sc, seed) for sc in a.scenarios for seed in a.seeds]
    schedule = tuple((int(x.split(":")[0]), int(x.split(":")[1])) for x in a.segments_schedule)
    device_factory, executor = None, LocalExecutor()
    if a.backend in ("aer", "nexus"):
        from qfedqgt.nexus import AerExecutor, DeviceProfile, NexusExecutor

        if a.backend == "aer":
            executor = AerExecutor(segments=a.segments, seed=0, segments_schedule=schedule)
            device_factory = lambda scale, role, k: DeviceProfile("aer", scale, noisy=False)      # noqa: E731
        else:
            executor = NexusExecutor(a.project, os.path.join(out_dir, "cache"), segments=a.segments,
                                     run_name=name, timeout=a.timeout, max_programs_per_job=a.programs_per_job,
                                     segments_schedule=schedule, cached_only=a.cached_only, budget=a.budget,
                                     stall_timeout=a.stall_timeout if a.stall_timeout > 0 and not a.cached_only else None)
            device_factory = lambda scale, role, k, memory_scaled=True, emission_fixed=False: DeviceProfile(   # noqa: E731
                a.device, scale, memory_scaled=memory_scaled, emission_fixed=emission_fixed)

    # -- setup of every run
    setups = []
    for sc_name, seed in runs:
        sc = S.SCENARIOS[sc_name]
        cfg = replace(S.run_config(sc_name), seed=seed)
        if a.rounds is not None:
            cfg = replace(cfg, rounds=a.rounds)
        lrs = {m: S.learning_rates(sc_name)[m] for m in a.methods}
        factory = device_factory
        if device_factory is not None and a.backend == "nexus" and (not sc.memory_scaled or sc.emission_fixed):
            # devices whose multiplier scales the gate faults only (second design of the demonstration)
            factory = lambda scale, role, k, _f=device_factory, _sc=sc: _f(                                # noqa: E731
                scale, role, k, memory_scaled=_sc.memory_scaled, emission_fixed=_sc.emission_fixed)
        model, clients, theta0, ds, eval_device = build(sc, seed, device_factory=factory)
        setups.append(dict(scenario=sc_name, seed=seed, sc=sc, cfg=cfg, lrs=lrs, model=model, clients=clients,
                           theta0=theta0, ds=ds, eval_device=eval_device))
    tail = S.tail(a.scenarios[0])
    parameters = dict(scenarios=a.scenarios, seeds=a.seeds, methods=a.methods,
                      rounds=setups[0]["cfg"].rounds, batch=setups[0]["cfg"].batch,
                      echo_shots=setups[0]["cfg"].echo_shots, eval_shots=setups[0]["cfg"].eval_shots,
                      eval_inputs=a.eval_inputs,
                      shots_per_circuit={s: sorted(set(S.SCENARIOS[s].shots)) for s in a.scenarios},
                      error_rate_multipliers={s: sorted(set(S.SCENARIOS[s].gate_scales)) for s in a.scenarios},
                      learning_rates={s: {m: S.learning_rates(s)[m] for m in a.methods} for s in a.scenarios},
                      segments=a.segments, programs_per_job=a.programs_per_job,
                      segments_schedule=[f"{c}:{v}" for c, v in schedule])
    backend = {}
    if a.backend == "local":
        backend = dict(local_multipliers={s: sorted(set(S.SCENARIOS[s].local_scales or S.SCENARIOS[s].gate_scales))
                                          for s in a.scenarios})

    with provenance.record_run("federated training of several runs in lockstep", entry="scripts/run_emulator.py",
                               executor=executor, backend=backend, parameters=parameters,
                               save_to=os.path.join(out_dir, "provenance-rewrite.json") if a.rewrite else out_dir,
                               replay=compare) as rec:
        if a.rewrite:
            rec.notes.append("the result files were written anew from the cache; nothing was submitted, and the record "
                             "of the run on the device is provenance.json")
        shared = SharedExecutor(executor, parties=len(setups), separate=a.separate_runs)
        results, errors = [None] * len(setups), [None] * len(setups)
        t0 = time.time()
        lock = threading.Lock()
        progress = {}

        def work(i: int) -> None:
            s = setups[i]

            def on_round(r, theta, hist):
                with lock:
                    progress[(i, r)] = {m: hist[m]["acc_exact"][-1] for m in theta}
                    if all((j, r) in progress for j in range(len(setups))):
                        mean = {m: float(np.mean([progress[(j, r)][m] for j in range(len(setups))])) for m in theta}
                        print(f"round {r:3d}  noiseless accuracy, mean over the runs: "
                              + "  ".join(f"{m}={v:.3f}" for m, v in mean.items())
                              + f"  ({time.time() - t0:.0f} s)", flush=True)

            try:
                results[i] = run_federated(s["model"], s["clients"], make_methods(s["lrs"], scenario=s["scenario"]),
                                           s["cfg"], s["theta0"],
                                           s["ds"].X_test, s["ds"].y_test, shared.view(i), None, on_round=on_round)
            except BaseException as exc:          # reported after all threads have stopped
                errors[i] = exc
                shared._barrier.abort()

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(setups))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        failed = [e for e in errors if e is not None]
        if failed:
            first = shared.error or next(e for e in failed if "shared execution stopped" not in str(e))
            raise first

        # -- evaluation of the models of the last rounds on the reference profile of the device,
        #    on a class-balanced subset of the test images (the noiseless accuracy uses all of them)
        #    With ``eval_rotate`` every evaluated round uses its own block of test images, so that the rounds
        #    together cover ``tail`` times as many images.
        evals = {}
        rotate = bool(experiment.get("eval_rotate", False))
        for s in setups:
            n_classes = len(s["sc"].classes)
            per_class = max(1, a.eval_inputs // n_classes)
            rounds = s["cfg"].rounds
            s["eval_rounds"] = list(range(max(1, rounds + 1 - tail), rounds + 1))
            s["eval_idx"] = {r: eval_indices(s["ds"].y_test, n_classes, per_class, j if rotate else 0)
                             for j, r in enumerate(s["eval_rounds"])}
        if not a.no_eval:
            reqs = []
            for i, s in enumerate(setups):
                t = s["model"].template
                for m in a.methods:
                    thetas = results[i][m]["theta"]
                    for r in s["eval_rounds"]:
                        req = Request(s["eval_device"], t, t.angles(s["ds"].X_test[s["eval_idx"][r]], thetas[r]),
                                      s["cfg"].eval_shots, tag="eval", group=i if a.separate_runs else 0)
                        evals[(i, m, r)] = req
                        reqs.append(req)
            executor.run(reqs)

        # -- output (a replay from the cache compares with the stored files instead of overwriting them)
        outcomes, changes = [], []
        summary = dict(name=name, backend=a.backend, device=a.device if a.backend == "nexus" else a.backend,
                       tail=tail, methods=a.methods, runs=[], seconds=time.time() - t0)
        for i, s in enumerate(setups):
            flat = {}
            row = dict(scenario=s["scenario"], seed=s["seed"], learning_rates=s["lrs"], final={})
            for m in a.methods:
                h = results[i][m]
                for key, val in h.items():
                    if isinstance(val, np.ndarray):
                        flat[f"{m}/{key}"] = val
                rounds = sorted(r for (j, mm, r) in evals if j == i and mm == m)
                acc_dev = []
                for r in rounds:
                    phi = evals[(i, m, r)].counts[0] @ s["model"].obs / s["cfg"].eval_shots
                    acc_dev.append(float((s["model"].predict(phi) == s["ds"].y_test[s["eval_idx"][r]]).mean()))
                flat[f"{m}/eval_rounds"] = np.array(rounds)
                flat[f"{m}/acc_device"] = np.array(acc_dev)
                row["final"][m] = dict(accuracy_device=float(np.mean(acc_dev)) if acc_dev else None,
                                       accuracy_noiseless=float(np.mean(h["acc_exact"][-tail:])),
                                       loss_noiseless=float(np.mean(h["loss_exact"][-tail:])))
            path = os.path.join(out_dir, f"{s['scenario']}-seed{s['seed']}.npz")
            if a.rewrite:
                changes.append((os.path.basename(path), changed_arrays(path, flat)))
            outcomes.append(provenance.write_arrays(path, flat, replay=compare))
            rec.outputs.append(path)
            row["scenario_definition"] = scenario_dict(s["sc"])
            row["run"] = run_dict(s["cfg"])
            summary["runs"].append(row)
            print(f"{s['scenario']:22s} seed {s['seed']}  " + "  ".join(
                f"{m}: device {row['final'][m]['accuracy_device'] if row['final'][m]['accuracy_device'] is not None else float('nan'):.3f}"
                f" noiseless {row['final'][m]['accuracy_noiseless']:.3f}" for m in a.methods), flush=True)
        summary["usage"] = dict(n_circuits=getattr(executor, "n_circuits", None), n_shots=getattr(executor, "n_shots", None),
                                n_programs=getattr(executor, "n_programs", None),
                                cost_formula_hqc=getattr(executor, "cost_estimate", None),
                                cost_charged_hqc=getattr(executor, "cost_charged", None))
        if a.backend == "nexus":
            from qfedqgt.nexus import redownloaded

            again = [dict(job=r.get("name"), shots_before=r.get("shots_before"), shots_after=r.get("shots_after"),
                          time=r.get("time")) for r in redownloaded(os.path.join(out_dir, "cache"))]
            if again:           # results of the cache that were first stored with too few shots (scripts/nexus_redownload.py)
                summary["results_downloaded_again"] = again
        path = os.path.join(out_dir, "summary.json")
        if a.rewrite and os.path.exists(path):
            # the duration and the charged cost describe the run on the device and do not follow from the cache
            with open(path) as f:
                stored_summary = json.load(f)
            summary["seconds"] = stored_summary.get("seconds", summary["seconds"])
            summary["usage"]["cost_charged_hqc"] = stored_summary.get("usage", {}).get("cost_charged_hqc")
        outcomes.append(provenance.write_json(path, summary, replay=compare, ignore=("seconds", "cost_charged_hqc")))
        rec.outputs.append(path)
        if a.rewrite:
            for name_, keys in changes:
                if keys:
                    print(f"written anew from the cache: {name_} changed ({', '.join(keys)})", flush=True)
            n_changed = sum(1 for _, keys in changes if keys)
            print(f"written anew from the cache: {len(outcomes)} result files, {n_changed} of the {len(changes)} "
                  "files of the runs changed", flush=True)
        elif a.cached_only:
            n_same = sum(1 for o in outcomes if o == "reproduced")
            print(f"replay from the cache: {n_same} of {len(outcomes)} stored result files are reproduced"
                  + ("" if n_same == len(outcomes) else f" ({len(outcomes) - n_same} written or different)"), flush=True)


def cli(argv=None) -> None:
    """``main`` with the exit status of a run that must not be started again automatically.

    A cancelled job, or programs whose jobs failed repeatedly, raise ``NexusJobFatal``; the process then
    ends with ``FATAL_EXIT_STATUS`` and ``scripts/emulator_campaign.sh`` does not restart the campaign.
    """
    try:
        main(argv)
    except RuntimeError as exc:
        if type(exc).__name__ != "NexusJobFatal":
            raise
        from qfedqgt.nexus import FATAL_EXIT_STATUS
        print(f"STOPPED FOR GOOD: {exc}", flush=True)
        sys.exit(FATAL_EXIT_STATUS)


if __name__ == "__main__":
    cli()
