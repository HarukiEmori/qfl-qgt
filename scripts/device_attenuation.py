#!/usr/bin/env python
"""Attenuation of one-qubit expectation values by the noise of a device, qubit by qubit, on a Quantinuum backend.

For every error-rate multiplier the script runs the circuit of a scenario for a few inputs and random
parameters (forward circuits) and the corresponding echo circuits (the circuit followed by its inverse).
From the forward circuits it estimates, for every qubit, the least-squares coefficient of the measured
``<Z_q>`` with respect to the value of the noiseless circuit, which is the attenuation of that expectation
value.  From the echo circuits it estimates the polarization of every qubit and the frequency of the
all-zero outcome, the two numbers from which a client of QFedQGT estimates its attenuation factors.
The values of the local gate-level model for the same circuits are listed next to the measured ones.

    python scripts/device_attenuation.py --scenario demonstration2 --scales 100 200 300 400
    python scripts/device_attenuation.py --scenario demonstration2 --entangler linear --scales 300 --label linear

Every multiplier is one job.  Requires ``qnx login`` unless every result is already in the cache.
Output: ``results/device-attenuation/<device>-<scenario>[-<label>].json`` and the run record
``...-provenance.json`` (which program, when, on which device).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qfedqgt import data, geometry as geo, provenance, sim           # noqa: E402
from qfedqgt.federated import Request                                 # noqa: E402
from qfedqgt.nexus import DeviceProfile, NexusExecutor                # noqa: E402
from qfedqgt.scenarios import SCENARIOS                               # noqa: E402


def attenuation(measured: np.ndarray, exact: np.ndarray, shots: int):
    """Least-squares coefficient of ``measured`` with respect to ``exact`` for every qubit, its standard error
    from the shot noise, and the reduced chi-square of the fit (about one if a single factor describes the data)."""
    num, den = (measured * exact).sum(axis=0), (exact ** 2).sum(axis=0)
    a = num / den
    var = np.clip(1.0 - measured ** 2, 1e-3, None) / shots            # variance of every estimate of <Z_q>
    se = np.sqrt((var * exact ** 2).sum(axis=0)) / den
    chi2 = (((measured - a * exact) ** 2) / var).sum(axis=0) / max(measured.shape[0] - 1, 1)
    return a, se, chi2


def affine(measured: np.ndarray, exact: np.ndarray, shots: int):
    """Fit ``measured = a * exact + b`` for every qubit: factor ``a``, constant ``b``, and their standard errors
    from the shot noise.  A constant different from zero shows a part of the noise that is not an attenuation."""
    out = []
    for q in range(measured.shape[1]):
        x, y = exact[:, q], measured[:, q]
        X = np.stack([x, np.ones_like(x)], axis=1)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        var = np.clip(1.0 - y ** 2, 1e-3, None) / shots
        inv = np.linalg.inv(X.T @ X)
        cov = inv @ (X.T @ (X * var[:, None])) @ inv
        out.append((float(coef[0]), float(np.sqrt(cov[0, 0])), float(coef[1]), float(np.sqrt(cov[1, 1]))))
    return np.array(out).T              # rows: a, se of a, b, se of b


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="reimei-E")
    ap.add_argument("--scenario", default="demonstration2", choices=sorted(SCENARIOS))
    ap.add_argument("--entangler", default=None, help="override the entangler of the scenario (linear, ring, center)")
    ap.add_argument("--scales", nargs="+", type=float, default=[1, 100, 200, 300, 400])
    ap.add_argument("--memory-scaled", action="store_true",
                    help="multiply the memory error by the multiplier as well (default: as in the scenario)")
    ap.add_argument("--emission-fixed", action="store_true",
                    help="do not multiply the probability of a spontaneous emission (the added gate faults belong "
                         "to the depolarizing part of the error model)")
    ap.add_argument("--shots", type=int, default=150)
    ap.add_argument("--inputs", type=int, default=12)
    ap.add_argument("--thetas", type=int, default=4, help="random parameter vectors (uniform in [-pi, pi])")
    ap.add_argument("--label", default="", help="suffix of the output files")
    ap.add_argument("--project", default="QFedQGT")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=6 * 3600.0)
    ap.add_argument("--cached-only", action="store_true", help="never submit a job; fail if a result is not in the cache")
    ap.add_argument("--budget", type=float, default=None, help="upper limit of the credits of the jobs of this measurement (HQC)")
    a = ap.parse_args(argv)

    sc = SCENARIOS[a.scenario]
    entangler = a.entangler or sc.entangler
    memory_scaled = bool(a.memory_scaled or sc.memory_scaled)
    t = sim.layered_ansatz(sc.n_qubits, sc.layers, entangler, sc.encoding)
    e = t.echo()
    n, N = t.n, t.dim
    obs = sim.z_observables(n, pairs=False)                             # (D, n): Z of every qubit
    ds = data.load_mnist(sc.classes, t.n_data, 200, 20, angle_scale=sc.angle_scale, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    X = ds.X_train[rng.choice(len(ds.y_train), size=a.inputs, replace=False)]
    thetas = rng.uniform(-np.pi, np.pi, size=(a.thetas, t.n_params))
    Xall = np.repeat(X, a.thetas, axis=0)
    Tall = np.tile(thetas, (a.inputs, 1))
    A_fwd, A_echo = t.angles(Xall, Tall), e.angles(Xall, Tall)
    exact = (np.abs(sim.statevector(t, A_fwd)) ** 2) @ obs              # (C, n)
    C = A_fwd.shape[0]

    stem = f"{a.device}-{a.scenario}" + (f"-{a.label}" if a.label else "")
    out_dir = os.path.join(ROOT, "results", "device-attenuation")
    ex = NexusExecutor(a.project, os.path.join(out_dir, f"cache-{stem}"), segments=C, run_name=f"attenuation-{stem}",
                       timeout=a.timeout, cached_only=a.cached_only, budget=a.budget)
    devices = [DeviceProfile(a.device, float(s), memory_scaled=memory_scaled, emission_fixed=a.emission_fixed)
               for s in a.scales]
    fwd = [Request(d, t, A_fwd, a.shots, tag=f"forward-{d.tag}") for d in devices]
    echo = [Request(d, e, A_echo, a.shots, tag=f"echo-{d.tag}") for d in devices]
    with provenance.record_run("attenuation of the one-qubit expectation values on a device",
                               entry="scripts/device_attenuation.py", executor=ex,
                               parameters=dict(scenario=a.scenario, entangler=entangler, encoding=sc.encoding,
                                               memory_scaled=memory_scaled, emission_fixed=a.emission_fixed,
                                               scales=a.scales, shots=a.shots,
                                               inputs=a.inputs, thetas=a.thetas, seed=a.seed),
                               save_to=os.path.join(out_dir, f"{stem}-provenance.json"), replay=a.cached_only) as rec:
        ex.run(fwd + echo)
        rows = []
        for s, rf, re_ in zip(a.scales, fwd, echo):
            noise = sim.NoiseModel.for_device(a.device).scaled(s, memory=None if memory_scaled else 1.0)
            z = rf.counts[0] @ obs / a.shots                                             # measured <Z_q>, (C, n)
            att, att_se, chi2 = attenuation(z, exact, a.shots)
            fa, fa_se, fb, fb_se = affine(z, exact, a.shots)
            z_loc = sim.probabilities(sim.density(t, A_fwd, noise), noise, n) @ obs
            att_loc = (z_loc * exact).sum(axis=0) / (exact ** 2).sum(axis=0)
            ce = re_.counts[0]                                                           # (C, D)
            shots_e = a.shots * C
            pol = (ce @ obs).sum(axis=0) / shots_e                                       # polarization after the echo
            pol_se = np.sqrt(np.clip(1.0 - pol ** 2, 1e-6, None) / shots_e)
            surv = float(ce[:, 0].sum() / shots_e)
            p_echo = sim.probabilities(sim.density(e, A_echo, noise), noise, n)
            pol_loc, surv_loc = (p_echo @ obs).mean(axis=0), float(p_echo[:, 0].mean())
            p_hat = float(geo.depolarizing_from_purity(max(surv, 1.0 / N), N))
            p_loc = float(geo.depolarizing_from_purity(max(surv_loc, 1.0 / N), N))
            rows.append(dict(
                scale=s, circuits=C, shots=a.shots,
                attenuation=att.tolist(), attenuation_se=att_se.tolist(), attenuation_chi2=chi2.tolist(),
                attenuation_local=att_loc.tolist(),
                affine_factor=fa.tolist(), affine_factor_se=fa_se.tolist(),
                affine_constant=fb.tolist(), affine_constant_se=fb_se.tolist(),
                echo_polarization=pol.tolist(), echo_polarization_se=pol_se.tolist(), echo_polarization_local=pol_loc.tolist(),
                echo_survival=surv, echo_survival_se=float(np.sqrt(max(surv * (1 - surv), 1e-12) / shots_e)),
                echo_survival_local=surv_loc,
                one_minus_p_from_purity=1.0 - p_hat, one_minus_p_from_purity_local=1.0 - p_loc))
            print(f"x{s:<5g} attenuation per qubit " + " ".join(f"{v:.3f}+-{u:.3f}" for v, u in zip(att, att_se))
                  + "  (local model " + " ".join(f"{v:.3f}" for v in att_loc) + ")", flush=True)
            print(f"       chi2 of the one-factor fit " + " ".join(f"{v:.2f}" for v in chi2)
                  + "; sqrt(echo polarization) " + " ".join(f"{np.sqrt(max(v, 0.0)):.3f}" for v in pol)
                  + "  (local " + " ".join(f"{np.sqrt(max(v, 0.0)):.3f}" for v in pol_loc) + ")", flush=True)
            print(f"       echo survival {surv:.3f} (local {surv_loc:.3f}); 1 - p from the purity {1 - p_hat:.3f} (local {1 - p_loc:.3f})",
                  flush=True)
        jobs = ex.job_records
        result = dict(device=a.device, scenario=a.scenario, entangler=entangler, encoding=sc.encoding,
                      memory_scaled=memory_scaled, emission_fixed=a.emission_fixed, layers=sc.layers, qubits=n,
                      shots=a.shots, inputs=a.inputs,
                      thetas=a.thetas, seed=a.seed,
                      cost_charged_hqc=float(sum(j["cost"] for j in jobs if isinstance(j.get("cost"), (int, float)))),
                      cost_formula_hqc=ex.cost_estimate,
                      jobs_submitted_from=min((j["submitted"] for j in jobs if j.get("submitted")), default=""),
                      jobs_completed_by=max((j["completed"] for j in jobs if j.get("completed")), default=""),
                      rows=rows)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{stem}.json")
        provenance.write_json(path, result, replay=a.cached_only, ignore=("cost_charged_hqc",))
        rec.outputs.append(path)


if __name__ == "__main__":
    main()
