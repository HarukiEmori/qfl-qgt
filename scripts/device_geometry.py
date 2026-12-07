#!/usr/bin/env python
"""Geometry of the client states of the demonstration circuit under gate-level noise.

For a range of error-rate multipliers of the gate-level noise model the script computes, from exact density
matrices, the Bures metric, the mean Uhlmann curvature and the Jacobian of the features of a client, and compares
their attenuation with the factors that the client infers from the purity of its states (echo circuit) through
the closed forms of global depolarizing noise (Theorem 1 of the paper):

    kappa  attenuation of the Bures metric                G_k = kappa G
    chi    attenuation of the incompatibility ratio       R_k = chi R       (U_k = kappa chi U)
    alpha  attenuation of the features and their Jacobian J_k = alpha J,    alpha = kappa / chi

It also evaluates the size of the update of the client relative to the update of the noiseless circuit for three
rules: the plain gradient, the natural gradient with the Bures metric alone, and the natural gradient with the
factor chi (the rule of the paper), the latter with the factors computed directly and with those inferred from
the purity.

    python scripts/device_geometry.py            # writes results/geometry/device_geometry.json
    python scripts/device_geometry.py --check    # compares with the stored result
    python scripts/device_geometry.py --scenario demonstration2 --inputs 200
                                                 # circuit, readout qubits and noise of that scenario, 200 training images;
                                                 # writes results/geometry/device_geometry-demonstration2.json

The echo estimate of the attenuation depends on the encoding angles of the readout qubits, so that a table for a
scenario should average over enough inputs (``--inputs``); ``alpha`` is the attenuation of the Jacobian of the
features and ``alpha_features`` that of the features themselves.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qfedqgt import data, geometry as geo, sim          # noqa: E402

SCALES = (1, 60, 120, 180, 236, 300, 370, 450)
SCALES2 = (1, 90, 180, 270, 360, 450, 540, 630)      # multipliers for a scenario (gate faults only); 450: its noisy clients
EPS = 0.05


def fit(A: np.ndarray, B: np.ndarray):
    """Best scalar c with A ~ c B (Frobenius norm) and the relative residual |A - c B| / |A|."""
    c = float(np.sum(A * B) / np.sum(B * B))
    return c, float(np.linalg.norm(A - c * B) / max(np.linalg.norm(A), 1e-300))


def evaluate(n_qubits: int = 4, layers: int = 1, n_inputs: int = 12, n_thetas: int = 3, seed: int = 0,
             scales=SCALES, n_classes: int = 2, scenario: str | None = None) -> dict:
    """``scenario``: circuit (order of the entangling gates, encoding), readout qubits and kind of the multiplier
    of that scenario; the default is the circuit of the first design (chain, readout qubits 0 and 1, multiplier
    of the gate and memory errors)."""
    memory, device = None, "reimei-E"
    if scenario is None:
        t = sim.layered_ansatz(n_qubits, layers)
        readout = list(range(n_classes))
    else:
        from qfedqgt.scenarios import SCENARIOS
        sc = SCENARIOS[scenario]
        t = sim.layered_ansatz(sc.n_qubits, sc.layers, sc.entangler, sc.encoding)
        readout = list(sc.readout) if sc.readout else list(range(len(sc.classes)))
        memory, device = (None if sc.memory_scaled else 1.0), sc.device
    N, d = t.dim, t.n_params
    ds = data.load_mnist((0, 1), t.n_data, 200, 20, angle_scale=0.5, seed=seed)
    rng = np.random.default_rng(seed)
    X = ds.X_train[rng.choice(len(ds.y_train), size=n_inputs, replace=False)]
    thetas = rng.uniform(-0.5, 0.5, size=(n_thetas, d))
    obs = sim.z_observables(t.n, pairs=False)[:, readout]              # (D, C)
    base = sim.NoiseModel.for_device(device)
    e = t.echo()
    rows = []
    for s in scales:
        noise = base.scaled(s, memory=memory)
        acc = {k: [] for k in ("echo", "polarization", "purity", "kappa", "kappa_res", "kappachi", "curv_res", "alpha",
                               "alpha_res", "R", "R0", "cos_plain", "cos_noiseless_metric", "cos_bures")}
        raw = {k: [] for k in ("plain", "bures_exact", "noiseless_metric", "ref_plain", "ref_nat")}
        feat = dict(noisy=[], exact=[])                                # features of the unshifted circuits
        for th in thetas:
            A = t.angles(X, th)
            Q0 = sim.pure_qgt(t, A)                                    # (C, d, d)
            rho, drho = sim.density_derivatives(t, A, noise)
            pe = sim.probabilities(sim.density(e, e.angles(X, th), noise), noise, t.n)
            echo = pe[:, 0]
            acc["echo"] += list(echo)
            feat["exact"].append((np.abs(sim.statevector(t, A)) ** 2) @ obs)
            feat["noisy"].append(sim.probabilities(sim.density(t, A, noise), noise, t.n) @ obs)
            acc["polarization"] += list((pe @ obs).mean(axis=1))          # mean <Z_c> of the measured qubits after the echo
            acc["purity"] += list(np.real(np.einsum("cab,cba->c", rho, rho)))
            S = sim.shifted_angles(t, A).reshape(len(X) * d * 2, -1)
            phi0 = ((np.abs(sim.statevector(t, S)) ** 2) @ obs).reshape(len(X), d, 2, -1)
            J0 = 0.5 * (phi0[:, :, 0] - phi0[:, :, 1])                 # (C, d, F): d phi / d theta, noiseless
            phik = (sim.probabilities(sim.density(t, S, noise), noise, t.n) @ obs).reshape(len(X), d, 2, -1)
            Jk = 0.5 * (phik[:, :, 0] - phik[:, :, 1])
            for c in range(len(X)):
                Q = geo.sld_qgt(rho[c], drho[c])
                G, U = geo.bures_metric(Q), geo.uhlmann_curvature(Q)
                G0, U0 = np.real(Q0[c]), -2 * np.imag(Q0[c])
                kap, kres = fit(G, G0)
                kc, cres = fit(U, U0)
                al, ares = fit(Jk[c], J0[c])
                chi = kc / kap
                acc["kappa"].append(kap); acc["kappa_res"].append(kres)
                acc["kappachi"].append(kc); acc["curv_res"].append(cres)
                acc["alpha"].append(al); acc["alpha_res"].append(ares)
                acc["R"].append(geo.incompatibility_ratio(Q)); acc["R0"].append(geo.incompatibility_ratio(Q0[c]))
                # directions for a loss derivative u: pooled below into least-squares slopes
                for u in (np.array([1.0, -1.0]), np.array([1.0, 0.3]), np.array([0.2, 1.0])):
                    g0, gk = J0[c] @ u, Jk[c] @ u
                    ref_nat = np.linalg.solve(G0 + EPS * np.eye(d), g0)
                    bures = np.linalg.solve(G + kap * EPS * np.eye(d), gk)          # exact Bures metric of the client
                    nm = np.linalg.solve(G0 + EPS * np.eye(d), gk)                 # metric of the noiseless circuit
                    cos = lambda x, r: float(x @ r / np.linalg.norm(x) / np.linalg.norm(r))
                    acc["cos_plain"].append(cos(gk, g0)); acc["cos_noiseless_metric"].append(cos(nm, ref_nat))
                    acc["cos_bures"].append(cos(bures, ref_nat))
                    raw["plain"].append(gk); raw["ref_plain"].append(g0); raw["ref_nat"].append(ref_nat)
                    raw["bures_exact"].append(bures); raw["noiseless_metric"].append(nm)
        row = dict(scale=float(s))
        for k, v in acc.items():
            row[k] = float(np.mean(v))
        slope = lambda x, r: float(np.sum(np.array(raw[x]) * np.array(raw[r])) / np.sum(np.array(raw[r]) ** 2))
        row["R_ratio"] = row["R"] / row["R0"]                        # attenuation of the incompatibility ratio (direct)
        fn, fe = np.concatenate(feat["noisy"]), np.concatenate(feat["exact"])
        row["alpha_features"] = float(np.mean((fn * fe).sum(axis=0) / (fe ** 2).sum(axis=0)))   # mean over the readout qubits
        # estimates of the client from its echo circuit
        p_hat = float(geo.depolarizing_from_purity(row["echo"], N))
        row["p_hat"] = p_hat
        row["kappa_hat"] = float(geo.kappa(p_hat, N))                 # metric: from the purity
        row["alpha_hat"] = float(np.sqrt(max(row["polarization"], 0.0)))   # features: from the polarization
        row["alpha_hat_purity"] = 1.0 - p_hat
        row["chi_hat"] = row["kappa_hat"] / row["alpha_hat"]         # incompatibility ratio: Theorem 1
        # size of the update relative to the update of the noiseless circuit
        row["update_plain"] = slope("plain", "ref_plain")
        row["update_bures_exact"] = slope("bures_exact", "ref_nat")              # exact Bures metric, no factor
        row["update_both_exact"] = row["R_ratio"] * row["update_bures_exact"]    # exact tensor of the client
        nm = slope("noiseless_metric", "ref_nat")
        row["update_bures_client"] = nm / row["kappa_hat"]                       # as the client computes it: G_k = kappa G
        row["update_both_client"] = nm / row["alpha_hat"]
        row["update_both_purity"] = nm / row["alpha_hat_purity"]
        rows.append(row)
    out = dict(n_qubits=t.n, layers=layers, n_params=d, n_inputs=n_inputs, n_thetas=n_thetas, seed=seed,
               eps=EPS, rows=rows)
    if scenario is not None:
        out["scenario"] = scenario
    return out


def show(res: dict) -> None:
    print("scale  purity | kappa: direct echo | alpha: direct echo(polarization) echo(purity) | chi: R_k/R  echo |"
          " cosine: plain  noiseless metric  Bures | update / noiseless: plain | exact tensor: Bures  both | client: Bures  both  both(purity)")
    for r in res["rows"]:
        print(f"{r['scale']:5.0f}  {r['echo']:.4f} |    {r['kappa']:.3f}  {r['kappa_hat']:.3f}   |     {r['alpha']:.3f}  {r['alpha_hat']:.3f}"
              f"              {r['alpha_hat_purity']:.3f}       |    {r['R_ratio']:.3f}  {r['chi_hat']:.3f} |"
              f"    {r['cos_plain']:.3f}  {r['cos_noiseless_metric']:.3f}            {r['cos_bures']:.3f} |"
              f"            {r['update_plain']:.3f}       |      {r['update_bures_exact']:.3f}  {r['update_both_exact']:.3f} |"
              f"   {r['update_bures_client']:.3f}  {r['update_both_client']:.3f}  {r['update_both_purity']:.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the stored result instead of writing it")
    ap.add_argument("--scenario", default=None, help="scenario whose circuit, readout qubits and noise are used")
    ap.add_argument("--inputs", type=int, default=None, help="number of training images (default: 12, or that of the stored result with --check)")
    ap.add_argument("--thetas", type=int, default=None, help="number of parameter vectors (default: 3, or that of the stored result with --check)")
    a = ap.parse_args(argv)
    path = os.path.join(ROOT, "results", "geometry",
                        "device_geometry.json" if a.scenario is None else f"device_geometry-{a.scenario}.json")
    stored = None
    if a.check:
        with open(path) as f:
            stored = json.load(f)
    n_inputs = a.inputs or (stored["n_inputs"] if stored else 12)
    n_thetas = a.thetas or (stored["n_thetas"] if stored else 3)
    kw = dict(n_inputs=n_inputs, n_thetas=n_thetas)
    res = evaluate(**kw) if a.scenario is None else evaluate(scenario=a.scenario, scales=SCALES2, **kw)
    show(res)
    if a.check:
        dev = max(abs(x[k] - y[k]) for x, y in zip(res["rows"], stored["rows"]) for k in y)
        print(f"largest deviation from the stored result: {dev:.2e}")
        sys.exit(0 if dev < 1e-8 else 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("written", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
