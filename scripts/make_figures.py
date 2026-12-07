#!/usr/bin/env python
"""Figures and table rows of the paper from the files in ``results/``.

    python scripts/make_figures.py geometry            # direct evaluation of the geometry
    python scripts/make_figures.py training            # accuracy and loss against the round
    python scripts/make_figures.py sweep               # final accuracy against the noise of the clients
    python scripts/make_figures.py emulator [dir ...]  # training on the emulator (default: every finished campaign)
    python scripts/make_figures.py emulator2 [dir ...] # the two-class experiment on the emulator
    python scripts/make_figures.py demonstration [name ...]   # demonstration of the second revision (default: both designs)
    python scripts/make_figures.py table <dir> ...     # LaTeX rows of a results table
    python scripts/make_figures.py all

A results directory is a sub-directory of ``results/`` written by ``run_campaign.py``
or ``run_federated.py``.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker           # noqa: E402
import numpy as np                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qfedqgt import geometry as geo   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
PDF_METADATA = {"CreationDate": None}      # no time stamp, so that an unchanged figure gives an unchanged file
STYLE = {
    "QFedAvg": dict(color="#1f77b4", ls="--", marker="s", label="QFedAvg"),
    "QFedFisher": dict(color="#2ca02c", ls="-.", marker="^", label="QFedFisher"),
    "QFedQGT": dict(color="#d62728", ls="-", marker="o", label="QFedQGT"),
    "QFedAvg-shots": dict(color="#7f7f7f", ls=":", marker="v", label="QFedAvg (shot weights)"),
    "QFedQGT-invvar": dict(color="#ff7f0e", ls="-", marker="D", label="QFedQGT ($\\zeta=0$)"),
    "QNG+data": dict(color="#9467bd", ls="--", marker="x", label="Pure-state QNG, data shares"),
    "Bures+data": dict(color="#8c564b", ls=":", marker="+", label="Bures QNG, data shares"),
    "Euclid+re": dict(color="#17becf", ls="-.", marker="*", label="Plain gradient, precision weights"),
}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42, "figure.dpi": 150})


def load(directory: str) -> dict:
    """{method: {key: array (seeds, ...)}} from the seed files of a results directory."""
    path = directory if os.path.isdir(directory) else os.path.join(ROOT, "results", directory)
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "seed*.npz"))):
        z = np.load(f)          # numeric arrays only; pickled objects are not accepted
        for key in z.files:
            m, k = key.split("/")
            out.setdefault(m, {}).setdefault(k, []).append(z[key])
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}


def geometry() -> None:
    with open(os.path.join(ROOT, "results", "geometry", "geometry.json")) as f:
        g = json.load(f)
    rows = [r for r in g["rows"] if r["model"] == "gate"]
    N = 2 ** g["n_qubits"]
    p = np.array([r["p_echo"] for r in rows])
    pp = np.linspace(0, max(0.9, p.max()), 200)
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    ax[0].plot(pp, geo.kappa(pp, N), "k-", lw=1, label=r"$\kappa(p)$")
    ax[0].plot(p, [r["g_fit"] for r in rows], "o", color="#d62728", ms=4, label="Gate-level noise")
    ax[0].set_xlabel(r"Estimated noise strength $\widehat{p}$"); ax[0].set_ylabel("Attenuation of the Bures metric")
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.5); ax[0].set_title("(a)", loc="left", fontsize=9)
    ax[1].plot(pp, geo.kappa_omega(pp, N), "k-", lw=1, label=r"$\kappa_\omega(p)$")
    ax[1].plot(p, [r["u_fit"] for r in rows], "s", color="#1f77b4", ms=4, label="Gate-level noise")
    ax[1].set_xlabel(r"Estimated noise strength $\widehat{p}$"); ax[1].set_ylabel("Attenuation of the curvature")
    ax[1].legend(frameon=False, loc="upper right", handlelength=1.5); ax[1].set_title("(b)", loc="left", fontsize=9)
    r0 = np.mean([r["R0"] for r in rows])
    ax[2].plot(pp, geo.chi(pp, N) * r0, "k-", lw=1, label=r"$[\kappa_\omega/\kappa]\,\mathcal{R}$")
    ax[2].plot(p, [r["R"] for r in rows], "^", color="#2ca02c", ms=4, label=r"Exact $\mathcal{R}_k$")
    ax[2].plot(pp, pp ** 2, "k:", lw=1, label=r"$p^2$")
    ax[2].set_xlabel(r"Estimated noise strength $\widehat{p}$"); ax[2].set_ylabel("Incompatibility ratio")
    ax[2].legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=1.5); ax[2].set_title("(c)", loc="left", fontsize=9)
    for a in ax:
        a.set_xlim(-0.02, pp.max() + 0.02); a.set_ylim(-0.03, 1.05)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "geometry.pdf"), metadata=PDF_METADATA)
    print("wrote figures/geometry.pdf")


PANELS = (("sim-shots_and_noise", "(a) Scenario I"),
          ("sim-noise_only_x500", "(b) Scenario II, $s=500$"),
          ("sim-noise_only_x1", "(c) Scenario II, $s=1$"))
SWEEP = (1, 50, 150, 300, 500)
TAIL = 10


def training(panels=PANELS, key_acc="acc_shots", out="training.pdf", methods=("QFedAvg", "QFedFisher", "QFedQGT")) -> None:
    """Accuracy on the reference device and exact loss against the round (mean and standard error over seeds)."""
    fig, ax = plt.subplots(2, len(panels), figsize=(2.35 * len(panels), 4.0), squeeze=False, sharex=True)
    for j, (d, title) in enumerate(panels):
        res = load(d)
        for m in methods:
            if m not in res:
                continue
            h = res[m]
            rounds = h["round"][0]
            for i, (key, ylabel) in enumerate(((key_acc, "Test accuracy"), ("loss_exact", "Test loss"))):
                y = np.asarray(h[key], float)
                mean = np.nanmean(y, axis=0)
                st = STYLE[m]
                ax[i, j].plot(rounds, mean, color=st["color"], ls=st["ls"], lw=1.3, label=st["label"])
                if y.shape[0] > 1:
                    se = np.nanstd(y, axis=0, ddof=1) / np.sqrt(y.shape[0])
                    ax[i, j].fill_between(rounds, mean - se, mean + se, color=st["color"], alpha=0.18, lw=0)
                if j == 0:
                    ax[i, j].set_ylabel(ylabel)
        ax[1, j].set_xlabel("Communication round")
        ax[0, j].set_title(title, loc="left", fontsize=9)
        ax[0, j].set_ylim(0.45, 1.0)
        ax[1, j].set_ylim(0.15, 0.75)
    ax[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, out), metadata=PDF_METADATA)
    print(f"wrote figures/{out}")


def sweep(scales=SWEEP, out="sweep.pdf", methods=("QFedAvg", "QFedFisher", "QFedQGT")) -> None:
    """Final accuracy in Scenario II against the error-rate multiplier of the noisy clients."""
    with open(os.path.join(ROOT, "results", "geometry", "geometry.json")) as f:
        rows = {r["scale"]: r for r in json.load(f)["rows"] if r["model"] == "gate"}
    x = np.arange(len(scales))
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for m in methods:
        mean, se = [], []
        for s in scales:
            y = np.asarray(load(f"sim-noise_only_x{s}")[m]["acc_shots"], float)[:, -TAIL:].mean(axis=1)
            mean.append(y.mean()); se.append(y.std(ddof=1) / np.sqrt(len(y)))
        st = STYLE[m]
        ax.errorbar(x, mean, yerr=se, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, lw=1.2,
                    capsize=2, label=st["label"])
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in scales])
    ax.set_xlabel("Error-rate multiplier $s$ of the noisy clients"); ax.set_ylabel("Final test accuracy")
    ax.set_ylim(0.6, 1.0)
    top = ax.secondary_xaxis("top")
    top.set_xticks(x); top.set_xticklabels([f"{rows[s]['p_echo']:.2f}" for s in scales])
    top.set_xlabel(r"Noise strength $\widehat{p}$")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, out), metadata=PDF_METADATA)
    print(f"wrote figures/{out}")


# output file and range of the accuracy axis of the figure of every experiment on the emulator
EMULATOR_FIGURES = {"four_class": dict(out="emulator.pdf", ylim=(0.15, 0.6)),
                    "two_class": dict(out="emulator2.pdf", ylim=(0.4, 1.0))}


def campaign_dirs(experiment: str = "four_class") -> list:
    """Finished campaigns of an experiment on the emulator (folders of ``results/`` with a summary)."""
    from qfedqgt import scenarios as S
    on_emulator = set(S.EMULATOR_CAMPAIGNS) | set(S.EMULATOR2_CAMPAIGNS)
    return [d for d, e in S.CAMPAIGN_EXPERIMENT.items() if e == experiment and d in on_emulator
            and os.path.exists(os.path.join(ROOT, "results", d, "summary.json"))]


def load_runs(directories, scenario: str) -> dict:
    """{method: {key: array (seeds, ...)}} from the run files ``<scenario>-seed<k>.npz`` of scripts/run_emulator.py.

    ``directories`` is one results folder or a list of them (the campaigns of an experiment).
    """
    if isinstance(directories, str):
        directories = [directories]
    out = {}
    for directory in directories:
        path = directory if os.path.isdir(directory) else os.path.join(ROOT, "results", directory)
        for f in sorted(glob.glob(os.path.join(path, f"{scenario}-seed*.npz"))):
            z = np.load(f)
            for key in z.files:
                m, k = key.split("/")
                out.setdefault(m, {}).setdefault(k, []).append(z[key])
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}


def emulator(directories=None, out=None, methods=("QFedAvg", "QFedFisher", "QFedQGT"), experiment: str = "four_class") -> None:
    """Training on the emulator: accuracy of the global model against the round.

    ``directories``: results folders of the campaigns (default: every finished campaign of the experiment,
    see ``qfedqgt.scenarios.CAMPAIGN_EXPERIMENT``).

    Lines: accuracy of the noiseless circuit with the parameters trained on the emulator (mean over the
    seeds, standard error as a band).  Markers: accuracy measured on the emulator for the models of the
    last rounds (mean over the seeds, standard error as a bar).  An experiment with a single data
    partition gets a second panel with the final accuracy of every seed measured on the emulator.
    """
    from qfedqgt import scenarios as S
    spec = EMULATOR_FIGURES[experiment]
    out = out or spec["out"]
    scenarios = S.EMULATOR_EXPERIMENTS[experiment]["scenarios"]
    seeds_panel = len(scenarios) == 1
    n_panels = len(scenarios) + (1 if seeds_panel else 0)
    letters = "abcdef"
    fig, ax = plt.subplots(1, n_panels, figsize=(3.3 * n_panels, 2.7), squeeze=False, sharey=True)
    for j, scenario in enumerate(scenarios):
        sc = S.SCENARIOS[scenario]
        # an experiment with one data partition names the content of the panel, the others name the partition
        title = f"({letters[j]}) " + ("Accuracy after every round" if seeds_panel
                                      else "IID data" if sc.alpha is None else "Dirichlet partition")
        res = load_runs(directories or campaign_dirs(experiment), scenario)
        for m in methods:
            if m not in res:
                continue
            h, st = res[m], STYLE[m]
            y = np.asarray(h["acc_exact"], float)
            rounds = np.arange(y.shape[1])
            mean = y.mean(axis=0)
            ax[0, j].plot(rounds, mean, color=st["color"], ls=st["ls"], lw=1.3, label=st["label"])
            if y.shape[0] > 1:
                se = y.std(axis=0, ddof=1) / np.sqrt(y.shape[0])
                ax[0, j].fill_between(rounds, mean - se, mean + se, color=st["color"], alpha=0.18, lw=0)
            if "acc_device" in h and np.asarray(h["acc_device"]).size:
                d = np.asarray(h["acc_device"], float)
                x = np.asarray(h["eval_rounds"][0], float)
                err = d.std(axis=0, ddof=1) / np.sqrt(d.shape[0]) if d.shape[0] > 1 else None
                ax[0, j].errorbar(x, d.mean(axis=0), yerr=err, color=st["color"], marker=st["marker"], ms=3.5, ls="none",
                                  capsize=1.5, lw=0.8, mfc="white")
        ax[0, j].axhline(1.0 / len(sc.classes), color="0.6", lw=0.6, ls=":")
        ax[0, j].set_xlabel("Communication round")
        ax[0, j].set_title(title, loc="left", fontsize=9)
        ax[0, j].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    if seeds_panel:
        # final accuracy of every seed measured on the emulator (mean over the evaluated rounds)
        res = load_runs(directories or campaign_dirs(experiment), scenarios[0])
        axs = ax[0, -1]
        present = [m for m in methods if m in res and "acc_device" in res[m] and np.asarray(res[m]["acc_device"]).size]
        final = {m: np.asarray(res[m]["acc_device"], float).mean(axis=1) for m in present}
        if present:
            pos = np.arange(len(present))
            stack = np.array([final[m] for m in present])                 # (methods, seeds)
            axs.plot(pos, stack, color="0.8", lw=0.5, zorder=1)           # one thin line per seed
            for i, m in enumerate(present):
                st = STYLE[m]
                axs.plot(np.full(stack.shape[1], pos[i]), final[m], ls="none", marker=st["marker"], ms=3.5,
                         color=st["color"], mfc="white", zorder=2)
                mean = final[m].mean()
                se = final[m].std(ddof=1) / np.sqrt(len(final[m])) if len(final[m]) > 1 else 0.0
                axs.errorbar(pos[i] + 0.22, mean, yerr=se, color=st["color"], marker="_", ms=10, capsize=2, lw=1.2, zorder=3)
            axs.set_xticks(pos)
            axs.set_xticklabels([STYLE[m]["label"] for m in present], fontsize=7)
            axs.set_xlim(-0.5, len(present) - 0.3)
        axs.axhline(1.0 / len(S.SCENARIOS[scenarios[0]].classes), color="0.6", lw=0.6, ls=":")
        axs.set_title(f"({letters[len(scenarios)]}) Final accuracy of every seed", loc="left", fontsize=9)
    ax[0, 0].set_ylabel("Test accuracy")
    ax[0, 0].legend(frameon=False, loc="upper left" if experiment == "four_class" else "lower right")
    ax[0, 0].set_ylim(*spec["ylim"])
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, out), metadata=PDF_METADATA)
    fig.savefig(os.path.join(FIG, os.path.splitext(out)[0] + ".png"), dpi=200)      # shown by the notebook
    print(f"wrote figures/{out} and figures/{os.path.splitext(out)[0]}.png")


def bar_label(value: float, error: float, height: float, target: float = 1.0, gap: float = 0.03) -> tuple:
    """Position of the value label of a bar: ``(y, vertical alignment, inside the bar)``.

    The label stands above the error bar.  If it would then cover the target line, it moves into the bar,
    below the error bar.  ``height`` is the height of the label in data units."""
    y = value + error + gap
    if y - gap < target < y + height + gap:
        return value - error - gap, "top", True
    return y, "bottom", False


def demonstration(name: str = "demonstration-H2-2E", out: str | None = None) -> None:
    """Demonstration: accuracy against the round and the size of the client updates.

    Reads ``results/<name>-summary.json`` (scripts/demonstration_summary.py)."""
    path = os.path.join(ROOT, "results", f"{name}-summary.json")
    if not os.path.exists(path):
        print("no summary", path)
        return
    with open(path) as f:
        res = json.load(f)
    acc, ur = res["accuracy"], res["update_rule"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    ax = axes[0]
    for m in ("QFedAvg", "QFedFisher", "QFedQGT"):
        mean, se = np.array(acc["curves"][m]["mean"]), np.array(acc["curves"][m]["se"])
        r = np.arange(len(mean))
        st = STYLE[m]
        ax.plot(r, mean, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3, lw=1.2, label=st["label"])
        ax.fill_between(r, mean - se, mean + se, color=st["color"], alpha=0.15, lw=0)
    ax.set_xlabel("Round"); ax.set_ylabel("Test accuracy (noiseless circuit)")
    ax.set_xlim(0, len(mean) - 1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(loc="lower right", frameon=False)
    ax.text(0.02, 0.95, "(a)", transform=ax.transAxes, va="top")
    ax = axes[1]
    # (b) size of the update of a client in units of the update of the noiseless circuit: the value one (dotted
    # line) is the target; below it the client moves too little, above it too far
    rules = (("plain", "Plain\ngradient"), ("bures", "Estimated\nBures metric\nalone"), ("both", "Calibrated\nupdate"))
    width = 0.36
    top, labels = 0.0, []
    for j, (g, color, label) in enumerate((("reference", "#7f7f7f", "Reference clients"), ("noisy", "#d62728", "Noisy clients"))):
        if g not in ur["slope"] or not ur["slope"][g]:
            continue
        vals = [ur["slope"][g][k]["mean"] for k, _ in rules]
        errs = [ur["slope"][g][k]["se"] for k, _ in rules]
        xs = np.arange(3) + (j - 0.5) * width
        ax.bar(xs, vals, width, yerr=errs, color=color, alpha=0.85, capsize=2, label=label, error_kw=dict(lw=0.8))
        if g == "noisy":
            labels = [(x, v, e, color) for x, v, e in zip(xs, vals, errs)]
        top = max(top, max(v + e for v, e in zip(vals, errs)))
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([lab for _, lab in rules])
    ax.set_ylabel("Size of the update\n(noiseless update = 1)")
    ymax = max(1.7 * top, 1.9)
    ax.set_ylim(0, ymax)                                              # room for the legend above the bars
    for x, v, e, color in labels:                                     # values of the noisy clients, clear of the target line
        y, va, inside = bar_label(v, e, height=0.05 * ymax)
        ax.text(x, y, f"{v:.2f}", ha="center", va=va, fontsize=7, color="white" if inside else color)
    # reading guide in the right margin: the dotted line is the target
    side = ax.get_yaxis_transform()                                   # x in axes fraction, y in data units
    ax.text(1.03, 1.0, "target", transform=side, ha="left", va="center", fontsize=7, clip_on=False)
    ax.text(1.06, 1.1, "too long $\\rightarrow$", transform=side, ha="center", va="bottom", fontsize=7, style="italic",
            color="0.35", rotation=90, clip_on=False)
    ax.text(1.06, 0.9, "$\\leftarrow$ too short", transform=side, ha="center", va="top", fontsize=7, style="italic",
            color="0.35", rotation=90, clip_on=False)
    ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.2, borderaxespad=0.3)
    ax.text(0.98, 0.95, "(b)", transform=ax.transAxes, va="top", ha="right")
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    out = out or (name + ".pdf")
    fig.savefig(os.path.join(FIG, out), metadata=PDF_METADATA)
    plt.close(fig)
    print("written", os.path.join("figures", out))


def table(dirs, tail=TAIL, methods=("QFedAvg", "QFedFisher", "QFedQGT")) -> None:
    """Final accuracy on the reference device, exact accuracy and exact loss (mean and standard error)."""
    for d in dirs:
        res = load(d)
        print(f"% {d}")
        for m in methods:
            if m not in res:
                continue
            h = res[m]

            def stat(key):
                y = np.asarray(h[key], float)[:, -tail:].mean(axis=1)
                se = y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else float("nan")
                return y.mean(), se
            a, ase = stat("acc_shots"); e, ese = stat("acc_exact"); l, lse = stat("loss_exact")
            print(f"{m} & ${a:.3f}\\pm{ase:.3f}$ & ${e:.3f}\\pm{ese:.3f}$ & ${l:.3f}\\pm{lse:.3f}$ \\\\"
                  f"  % seeds={np.asarray(h['acc_exact']).shape[0]}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "geometry":
        geometry()
    elif cmd == "training":
        training()
    elif cmd == "sweep":
        sweep()
    elif cmd == "emulator":
        emulator(sys.argv[2:] or None)
    elif cmd == "emulator2":
        emulator(sys.argv[2:] or None, experiment="two_class")
    elif cmd == "demonstration":
        for name in (sys.argv[2:] or ["demonstration-reimei-E", "demonstration2-reimei-E"]):
            demonstration(name)
    elif cmd == "table":
        table(sys.argv[2:])
    elif cmd == "all":
        geometry(); training(); sweep()
        if campaign_dirs():
            emulator()
        if campaign_dirs("two_class"):
            emulator(experiment="two_class")
