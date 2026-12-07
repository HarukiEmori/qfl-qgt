#!/usr/bin/env python
"""Figure of the demonstration from the analysis in ``results/``.

    python scripts/make_figures.py                               # figures/demonstration-H2-2E.pdf
    python scripts/make_figures.py demonstration-H2-2E-local     # the same figure for the runs in the gate-level model

The figure of a campaign ``<name>`` is drawn from ``results/<name>-summary.json``, which
``scripts/demonstration_summary.py`` writes.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker           # noqa: E402
import numpy as np                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
PDF_METADATA = {"CreationDate": None}      # no time stamp, so that an unchanged figure gives an unchanged file
STYLE = {
    "QFedAvg": dict(color="#1f77b4", ls="--", marker="s", label="QFedAvg"),
    "QFedFisher": dict(color="#2ca02c", ls="-.", marker="^", label="QFedFisher"),
    "QFedQGT": dict(color="#d62728", ls="-", marker="o", label="QFedQGT"),
}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42, "figure.dpi": 150})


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
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, out), metadata=PDF_METADATA)
    plt.close(fig)
    print("written", os.path.join("figures", out))


if __name__ == "__main__":
    if set(sys.argv[1:]) & {"-h", "--help"}:
        print(__doc__)
        sys.exit(0)
    for name in (sys.argv[1:] or ["demonstration-H2-2E"]):
        demonstration(name)
