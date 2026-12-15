"""Figures 2 and 3 from the saved Kaggle results (results/kaggle-2026-11-19): macro AUROC per seed with the seed
ensembles, and per-class average precision and calibration error.

  python paper/make_extra_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "kaggle-2026-11-19"
OUT = Path(__file__).resolve().parent / "figures"
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#e3a800", "#d62728", "#5fa65a"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
SEEDS = [17, 23, 31, 47, 59]


def seeds_figure():
    a = json.loads((RES / "analysis.json").read_text())["models"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=200)
    cnn = [a["cnn"]["macro_auroc_per_seed"][str(s)] for s in SEEDS]
    res = [a["resnet"]["macro_auroc_per_seed"][str(s)] for s in SEEDS]
    for i, s in enumerate(SEEDS):
        ax.plot([0, 1], [cnn[i], res[i]], color=RED if res[i] < cnn[i] else "0.7", lw=1, zorder=1)
    i59 = SEEDS.index(59)
    ax.annotate("seed 59: plain ahead", (1, res[i59]), xytext=(8, -2), textcoords="offset points", fontsize=7,
                color=RED, va="center")
    ax.scatter([0] * 5, cnn, color=YELLOW, s=30, zorder=2, label="single run")
    ax.scatter([1] * 5, res, color=BLUE, s=30, zorder=2)
    for x, m, c in ((0, "cnn", YELLOW), (1, "resnet", BLUE)):
        e, (lo, hi) = a[m]["ensemble_macro_auroc"], a[m]["ensemble_macro_auroc_ci95"]
        ax.errorbar(2.0 + 0.45 * x, e, yerr=[[e - lo], [hi - e]], fmt="D", color=c, ms=6, capsize=3,
                    label="seed ensemble [95% CI]" if x == 0 else None)
    ax.set_xticks([0, 1, 2.0, 2.45], ["1D CNN", "1D ResNet", "CNN\nensemble", "ResNet\nensemble"])
    ax.axvline(1.6, color="0.85", lw=0.8)
    ax.set_xlim(-0.3, 2.75); ax.set_ylabel("test macro AUROC"); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_seeds.png"); fig.savefig(OUT / "fig_seeds.pdf")


def per_class_figure():
    ap = {"cnn": [0.915, 0.813, 0.821, 0.830, 0.664], "resnet": [0.924, 0.835, 0.824, 0.842, 0.672]}  # Table 2
    cal = json.loads((RES / "calibration.json").read_text())["models"]
    prev = cal["cnn"]["test_prevalence"]
    x = np.arange(len(LABELS)); w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=200)
    for k, (m, c, lab) in enumerate((("cnn", YELLOW, "1D CNN"), ("resnet", BLUE, "1D ResNet"))):
        axes[0].bar(x + (k - 0.5) * w, ap[m], w, color=c, label=lab)
        ece = [cal[m]["ece_per_label_mean"][l] for l in LABELS]
        sd = [cal[m]["ece_per_label_sd"][l] for l in LABELS]
        axes[1].bar(x + (k - 0.5) * w, ece, w, yerr=sd, color=c, capsize=2, error_kw={"lw": 0.8})
    axes[0].scatter(x, [prev[l] for l in LABELS], marker="_", s=250, color=RED, zorder=3,
                    label="test prevalence (chance AP)")
    axes[0].set_ylabel("average precision"); axes[0].set_ylim(0, 1)
    axes[1].set_ylabel("expected calibration error (15 bins)")
    for ax in axes:
        ax.set_xticks(x, LABELS); ax.grid(axis="y", alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "fig_per_class.png"); fig.savefig(OUT / "fig_per_class.pdf")
    return
    fig.tight_layout(); fig.savefig(OUT / "fig_per_class.png"); fig.savefig(OUT / "fig_per_class.pdf")


if __name__ == "__main__":
    seeds_figure(); per_class_figure(); print("wrote figures")
