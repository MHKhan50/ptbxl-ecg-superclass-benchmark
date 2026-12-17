"""Example test ECGs for the paper: released ResNet scores on PTB-XL fold 10 with time-occlusion maps.

Cases are chosen by a fixed rule on the whole of fold 10, not by eye:
  * the ECG labelled only NORM with the highest NORM score,
  * the ECG with an MI label and the highest MI score,
  * the ECG with an MI label and the lowest MI score (a missed infarction),
  * the ECG with the lowest mean confidence (the one the selective rule sends to expert review first).
For each case the shading shows how much the score of the case's class drops when a 0.5 s window is set to the lead
mean (0 after normalisation) in all twelve leads at once.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

RED, BLUE, YELLOW, GREEN = "#C8102E", "#1F4E9C", "#E3A800", "#5FA65A"
SHOWN_LEADS = ("II", "V2", "V5")


def choose_cases(scores: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """scores: ecg_id, reference (list of superclasses), p_<label> columns. Returns four rows with kind and focus."""
    ref = scores.reference
    only_norm = scores[ref.map(lambda r: list(r) == ["NORM"])]
    mi = scores[ref.map(lambda r: "MI" in r)]
    p = scores[[f"p_{k}" for k in labels]].to_numpy()
    conf = np.maximum(p, 1 - p).mean(1)
    review = scores.iloc[[int(conf.argmin())]]
    focus_review = labels[int(np.abs(review[[f"p_{k}" for k in labels]].to_numpy()[0] - 0.5).argmin())]
    picks = [only_norm.nlargest(1, "p_NORM").assign(kind="normal, correct", focus="NORM"),
             mi.nlargest(1, "p_MI").assign(kind="infarction, found", focus="MI"),
             mi.nsmallest(1, "p_MI").assign(kind="infarction, missed", focus="MI"),
             review.assign(kind="sent to expert review", focus=focus_review)]
    return pd.concat(picks).reset_index(drop=True)


def occlusion_time(x: np.ndarray, prob: Callable[[np.ndarray], np.ndarray], cls: int, window: int,
                   stride: int) -> np.ndarray:
    """x: (12, T) normalised. Drop in the class score when [t, t+window) is zeroed in all leads, averaged per sample."""
    t_len = x.shape[-1]
    starts = list(range(0, t_len - window + 1, stride))
    if starts[-1] != t_len - window:
        starts.append(t_len - window)
    batch = np.repeat(x[None], len(starts) + 1, 0)
    for n, s in enumerate(starts, 1):
        batch[n, :, s:s + window] = 0
    p = prob(batch)[:, cls]
    heat, count = np.zeros(t_len), np.zeros(t_len)
    for s, d in zip(starts, p[0] - p[1:]):
        heat[s:s + window] += d
        count[s:s + window] += 1
    return heat / np.maximum(count, 1)


def draw(cases: List[Dict], leads: Sequence[str], fs: int, labels: Sequence[str], thresholds: Dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = [list(leads).index(l) for l in SHOWN_LEADS]
    fig, axes = plt.subplots(len(cases), 2, figsize=(7.2, 1.75 * len(cases)), gridspec_kw={"width_ratios": [4.2, 1]})
    axes = np.atleast_2d(axes)
    for (ax, axp), c in zip(axes, cases):
        sig = c["signal_mv"]
        t = np.arange(sig.shape[1]) / fs
        heat = np.clip(c["heat"], 0, None)
        if heat.max() > 0:
            h = heat / heat.max()
            for k in range(len(t) - 1):
                if h[k] > 0.15:
                    ax.axvspan(t[k], t[k + 1], color=RED, alpha=0.35 * h[k], lw=0)
        for n, i in enumerate(idx):
            off = -2.2 * n
            ax.plot(t, sig[i] + off, color=BLUE, lw=0.6)
            ax.text(-0.15, off, SHOWN_LEADS[n], ha="right", va="center", fontsize=7)
        ax.set_xlim(0, t[-1]); ax.set_yticks([]); ax.set_xlabel("s", fontsize=7, labelpad=1)
        ax.tick_params(labelsize=6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ref = ", ".join(c["reference"]) or "none"
        ax.set_title(f"{c['kind']} (ECG {c['ecg_id']}; reference: {ref}; shading: {c['focus']})", fontsize=7.5,
                     loc="left")
        p = [c["p"][k] for k in labels]
        cols = [GREEN if k in c["reference"] else YELLOW for k in labels]
        axp.barh(labels[::-1], p[::-1], color=cols[::-1])
        for j, k in enumerate(labels[::-1]):
            axp.plot([thresholds[k]] * 2, [j - 0.4, j + 0.4], color=RED, lw=1)
        axp.set_xlim(0, 1); axp.tick_params(labelsize=6)
        for s in ("top", "right"):
            axp.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "ptbxl_cases.pdf"); fig.savefig(out / "ptbxl_cases.png", dpi=200)
    plt.close(fig)


def run(x_mv: np.ndarray, meta: pd.DataFrame, prob: Callable[[np.ndarray], np.ndarray], cfg: dict, out_dir: str,
        window_s: float = 0.5, stride_s: float = 0.1) -> dict:
    """x_mv: (N, 12, T) in mV for the rows of meta (ecg_id, reference list). prob takes normalised (B, 12, T)."""
    labels, fs = list(cfg["labels"]), int(cfg["input"]["sampling_rate_hz"])
    mean = np.array(cfg["input"]["mean"], np.float32)[:, None]
    std = np.array(cfg["input"]["std"], np.float32)[:, None]
    xn = ((x_mv - mean) / std).astype(np.float32)
    p = np.concatenate([prob(xn[i:i + 256]) for i in range(0, len(xn), 256)])
    scores = meta[["ecg_id", "reference"]].copy().reset_index(drop=True)
    for j, k in enumerate(labels):
        scores[f"p_{k}"] = p[:, j]
    chosen = choose_cases(scores, labels)
    cases = []
    for c in chosen.itertuples():
        i = int(np.flatnonzero(scores.ecg_id.to_numpy() == c.ecg_id)[0])
        cases.append({"ecg_id": int(c.ecg_id), "kind": c.kind, "focus": c.focus, "reference": list(c.reference),
                      "p": {k: float(p[i, j]) for j, k in enumerate(labels)}, "signal_mv": x_mv[i],
                      "heat": occlusion_time(xn[i], prob, labels.index(c.focus), int(window_s * fs),
                                             int(stride_s * fs))})
    out = Path(out_dir)
    draw(cases, cfg["input"]["leads"], fs, labels, cfg["thresholds"], out)
    summary = {"rule": __doc__.split("\n\n")[1].strip(), "ecgs_scored": int(len(scores)), "window_s": window_s,
               "stride_s": stride_s, "shown_leads": list(SHOWN_LEADS),
               "cases": [{k: c[k] for k in ("ecg_id", "kind", "focus", "reference")} |
                         {"p": {k: round(v, 4) for k, v in c["p"].items()}} for c in cases]}
    s = scores.copy(); s["reference"] = s.reference.map(lambda r: " ".join(r))
    s.to_csv(out / "fold10_scores_released_model.csv", index=False)
    (out / "case_figure.json").write_text(json.dumps(summary, indent=1))
    return summary
