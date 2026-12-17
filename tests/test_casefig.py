import json

import numpy as np
import pandas as pd

from cardionet.casefig import choose_cases, occlusion_time, run

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


def _scores():
    return pd.DataFrame({"ecg_id": [1, 2, 3, 4, 5], "reference": [["NORM"], ["NORM", "CD"], ["MI"], ["MI", "STTC"], ["HYP"]],
                         "p_NORM": [0.97, 0.99, 0.1, 0.4, 0.2], "p_MI": [0.01, 0.02, 0.95, 0.05, 0.1],
                         "p_STTC": [0.0, 0.1, 0.2, 0.5, 0.1], "p_CD": [0.0, 0.6, 0.1, 0.1, 0.1],
                         "p_HYP": [0.0, 0.1, 0.1, 0.1, 0.48]})


def test_choose_cases_rule():
    c = choose_cases(_scores(), LABELS)
    assert list(c.ecg_id)[:3] == [1, 3, 4]
    assert list(c.kind) == ["normal, correct", "infarction, found", "infarction, missed", "sent to expert review"]
    assert c.focus.tolist()[:3] == ["NORM", "MI", "MI"]


def test_occlusion_time_finds_the_window():
    x = np.zeros((12, 100), np.float32); x[:, 40:50] = 1

    def prob(b):
        v = b[:, 1, 40:50].mean(1)
        return np.stack([v] * 5, 1)

    h = occlusion_time(x, prob, 1, 10, 5)
    assert h[40:50].min() > 0 and h[:30].max() == 0 and h[60:].max() == 0


def test_run_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    cfg = {"labels": LABELS, "thresholds": dict(zip(LABELS, [0.45, 0.25, 0.4, 0.4, 0.25])),
           "input": {"sampling_rate_hz": 100, "leads": ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                     "mean": [0.0] * 12, "std": [1.0] * 12}}
    x = rng.normal(size=(5, 12, 1000)).astype(np.float32)
    s = _scores()

    def prob(b):
        return 1 / (1 + np.exp(-b[:, :5, :].mean(2) * 3))

    out = run(x, s[["ecg_id", "reference"]], prob, cfg, str(tmp_path))
    assert len(out["cases"]) == 4 and (tmp_path / "ptbxl_cases.png").exists()
    json.loads((tmp_path / "case_figure.json").read_text())
