"""Add the example-records figure to the model card MHkhan50/ptbxl-ecg-resnet.

    python3 hf/update_card_cases.py            # dry run
    python3 hf/update_card_cases.py --apply    # upload (needs `hf auth login`)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cardtool import update_card  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "MHkhan50/ptbxl-ecg-resnet"
FIG = ROOT / "results" / "case_figure" / "ptbxl_cases.png"

SECTION = """## Example records

Four fold-10 records scored by this model, chosen by a fixed rule rather than by eye: the most confident normal ECG,
the most confident infarction (MI), the MI the model scores lowest, and the record with the lowest confidence (the one
the selective rule sends to expert review first). Shading shows how much the score of the record's class drops when a
0.5 s window is blanked in all twelve leads (leads II, V2 and V5 shown).

![Example records with time-occlusion shading](figures/ptbxl_cases.png)

The missed infarction is scored as normal with high confidence (NORM 0.98, MI 0.002). This is not rare: of the 550
fold-10 records with an MI label, 107 fall below the MI threshold, 64 of them are called NORM, and only 16 of the 107
are set aside by the confidence rule. A low score therefore does not rule out an infarction.

Code: `src/cardionet/casefig.py` and `notebooks/ptbxl_case_figure_cpu.ipynb` in
https://github.com/MHKhan50/ptbxl-ecg-superclass-benchmark. Research use only; not a medical device."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    update_card(REPO, "model", [("example-records", SECTION, "## Files")],
                [(FIG, "figures/ptbxl_cases.png")], "Example records with time-occlusion shading", a.apply)


if __name__ == "__main__":
    main()
