"""Build the final A3 poster.

Creates poster/poster.pptx (editable) and poster/poster.pdf (for Canvas).
The PDF is exported through PowerPoint, so that part only works on Windows
with PowerPoint installed. Otherwise open the pptx and save it as PDF.

    python main.py poster
"""
import json

import pandas as pd
from pptx.enum.text import PP_ALIGN

from src.config import POSTER_DIR, TABLES_DIR
from src.poster_layout import ACCENT, GREY, MARGIN, PAGE_H, PAGE_W, Poster, bold
from src.split import load_split

STUDENT_NUMBER = "XXXXXXXX"   # put the student number here before exporting

PPTX_FILE = POSTER_DIR / "poster.pptx"
PDF_FILE = POSTER_DIR / "poster.pdf"

REFERENCES = [
    "[1] Pedregosa, F. et al. (2011) Scikit-learn: machine learning in Python. J. Machine Learning "
    "Research, 12, 2825-2830.",
    "[2] Hastie, T., Tibshirani, R. and Friedman, J. (2009) The Elements of Statistical Learning. "
    "2nd edn. Springer.",
    "[3] Saito, T. and Rehmsmeier, M. (2015) The precision-recall plot is more informative than the "
    "ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 10(3), e0118432.",
    "[4] Domingos, P. (2012) A few useful things to know about machine learning. Communications of "
    "the ACM, 55(10), 78-87.",
    "[5] Breiman, L. (2001) Random forests. Machine Learning, 45, 5-32.",
    "[6] Hunter, J.D. (2007) Matplotlib: a 2D graphics environment. Computing in Science & "
    "Engineering, 9(3), 90-95.",
    "All charts were made by the author in Python; no outside illustrations were used.",
]


def read_inputs():
    files = {
        "results": TABLES_DIR / "model_results.csv",
        "scores": TABLES_DIR / "test_scores.json",
        "importance": TABLES_DIR / "feature_importance.csv",
        "season": TABLES_DIR / "failure_rate_by_season.csv",
    }
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing result files {missing} - run `python main.py models evaluate` first")

    parts = load_split()
    return {
        "results": pd.read_csv(files["results"]),
        "scores": json.loads(files["scores"].read_text()),
        "importance": pd.read_csv(files["importance"], index_col=0)["F1 drop"],
        "season": pd.read_csv(files["season"], index_col=0)["failure rate"],
        "split": [len(part) for part in parts],
        "failure_rate": pd.concat(parts)["failure"].mean(),
    }


def build(poster, data):
    results, s = data["results"], data["scores"]
    n_train, n_val, n_test = data["split"]
    n_total = n_train + n_val + n_test
    season = data["season"]
    winter, summer = round(season["winter"] * 100), round(season["summer"] * 100)

    # 1. header with the student number
    poster.text(MARGIN, 0.9, 12, [[("Student number: ", {"bold": True, "size": 16}),
                                   (STUDENT_NUMBER, {"bold": True, "size": 16, "color": ACCENT})]])
    poster.text(PAGE_W - MARGIN - 12, 0.95, 12, [[("Machine Learning  |  Autumn 2026", {"size": 14, "color": GREY})]],
                align=PP_ALIGN.RIGHT)
    poster.text(MARGIN, 1.75, PAGE_W - 2 * MARGIN,
                [[("Predicting Urban Infrastructure Failure", {"bold": True, "size": 36})]], space_after=0)
    poster.text(MARGIN, 3.35, PAGE_W - 2 * MARGIN,
                [[(f"Logistic regression, decision tree and neural network compared on {n_total} monitored "
                   "city blocks (fictional data)", {"size": 15, "color": GREY})]])
    top = 4.5
    return top


def main():
    if STUDENT_NUMBER == "XXXXXXXX":
        print("Reminder: STUDENT_NUMBER is still the placeholder")

    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    poster = Poster()
    bottom = build(poster, read_inputs())
    print(f"Content ends at {bottom:.1f} cm (page limit {PAGE_H - MARGIN:.1f} cm)")
    if bottom > PAGE_H - MARGIN + 0.01:
        print("WARNING: content runs past the bottom margin")

    poster.save(PPTX_FILE, title="Predicting Urban Infrastructure Failure")
    print("Saved", PPTX_FILE.name)


if __name__ == "__main__":
    main()
