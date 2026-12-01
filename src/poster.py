"""Build the final A3 poster.

Creates poster/poster.pptx (editable) and poster/poster.pdf (for Canvas).
The PDF is exported through PowerPoint, so that part only works on Windows
with PowerPoint installed. Otherwise open the pptx and save it as PDF.

    python main.py poster
"""
import json

import pandas as pd
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm

from src.config import FIGURES_DIR, POSTER_DIR, TABLES_DIR
from src.poster_layout import (ACCENT, GAP, GREY, LEFT_X, MARGIN, PAGE_H, PAGE_W, RIGHT_X,
                               WHITE, Poster, bold)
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
    imp = data["importance"]
    winter, summer = round(season["winter"] * 100), round(season["summer"] * 100)
    n_models = len(results)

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

    def method(x, y, w):
        steps = [
            ("Explore: ", f"{n_total} blocks, {data['failure_rate']:.1%} failures; histograms of every variable."),
            ("Clean: ", "fixed typos and impossible values, dropped inspector_id."),
            ("Split: ", f"60/20/20 train/validation/test ({n_train}/{n_val}/{n_test}), stratified [2]."),
            ("Prepare (train only): ", "median fill, scaling, one-hot encoding."),
            ("Train: ", f"{n_models} models across the 3 types, in Python with scikit-learn [1]."),
            ("Tune: ", f"compare all {n_models} on the validation set using F1 [3]."),
            ("Select: ", "best validation F1; on a tie, the simpler model [4]."),
            ("Test: ", "retrain on train + validation, test once on the test set."),
            ("Explain: ", "permutation importance of each variable [5]."),
        ]
        paras = [[(f"{i}.\t", {"bold": True, "color": ACCENT}), bold(head), (body, {})]
                 for i, (head, body) in enumerate(steps, 1)]
        return poster.text(x, y, w, paras, hanging=0.6, space_after=0.08)

    def variables(x, y, w):
        rows = [
            ["Variable", "Treated as"],
            ["material_flexibility, structural_mass_ratio, recent_precipitation, "
             "infrastructure_age, surface_debris, vibration_exposure, asset_density",
             "Numeric (continuous)"],
            ["moisture_stress (steps of 0.01)", "Numeric (discrete)"],
            ["inspection_season, inspection_window", "Categorical"],
            ["failure", "Categorical (target)"],
            ["inspector_id", "Not used (record ID)"],
        ]
        h = poster.table(x, y, [w - 4.9, 4.9], rows, header_cols=0) + 0.25
        h += poster.text(x, y + h, w, [[bold("Consequence: "),
            ("season is categorical (one-hot), so each season gets its own effect. As a number 1 to 4 "
             f"it would imply a false order and miss the real pattern: {winter}% failures in winter, "
             f"{summer}% in summer.", {})]])
        return h

    def cleaning(x, y, w):
        h = poster.picture(FIGURES_DIR / "poster_cleaning.png", x, y, w) + 0.25
        h += poster.text(x, y + h, w, [
            [bold("Error: "), ("two blocks have material_flexibility = 91.16, far outside all others "
                               "(25 to 40.5); the same value in unrelated blocks means an entry error.", {})],
            [bold("Operation: "), ("set both to missing, filled later with the training median.", {})],
        ])
        return h

    def insight(x, y, w):
        others = imp.drop("inspection_season").max()
        h = poster.picture(FIGURES_DIR / "poster_importance.png", x, y, w) + 0.25
        h += poster.text(x, y + h, w, [[bold("Season drives the model: "),
            (f"shuffling it cuts test F1 by {imp['inspection_season']:.2f}, no other variable by more than "
             f"{others:.2f}. Failures rise from {winter}% in winter to {summer}% in summer; most numeric "
             "stresses also peak in summer, so they add little on top of season.", {})]])
        return h

    def f1_rows(family, label):
        sub = results[results["Model"] == family]
        values = [p.split("=")[1] for p in sub["Hyperparameters"]]
        f1 = [f"{v:.3f}" for v in sub["Validation F1"]]
        best_col = int(sub["Validation F1"].values.argmax()) + 1
        return [[label] + values, ["Val. F1"] + f1], {(1, best_col)}

    def models(x, y, w):
        h = poster.text(x, y, w, [[bold("Metric: "), ("validation F1 for the failure class. Best of each "
                                                      "model type in orange.", {})]])
        for family, label in [("Logistic regression", "C"), ("Decision tree", "max_depth")]:
            h += 0.1
            h += poster.text(x, y + h, w, [[bold(family)]], space_after=0.06)
            rows, best = f1_rows(family, label)
            n = len(rows[0]) - 1
            h += poster.table(x, y + h, [2.4] + [(w - 2.4) / n] * n, rows, highlight=best)

        # the network has two hyperparameters, so show it as a grid
        h += 0.1
        h += poster.text(x, y + h, w, [[bold("Neural network")]], space_after=0.06)
        nn = results[results["Model"] == "Neural network"].copy()
        nn["hidden"] = nn["Hyperparameters"].str.extract(r"hidden=(\(.*?\))")[0]
        nn["alpha"] = nn["Hyperparameters"].str.extract(r"alpha=([\d.]+)")[0]
        grid = nn.pivot(index="hidden", columns="alpha", values="Validation F1")
        grid = grid.loc[nn["hidden"].unique(), nn["alpha"].unique()]
        rows = [["hidden \\ alpha"] + list(grid.columns)]
        rows += [[idx] + [f"{v:.3f}" for v in grid.loc[idx]] for idx in grid.index]
        r, c = divmod(int(grid.values.argmax()), grid.shape[1])
        h += poster.table(x, y + h, [3.6] + [(w - 3.6) / 3] * 3, rows, highlight={(r + 1, c + 1)})

        h += 0.25
        h += poster.text(x, y + h, w, [[bold("Choice of values: "),
            ("C and alpha in steps of x10, as their effect is multiplicative; depth and hidden size from "
             "small to large, to span under- to over-fitting [2].", {})]])
        return h

    def final_model(x, y, w):
        best_f1 = results["Validation F1"].max()
        winner = s["model"].split(" (")[0]
        tied = results[(results["Validation F1"] == best_f1) & (results["Model"] != winner)]["Model"].unique()
        if len(tied):
            why = (f"tied with the {' and '.join(t.lower() for t in tied)} (validation F1 {best_f1:.3f}), "
                   "so we chose it as the simpler, more explainable model [4].")
        else:
            why = f"had the best validation F1 ({best_f1:.3f}) [4]."
        caught, failures = s["tp"], s["tp"] + s["fn"]
        h = poster.text(x, y, w, [[bold(s["model"] + " "),
            (f"{why} Retrained on train + validation, tested once on {n_test} unseen blocks.", {})]])
        h += 0.15
        pic_w = 6.4
        pic_h = poster.picture(FIGURES_DIR / "poster_confusion_matrix.png", x, y + h, pic_w)
        text_h = poster.text(x + pic_w + 0.3, y + h + 0.2, w - pic_w - 0.3, [
            [bold("What it tells us: "), (f"the model catches {caught} of {failures} failures "
                                          f"({caught / failures:.0%}) with only {s['fp']} false alarms, so it "
                                          "is useful for ranking blocks for inspection.", {})],
            (f"The {s['fn']} missed failures are the costly error; a lower threshold would catch more, at "
             "the price of more false alarms. Test F1 is a little below validation, as expected."),
        ])
        h += max(pic_h, text_h + 0.2) + 0.2

        tiles = [("Test accuracy", s["accuracy"]), ("Test precision", s["precision"]),
                 ("Test recall", s["recall"]), ("Test F1", s["f1"])]
        tw, th = (w - 3 * 0.25) / 4, 1.75
        for i, (name, value) in enumerate(tiles):
            bx = x + i * (tw + 0.25)
            poster.box(bx, y + h, tw, th, WHITE, radius=0.08)
            poster.text(bx, y + h + 0.1, tw, [[(f"{value:.2f}", {"bold": True, "size": 24, "color": ACCENT})]],
                        align=PP_ALIGN.CENTER, space_after=0)
            poster.text(bx, y + h + 1.15, tw, [name], align=PP_ALIGN.CENTER, space_after=0)
        return h + th

    def references(x, y, w):
        return poster.text(x, y, w, REFERENCES, space_after=0.08)

    y = poster.section(LEFT_X, top, 2, "Method: the steps we followed", method)
    y = poster.section(LEFT_X, y, 3, "Variables and how they were treated", variables)
    y = poster.section(LEFT_X, y, 4, "Data cleaning with a histogram", cleaning)
    left_bottom = poster.section(LEFT_X, y, 7, "Extra insight: what drives failure?", insight) - GAP
    left_card = poster.last_card

    y = poster.section(RIGHT_X, top, 5, "Models, hyperparameters and metric", models)
    y = poster.section(RIGHT_X, y, 6, "Final model and test results", final_model)
    right_bottom = poster.section(RIGHT_X, y, 8, "References", references) - GAP
    right_card = poster.last_card

    # stretch the last card of the shorter column so both columns end level
    bottom = max(left_bottom, right_bottom)
    for card, col_bottom in [(left_card, left_bottom), (right_card, right_bottom)]:
        if col_bottom < bottom:
            card.height = Cm(card.height.cm + bottom - col_bottom)
    return bottom


def export_pdf(pptx_file, pdf_file):
    """Save the pptx as PDF through PowerPoint. Returns True if it worked."""
    try:
        import win32com.client
    except ImportError:
        print("pywin32 not installed, can't export the PDF automatically")
        return False

    app = None
    try:
        app = win32com.client.Dispatch("PowerPoint.Application")
        deck = app.Presentations.Open(str(pptx_file), True, False, False)   # read only, no window
        deck.SaveAs(str(pdf_file), 32)                                      # 32 = PDF format
        deck.Close()
        return True
    except Exception as err:   # PowerPoint missing, file open somewhere else, etc.
        print(f"PDF export failed: {err}")
        return False
    finally:
        if app is not None and app.Presentations.Count == 0:
            app.Quit()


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
    if export_pdf(PPTX_FILE, PDF_FILE):
        print("Saved", PDF_FILE.name)
    else:
        print("Open poster.pptx in PowerPoint and use File > Save As > PDF instead.")


if __name__ == "__main__":
    main()
