"""Choose the final model and test it on the test set.

* final model = highest validation F1, on a tie the simpler model wins
* retrain it on train + validation (more data, same settings)
* test ONCE on the test set -> confusion matrix and scores
* permutation importance to see which variables the model relies on

    python main.py evaluate
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)

from src.config import FIGURES_DIR, RANDOM_STATE, TABLES_DIR
from src.data import TARGET
from src.models import candidate_models
from src.preprocessing import build_pipeline, x_y
from src.split import load_split


def choose_final(results, models):
    """Index of the best model in the results table.

    idxmax returns the first maximum, and the candidates are listed simplest
    type first, so a tie goes to the simpler model.
    """
    if results.empty:
        raise ValueError("results table is empty")
    # row i of the results has to be model i, otherwise we'd pick the wrong one
    if list(results["Hyperparameters"]) != [params for _, params, _ in models]:
        raise ValueError("results and candidate list don't match - rerun `python main.py models`")
    return int(results["Validation F1"].idxmax())


def compute_test_scores(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_confusion(scores, n, out_file):
    cm = [[scores["tn"], scores["fp"]], [scores["fn"], scores["tp"]]]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(np.array(cm),
                           display_labels=["No failure", "Failure"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Test set (n={n})")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def importance(model, X, y):
    """How much test F1 drops when each column is shuffled (30 repeats)."""
    imp = permutation_importance(model, X, y, scoring="f1", n_repeats=30, random_state=RANDOM_STATE)
    return pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)


def plot_importance(imp, out_file):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color="steelblue")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Drop in test F1 when shuffled")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    results_file = TABLES_DIR / "model_results.csv"
    if not results_file.exists():
        raise FileNotFoundError("model_results.csv not found - run `python main.py models` first")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(results_file)
    models = candidate_models()
    best = choose_final(results, models)
    family, params, model = models[best]
    print(f"Final model: {family} ({params})")

    train, val, test = load_split()
    train_val = pd.concat([train, val])
    X_tv, y_tv = x_y(train_val)
    X_test, y_test = x_y(test)

    final = build_pipeline(clone(model)).fit(X_tv, y_tv)
    scores = compute_test_scores(y_test, final.predict(X_test))
    scores["model"] = f"{family} ({params})"
    (TABLES_DIR / "test_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    plot_confusion(scores, len(test), FIGURES_DIR / "confusion_matrix_test.png")

    imp = importance(final, X_test, y_test)
    imp.round(3).to_csv(TABLES_DIR / "feature_importance.csv", header=["F1 drop"])
    plot_importance(imp, FIGURES_DIR / "feature_importance.png")

    # failure rate per season over all rows, to explain the importance result
    full = pd.concat([train_val, test])
    season = full.groupby("inspection_season")[TARGET].mean().sort_values()
    season.round(3).to_csv(TABLES_DIR / "failure_rate_by_season.csv", header=["failure rate"])

    print(json.dumps(scores, indent=2))
    print("\nPermutation importance:\n", imp.round(3).to_string())
    print("\nFailure rate by season:\n", season.round(2).to_string())


if __name__ == "__main__":
    main()
