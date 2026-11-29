"""Choose the final model and test it on the test set.

* final model = highest validation F1, on a tie the simpler model wins
* retrain it on train + validation (more data, same settings)
* test ONCE on the test set -> confusion matrix and scores

    python main.py evaluate
"""
import json

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)

from src.config import TABLES_DIR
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
    return int(results["Validation F1"].idxmax())


def test_scores(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    results_file = TABLES_DIR / "model_results.csv"
    if not results_file.exists():
        raise FileNotFoundError("model_results.csv not found - run `python main.py models` first")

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
    scores = test_scores(y_test, final.predict(X_test))
    scores["model"] = f"{family} ({params})"
    (TABLES_DIR / "test_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")

    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
