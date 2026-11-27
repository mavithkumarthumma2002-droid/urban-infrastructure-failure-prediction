"""First baseline models on the validation set.

1. A dummy model that always predicts "no failure".
2. Logistic regression with default settings.

The dummy model shows why accuracy is not a good metric here: it gets
about 63% accuracy without ever finding a single failure.

    python main.py baseline
"""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.config import TABLES_DIR
from src.preprocessing import build_pipeline, x_y
from src.split import load_split


def score(model, X_train, y_train, X_val, y_val):
    pipe = build_pipeline(model).fit(X_train, y_train)
    pred = pipe.predict(X_val)
    return {
        "Validation F1": round(f1_score(y_val, pred, zero_division=0), 3),
        "Validation accuracy": round(accuracy_score(y_val, pred), 3),
    }


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train, val, _ = load_split()   # test set is not touched until the very end
    X_train, y_train = x_y(train)
    X_val, y_val = x_y(val)

    models = {
        "Always 'no failure'": DummyClassifier(strategy="most_frequent"),
        "Logistic regression (default)": LogisticRegression(max_iter=1000),
    }
    rows = [{"Model": name, **score(m, X_train, y_train, X_val, y_val)} for name, m in models.items()]
    results = pd.DataFrame(rows)
    results.to_csv(TABLES_DIR / "baseline_results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
