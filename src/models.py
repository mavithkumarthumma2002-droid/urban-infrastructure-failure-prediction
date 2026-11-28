"""Train the three model types with different hyperparameters.

Every candidate is fitted on the training set and scored on the validation
set. The metric is F1 for the failure class, because the dummy baseline
showed that accuracy is misleading with only 37% failures.

    python main.py models
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, TABLES_DIR
from src.preprocessing import build_pipeline, x_y
from src.split import load_split

# C and alpha change things multiplicatively, so they go up in steps of x10.
# Tree depth and hidden layer size go from small (underfit) to large (overfit).
LR_C = [0.01, 0.1, 1, 10, 100]
TREE_DEPTHS = [2, 3, 4, 5, 8, None]
NN_HIDDEN = [(5,), (10,), (20,), (10, 10)]
NN_ALPHA = [0.0001, 0.01, 1.0]


def candidate_models():
    """List of (model type, hyperparameter text, unfitted model).

    The order matters: simplest model type first. If two models tie on
    validation F1 later on, the one that comes first is picked.
    """
    models = []
    for c in LR_C:
        models.append(("Logistic regression", f"C={c}", LogisticRegression(C=c, max_iter=1000)))
    for depth in TREE_DEPTHS:
        models.append(("Decision tree", f"max_depth={depth}",
                       DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)))
    for hidden in NN_HIDDEN:
        for alpha in NN_ALPHA:
            models.append(("Neural network", f"hidden={hidden}, alpha={alpha}",
                           MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha,
                                         max_iter=2000, random_state=RANDOM_STATE)))
    return models


def evaluate(models, train, val):
    X_train, y_train = x_y(train)
    X_val, y_val = x_y(val)

    rows = []
    for family, params, model in models:
        pipe = build_pipeline(model).fit(X_train, y_train)
        pred = pipe.predict(X_val)
        rows.append({
            "Model": family,
            "Hyperparameters": params,
            "Validation F1": round(f1_score(y_val, pred, zero_division=0), 3),
            "Validation accuracy": round(accuracy_score(y_val, pred), 3),
        })
    return pd.DataFrame(rows)


def best_per_type(results):
    # stable sort keeps the original order on ties, so the simpler setting wins
    ordered = results.sort_values("Validation F1", ascending=False, kind="stable")
    return ordered.groupby("Model", sort=False).head(1)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train, val, _ = load_split()

    results = evaluate(candidate_models(), train, val)
    best = best_per_type(results)

    results.to_csv(TABLES_DIR / "model_results.csv", index=False)
    best.to_csv(TABLES_DIR / "best_per_model.csv", index=False)

    print(results.to_string(index=False))
    print("\nBest of each type:")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
