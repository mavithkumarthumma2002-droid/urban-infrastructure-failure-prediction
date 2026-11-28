import pandas as pd
import pytest

from src.cleaning import clean_data
from src.data import load_data
from src.models import best_per_type, candidate_models, evaluate
from src.split import split_data


def test_candidate_grid():
    models = candidate_models()
    families = [m[0] for m in models]
    assert len(models) == 23
    assert families.count("Logistic regression") == 5
    assert families.count("Decision tree") == 6
    assert families.count("Neural network") == 12
    # simplest model type must come first for the tie-break
    assert families[0] == "Logistic regression"


def test_evaluate_gives_valid_scores():
    df, _ = clean_data(load_data())
    train, val, _ = split_data(df)
    results = evaluate(candidate_models()[:3], train, val)

    assert len(results) == 3
    assert results["Validation F1"].between(0, 1).all()
    assert results["Validation accuracy"].between(0, 1).all()


def test_evaluate_with_no_models_raises():
    df, _ = clean_data(load_data())
    train, val, _ = split_data(df)
    with pytest.raises(RuntimeError):
        evaluate([], train, val)


def test_best_per_type_keeps_first_on_tie():
    results = pd.DataFrame({
        "Model": ["A", "A", "B"],
        "Hyperparameters": ["small", "big", "x"],
        "Validation F1": [0.9, 0.9, 0.8],
    })
    best = best_per_type(results)
    assert list(best["Hyperparameters"]) == ["small", "x"]
