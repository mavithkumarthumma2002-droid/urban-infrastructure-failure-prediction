import pandas as pd
import pytest

from src.evaluate import choose_final, compute_test_scores
from src.models import candidate_models


def make_results(f1_values, models):
    return pd.DataFrame({
        "Hyperparameters": [params for _, params, _ in models][:len(f1_values)],
        "Validation F1": f1_values,
    })


def test_tie_goes_to_the_first_model():
    models = candidate_models()
    f1 = [0.5] * len(models)
    f1[3] = 0.939    # a logistic regression
    f1[19] = 0.939   # a neural network with the same score
    assert choose_final(make_results(f1, models), models) == 3


def test_empty_results_raise():
    models = candidate_models()
    with pytest.raises(ValueError):
        choose_final(make_results([], models), models)


def test_results_out_of_date_raise():
    models = candidate_models()
    with pytest.raises(ValueError, match="rerun"):
        choose_final(make_results([0.9, 0.8], models), models)


def test_results_in_wrong_order_raise():
    models = candidate_models()
    results = make_results([0.5] * len(models), models).iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="rerun"):
        choose_final(results, models)


def test_scores_from_known_predictions():
    y_true = [1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 0, 0, 1]
    s = compute_test_scores(y_true, y_pred)
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (2, 1, 1, 4)
    assert s["accuracy"] == pytest.approx(6 / 8)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)


def test_scores_when_nothing_is_predicted_as_failure():
    s = compute_test_scores([1, 0, 0], [0, 0, 0])
    assert s["precision"] == 0
    assert s["f1"] == 0
