import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.cleaning import clean_data
from src.data import load_data
from src.preprocessing import FEATURES, build_pipeline, x_y
from src.split import split_data


@pytest.fixture(scope="module")
def parts():
    df, _ = clean_data(load_data())
    return split_data(df)


def test_split_sizes(parts):
    train, val, test = parts
    assert (len(train), len(val), len(test)) == (273, 91, 92)


def test_no_row_in_two_parts(parts):
    train, val, test = parts
    ids = [set(p.index) for p in parts]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]


def test_split_is_stratified(parts):
    rates = [p["failure"].mean() for p in parts]
    assert max(rates) - min(rates) < 0.02


def test_same_seed_gives_same_split():
    df, _ = clean_data(load_data())
    a = split_data(df)[2]
    b = split_data(df)[2]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("val, test", [(0, 0.2), (0.5, 0.5), (0.2, 1.2)])
def test_bad_split_sizes_raise(val, test):
    df, _ = clean_data(load_data())
    with pytest.raises(ValueError):
        split_data(df, val_size=val, test_size=test)


def test_imputer_uses_training_median_only(parts):
    train, val, _ = parts
    X_train, y_train = x_y(train)
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)

    imputer = pipe.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    expected = X_train["material_flexibility"].median()
    assert imputer.statistics_[0] == pytest.approx(expected)


def test_pipeline_handles_missing_values(parts):
    train, val, _ = parts
    X_train, y_train = x_y(train)
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)

    X_val, _ = x_y(val)
    X_val = X_val.copy()
    X_val.iloc[0, :] = None   # a completely empty row should still get a prediction
    assert len(pipe.predict(X_val)) == len(X_val)


def test_x_y_reports_missing_columns(parts):
    train = parts[0].drop(columns=["asset_density"])
    with pytest.raises(KeyError, match="asset_density"):
        x_y(train)
    assert "asset_density" in FEATURES
