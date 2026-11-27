"""Preprocessing shared by all the models.

Numbers: missing values -> training median, then standardised.
Categories: one-hot encoded.
Because it is all inside one sklearn Pipeline, fit() only ever sees the
training data, so the validation and test sets can't leak into it.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_COLS, NUMERIC_COLS, TARGET

FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


def build_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        # ignore any category that only appears outside the training data
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])


def build_pipeline(model):
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def x_y(df):
    """Split a frame into features and target."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    return df[FEATURES], df[TARGET]
