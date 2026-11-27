"""Split the cleaned data into train / validation / test.

60% train, 20% validation, 20% test. The split is stratified on failure so
every part keeps roughly the same 37% failure rate.

    python main.py split
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import CLEAN_FILE
from src.config import PROCESSED_DIR, RANDOM_STATE
from src.data import TARGET

SPLIT_NAMES = ("train", "val", "test")


def split_data(df, val_size=0.2, test_size=0.2, seed=RANDOM_STATE):
    """Return train, validation and test frames."""
    if not 0 < val_size < 1 or not 0 < test_size < 1 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be between 0 and 1 and add up to less than 1")

    # first cut off validation + test together, then split that part in two
    holdout = val_size + test_size
    train, rest = train_test_split(df, test_size=holdout, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=test_size / holdout,
                                 stratify=rest[TARGET], random_state=seed)
    return train, val, test


def load_split():
    """Read the three csv files written by main()."""
    files = [PROCESSED_DIR / f"{name}.csv" for name in SPLIT_NAMES]
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"{f.name} not found - run `python main.py split` first")
    return [pd.read_csv(f) for f in files]


def main():
    if not CLEAN_FILE.exists():
        raise FileNotFoundError("cleaned_data.csv not found - run `python main.py clean` first")

    df = pd.read_csv(CLEAN_FILE)
    parts = split_data(df)

    for name, part in zip(SPLIT_NAMES, parts):
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(part):3d} rows, failure rate {part[TARGET].mean():.1%}")


if __name__ == "__main__":
    main()
