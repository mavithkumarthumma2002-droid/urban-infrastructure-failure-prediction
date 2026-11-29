# Urban Infrastructure Failure Prediction

Machine Learning assignment, Autumn 2026.

Predicting whether a city block will have a localised infrastructure failure
(1) or not (0) from environmental, structural and operational measurements.
Three model types will be compared: logistic regression, a decision tree and
a neural network. The results go on a single A3 infographic poster.

The data is fictional (456 city blocks, `data/urbandata.csv`).

## Data cleaning

Problems found while exploring the data and what was done about them:

- `inspection_season` had one "sumer" and `inspection_window` one "morni7ng".
  Both fixed, and any other unknown category now stops the run with an error.
- Two blocks had `material_flexibility` = 91.16 when every other value is
  between 25 and 40.5. Set to missing (the rest of those rows is kept).
- `inspector_id` is only the ID of the engineer who checked the record, so
  it is dropped.
- 13 cells are missing after this. They are filled with the training-set
  median inside the model pipeline later, so the test data can't leak in.

## Split and metric

- 60% train, 20% validation, 20% test (273 / 91 / 92 rows), stratified on
  `failure` so every part keeps about 37% failures. The test set is only
  used once, at the very end.
- Median fill, scaling and one-hot encoding happen inside a scikit-learn
  pipeline that is fitted on the training rows only.
- Models are compared on F1 for the failure class. A dummy model that always
  predicts "no failure" already gets 64% accuracy on the validation set but
  an F1 of 0, so accuracy on its own would be misleading.

## Models tried

23 settings across the three model types, all scored on the validation set:

- Logistic regression: C = 0.01, 0.1, 1, 10, 100
- Decision tree: max_depth = 2, 3, 4, 5, 8, no limit
- Neural network: hidden layers (5), (10), (20), (10, 10) x alpha 0.0001, 0.01, 1.0

C and alpha go up in steps of x10 because their effect is multiplicative;
depth and hidden size go from small (underfitting) to large (overfitting).
Best of each type: logistic regression C=10 (F1 0.939), neural network (20,)
alpha=1.0 (F1 0.939), decision tree max_depth=4 (F1 0.886).

## Results

Logistic regression (C=10) and the neural network tie on validation F1, so
the simpler, easier to explain logistic regression was chosen. It was
retrained on train + validation and tested once on the 92 test blocks:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.924 | 0.909 | 0.882 | 0.896 |

30 of 34 failures caught, 3 false alarms out of 58 safe blocks. Permutation
importance shows the inspection season matters far more than anything else:
3% of winter blocks failed against 86% of summer blocks.

## How to run

Python 3.9 or newer, from the project root:

```
pip install -r requirements.txt
python main.py
```

`python main.py` runs every step in order, or name the steps to run,
e.g. `python main.py models evaluate`. Charts go to `outputs/figures/` and
tables to `outputs/tables/`.

## Tests

```
python -m pytest
```
