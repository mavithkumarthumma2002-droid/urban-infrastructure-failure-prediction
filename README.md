# Urban Infrastructure Failure Prediction

Machine Learning assignment, Autumn 2026.

Predicting whether a city block will have a localised infrastructure failure
(1) or not (0) from environmental, structural and operational measurements.
Three model types are compared: **logistic regression**, a **decision tree**
and a **neural network**. The final deliverable is a single A3 infographic poster.

The data is fictional (456 city blocks, `data/urbandata.csv`).

## Results

| | |
|---|---|
| Final model | Logistic regression (C = 10) |
| Validation F1 | 0.939 (tied with the neural network, the simpler model was chosen) |
| Test accuracy | 0.924 |
| Test F1 | 0.896 |
| Failures caught on test set | 30 of 34, with 3 false alarms out of 58 |

The strongest predictor by far is the inspection season: 3% of winter blocks
failed against 86% of summer blocks.

## Project structure

```
data/
  urbandata.csv          raw data
  processed/             cleaned data and the train / validation / test split
src/
  config.py              paths and settings
  data.py                loading, checks, summary, histograms
  cleaning.py            typos, impossible values, dropping inspector_id
  split.py               60/20/20 stratified split
  preprocessing.py       median fill, scaling, one-hot encoding (pipeline)
  baseline.py            dummy model and default logistic regression
  models.py              logistic regression, decision tree, neural network tuning
  evaluate.py            final model, test set results, permutation importance
  charts.py              charts redrawn at poster size
  poster_layout.py       python-pptx helpers for the poster
  poster.py              builds the A3 poster
outputs/
  figures/               all charts
  tables/                results tables and summaries
poster/                  poster.pptx and poster.pdf
tests/                   pytest tests
main.py                  runs the whole pipeline
```

## How to run

Python 3.9 or newer.

```
pip install -r requirements.txt
python main.py
```

`python main.py` runs every step in order. Single steps can be run by name,
e.g. `python main.py models evaluate`. The steps are: explore, clean, split,
baseline, models, evaluate, charts, poster.

The poster step exports the PDF through PowerPoint, so it needs Windows with
PowerPoint installed. Without it, `poster/poster.pptx` is still created and
can be saved as PDF by hand.

## Tests

```
python -m pytest
```

The tests cover data loading errors, each cleaning step, the split (sizes, no
overlap, stratification, no leakage from the imputer), the model grid and
tie-break rule, the test metrics, and the poster rules from the brief
(A3, one page, nothing under 12pt).

## Method

1. Explore the data and plot histograms to find errors.
2. Clean: fix `sumer`/`morni7ng`, set the two 91.16 `material_flexibility`
   values to missing, drop `inspector_id`.
3. Split 60/20/20 (train/validation/test), stratified on `failure`.
4. Inside a pipeline fitted on training data only: median fill, scaling,
   one-hot encoding of season and time window.
5. Compare 23 models on the validation set using F1 for the failure class
   (accuracy is misleading with 37% failures: a model that never predicts a
   failure already gets 64%).
6. Pick the best, retrain on train + validation, test once on the test set.
7. Permutation importance to see which variables matter.

## References

- Pedregosa, F. et al. (2011) Scikit-learn: machine learning in Python. *JMLR*, 12, 2825-2830.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009) *The Elements of Statistical Learning*. 2nd edn. Springer.
- Saito, T. and Rehmsmeier, M. (2015) The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.
- Domingos, P. (2012) A few useful things to know about machine learning. *Communications of the ACM*, 55(10), 78-87.
- Breiman, L. (2001) Random forests. *Machine Learning*, 45, 5-32.
- Hunter, J.D. (2007) Matplotlib: a 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90-95.
