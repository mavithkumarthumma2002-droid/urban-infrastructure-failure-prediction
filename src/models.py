"""Train the three model types with different hyperparameters.

Every candidate is fitted on the training set and scored on the validation
set. The metric is F1 for the failure class, because the dummy baseline
showed that accuracy is misleading with only 37% failures.

    python main.py models
"""
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE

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
