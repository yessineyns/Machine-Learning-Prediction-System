"""Candidate models and their hyperparameter grids.

Listed from simplest to most complex. If two models perform about the same,
we prefer the simpler one: it is easier to explain and less likely to overfit.

class_weight="balanced" tells each model that a churner is "worth" about
3x a non-churner during training (because churners are ~26% of the data).
Without it, models tend to under-predict the minority class.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from churn.config import RANDOM_STATE


def get_candidates() -> dict[str, dict]:
    """name -> {"estimator", "param_grid", "label"}.

    Grid keys are prefixed with "model__" because the estimator sits inside
    a Pipeline step called "model".
    """
    return {
        "baseline": {
            "label": "Baseline (always 'no churn')",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "param_grid": {},
        },
        "logistic_regression": {
            "label": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=2000, class_weight="balanced"),
            # alpha is the regularisation strength (it replaced C = 1/alpha in
            # scikit-learn 1.10). Larger alpha = smaller weights = simpler model.
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        },
        "decision_tree": {
            "label": "Decision Tree",
            "estimator": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            # Limiting depth / leaf size stops the tree from memorising the training set.
            "param_grid": {
                "model__max_depth": [3, 5, 7, 10],
                "model__min_samples_leaf": [1, 10, 30],
            },
        },
        "random_forest": {
            "label": "Random Forest",
            "estimator": RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            "param_grid": {
                "model__max_depth": [6, 10, None],
                "model__min_samples_leaf": [1, 5, 10],
            },
        },
    }


# Simplicity order used to break near-ties during model selection.
COMPLEXITY_ORDER = ["baseline", "logistic_regression", "decision_tree", "random_forest"]
