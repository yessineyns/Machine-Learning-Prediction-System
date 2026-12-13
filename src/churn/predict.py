"""Load the saved model and make predictions for new customers.

The saved bundle contains the *fitted* pipeline (feature engineering,
scaler, encoder and model) plus the decision threshold chosen on the
validation set, so a prediction here goes through exactly the same steps
as the training data did.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn.config import CATEGORICAL_FEATURES, MODEL_PATH, RAW_FEATURES


def risk_level(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "high"
    if probability >= threshold / 2:
        return "medium"
    return "low"


def describe_feature(name: str, scaled_value: float) -> str:
    """Human-readable reason, e.g. "Contract: Month-to-month" or "tenure is low".

    Numeric features are standardised, so a negative value means below the
    training average and a positive value means above it.
    """
    for cat in CATEGORICAL_FEATURES:
        if name.startswith(cat + "_"):
            return f"{cat}: {name[len(cat) + 1:]}"
    return f"{name} is {'low' if scaled_value < 0 else 'high'}"


class ChurnPredictor:
    def __init__(self, model_path: str | Path = MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {self.model_path}. Run `python -m churn.train` first."
            )
        bundle = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.threshold: float = bundle["threshold"]
        self.model_name: str = bundle["model_name"]
        self.model_label: str = bundle["model_label"]
        self.feature_options: dict = bundle["feature_options"]
        self.trained_at: str = bundle["trained_at"]

    def predict(self, customers: list[dict]) -> list[dict]:
        X = pd.DataFrame(customers)[RAW_FEATURES]
        probabilities = self.pipeline.predict_proba(X)[:, 1]
        factors = self._top_factors(X)
        return [
            {
                "churn_probability": round(float(p), 4),
                "will_churn": bool(p >= self.threshold),
                "risk_level": risk_level(float(p), self.threshold),
                "threshold": round(self.threshold, 4),
                "top_factors": factors[i],
            }
            for i, p in enumerate(probabilities)
        ]

    def predict_one(self, customer: dict) -> dict:
        return self.predict([customer])[0]

    def _top_factors(self, X: pd.DataFrame, n: int = 3) -> list[list[dict]]:
        """Explain a linear model's prediction.

        For logistic regression the log-odds of churn is a sum of
        coefficient x (transformed) feature value. Each term is that feature's
        contribution, so the largest positive terms are the main reasons the
        customer looks risky. For tree models this simple decomposition does
        not exist, so we return no factors.
        """
        model = self.pipeline.named_steps["model"]
        if not hasattr(model, "coef_"):
            return [[] for _ in range(len(X))]
        transformed = np.asarray(self.pipeline[:-1].transform(X))
        names = self.pipeline.named_steps["preprocess"].get_feature_names_out()
        contributions = transformed * model.coef_.ravel()
        result = []
        for row, values in zip(contributions, transformed):
            order = np.argsort(-row)[:n]
            result.append(
                [
                    {
                        "feature": str(names[j]),
                        "description": describe_feature(str(names[j]), float(values[j])),
                        "contribution": round(float(row[j]), 3),
                    }
                    for j in order
                    if row[j] > 0
                ]
            )
        return result
