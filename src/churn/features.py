"""Feature engineering and preprocessing.

Everything here is wrapped in scikit-learn transformers so it can live inside
a single Pipeline together with the model. That gives us two guarantees:

1. No data leakage: when the pipeline is fitted, the scaler learns its mean
   and standard deviation from the training rows only. Validation/test rows
   are transformed with those already-learned values.
2. Training/serving consistency: we save the whole fitted pipeline, so the
   API applies exactly the same transformations to new customers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SERVICE_FEATURES

ENGINEERED_NUMERIC = ["num_addon_services", "avg_monthly_spend"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds hand-crafted features derived from the raw columns.

    * num_addon_services: how many of the 6 optional services the customer
      has. EDA showed customers without security/support churn far more, and
      a count summarises "how invested is this customer" in one number.
    * avg_monthly_spend: TotalCharges / tenure. Compared with MonthlyCharges
      it reveals customers whose bill recently went up.

    The transformer is stateless (it learns nothing in fit), so it cannot
    leak information between splits.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["num_addon_services"] = (X[SERVICE_FEATURES] == "Yes").sum(axis=1)
        tenure = X["tenure"].astype(float)
        X["avg_monthly_spend"] = np.where(
            tenure > 0, X["TotalCharges"] / tenure.where(tenure > 0, 1), X["MonthlyCharges"]
        )
        return X


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical ones.

    * StandardScaler puts numeric features on the same scale (mean 0, std 1).
      Logistic regression needs this so that a feature measured in dollars
      does not dominate one measured in months. Trees do not care, but it
      does them no harm.
    * OneHotEncoder turns each category into its own 0/1 column. We cannot
      just number categories 0, 1, 2 because that would invent an order
      ("Two year" > "One year" > "Month-to-month") the model would take
      literally. handle_unknown="ignore" means an unseen category at
      prediction time becomes all zeros instead of crashing the API.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES + ENGINEERED_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model) -> Pipeline:
    """Full pipeline: raw customer columns in, churn prediction out."""
    return Pipeline(
        steps=[
            ("features", FeatureEngineer()),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def get_feature_names(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())
