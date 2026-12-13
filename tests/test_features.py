import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from churn.data import split_features_target, train_val_test_split
from churn.features import FeatureEngineer, build_pipeline, build_preprocessor


def test_feature_engineer_adds_columns(sample_customer):
    X = pd.DataFrame([sample_customer])
    out = FeatureEngineer().fit_transform(X)
    # StreamingTV and StreamingMovies are "Yes"
    assert out.loc[0, "num_addon_services"] == 2
    assert out.loc[0, "avg_monthly_spend"] == 95.0


def test_feature_engineer_handles_zero_tenure(sample_customer):
    X = pd.DataFrame([{**sample_customer, "tenure": 0, "TotalCharges": 0.0}])
    out = FeatureEngineer().fit_transform(X)
    assert out.loc[0, "avg_monthly_spend"] == sample_customer["MonthlyCharges"]


def test_preprocessor_output_is_numeric_and_finite(clean_df):
    X, _ = split_features_target(clean_df)
    Xt = build_preprocessor().fit_transform(FeatureEngineer().transform(X))
    assert Xt.shape[0] == len(X)
    assert np.isfinite(Xt).all()


def test_scaler_is_fitted_on_training_data_only(clean_df):
    X, y = split_features_target(clean_df)
    X_tr, X_va, _, y_tr, _, _ = train_val_test_split(X, y)
    pipe = build_pipeline(DummyClassifier()).fit(X_tr, y_tr)
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"]
    assert np.isclose(scaler.mean_[0], X_tr["tenure"].mean())


def test_unknown_category_does_not_crash(clean_df, sample_customer):
    X, y = split_features_target(clean_df)
    pipe = build_pipeline(DummyClassifier()).fit(X, y)
    weird = pd.DataFrame([{**sample_customer, "PaymentMethod": "Crypto"}])
    assert pipe.predict_proba(weird).shape == (1, 2)
