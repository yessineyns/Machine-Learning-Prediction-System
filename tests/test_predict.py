import pytest

from churn.predict import ChurnPredictor, risk_level


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


def test_prediction_shape(predictor, sample_customer):
    out = predictor.predict_one(sample_customer)
    assert 0.0 <= out["churn_probability"] <= 1.0
    assert out["will_churn"] == (out["churn_probability"] >= out["threshold"])
    assert out["risk_level"] in {"low", "medium", "high"}


def test_risky_customer_scores_higher_than_loyal_one(predictor, sample_customer):
    loyal = {**sample_customer, "tenure": 70, "Contract": "Two year", "InternetService": "DSL",
             "TechSupport": "Yes", "OnlineSecurity": "Yes", "PaymentMethod": "Credit card (automatic)",
             "MonthlyCharges": 60.0, "TotalCharges": 4200.0}
    risky, safe = predictor.predict([sample_customer, loyal])
    assert risky["churn_probability"] > safe["churn_probability"]
    assert risky["will_churn"] and not safe["will_churn"]


def test_saved_pipeline_matches_training_transformations(predictor, clean_df):
    # Predicting through the saved bundle must give the same numbers as the pipeline itself.
    from churn.config import RAW_FEATURES
    rows = clean_df[RAW_FEATURES].head(5)
    expected = predictor.pipeline.predict_proba(rows)[:, 1].round(4)
    got = [r["churn_probability"] for r in predictor.predict(rows.to_dict("records"))]
    assert list(expected) == got


def test_top_factors_for_linear_model(predictor, sample_customer):
    factors = predictor.predict_one(sample_customer)["top_factors"]
    if predictor.model_name == "logistic_regression":
        assert 1 <= len(factors) <= 3
        assert all(f["contribution"] > 0 for f in factors)


def test_describe_feature():
    from churn.predict import describe_feature
    assert describe_feature("Contract_Month-to-month", 1.0) == "Contract: Month-to-month"
    assert describe_feature("tenure", -1.2) == "tenure is low"
    assert describe_feature("MonthlyCharges", 0.5) == "MonthlyCharges is high"


def test_risk_levels():
    assert risk_level(0.9, 0.5) == "high"
    assert risk_level(0.3, 0.5) == "medium"
    assert risk_level(0.1, 0.5) == "low"


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="churn.train"):
        ChurnPredictor(tmp_path / "nope.joblib")
