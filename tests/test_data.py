import pandas as pd

from churn.config import RAW_FEATURES, TARGET
from churn.data import clean, split_features_target, train_val_test_split


def test_clean_has_no_missing_values(clean_df):
    assert clean_df[RAW_FEATURES + [TARGET]].isna().sum().sum() == 0


def test_total_charges_is_numeric_and_zero_for_new_customers(clean_df):
    assert pd.api.types.is_float_dtype(clean_df["TotalCharges"])
    new = clean_df[clean_df["tenure"] == 0]
    assert len(new) == 11
    assert (new["TotalCharges"] == 0).all()


def test_target_is_binary(clean_df):
    assert set(clean_df[TARGET].unique()) == {0, 1}


def test_senior_citizen_is_text(clean_df):
    assert set(clean_df["SeniorCitizen"].unique()) == {"Yes", "No"}


def test_duplicate_customer_ids_are_dropped(clean_df):
    raw = clean_df.head(3).copy()
    raw["customerID"] = ["A", "A", "B"]
    raw["SeniorCitizen"] = 0
    raw[TARGET] = "No"
    raw["TotalCharges"] = raw["TotalCharges"].astype(str)
    assert len(clean(raw)) == 2


def test_split_sizes_and_stratification(clean_df):
    X, y = split_features_target(clean_df)
    X_tr, X_va, X_te, y_tr, y_va, y_te = train_val_test_split(X, y)
    assert len(X_tr) + len(X_va) + len(X_te) == len(X)
    assert abs(len(X_te) / len(X) - 0.15) < 0.01
    assert abs(len(X_va) / len(X) - 0.15) < 0.01
    # churn rate is (almost) identical in every split
    for part in (y_tr, y_va, y_te):
        assert abs(part.mean() - y.mean()) < 0.01
    # no customer appears in two splits
    assert not set(X_tr.index) & set(X_te.index)
    assert not set(X_va.index) & set(X_te.index)
