"""Loading, cleaning and splitting the Telco churn dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import (
    ID_COLUMN,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURES,
    TARGET,
)


def load_raw(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV exactly as downloaded."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw data.

    Cleaning decisions (see README for the reasoning):
    * TotalCharges is stored as text and is blank for 11 customers. All of
      them have tenure 0, i.e. they signed up but were never billed, so the
      correct value is 0 rather than a statistical guess like the mean.
    * Rows with a duplicated customerID would be the same customer twice, so
      they are dropped. Rows that merely look alike but have different IDs
      are different customers and are kept.
    * SeniorCitizen is encoded 0/1 while every other yes/no column uses
      text; we convert it to "Yes"/"No" so all categoricals are consistent.
    * The target Churn becomes an integer 1 (churned) / 0 (stayed).
    """
    df = df.copy()

    # Strip stray whitespace in text columns (" " is how blanks appear here).
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    no_bill_yet = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[no_bill_yet, "TotalCharges"] = 0.0

    df = df.drop_duplicates(subset=ID_COLUMN, keep="first")

    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

    if TARGET in df.columns:
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    # Anything still missing at this point is unexpected; drop it.
    df = df.dropna(subset=RAW_FEATURES).reset_index(drop=True)
    return df


def load_clean(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    return clean(load_raw(path))


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[RAW_FEATURES].copy(), df[TARGET].copy()


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
):
    """Stratified 70/15/15 split.

    Stratifying on y keeps the ~26% churn rate identical in every split, so
    the validation and test scores are measured on the same kind of data the
    model was trained on.
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
