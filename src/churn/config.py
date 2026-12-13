"""Central place for paths, column names and constants.

Keeping these in one module means the training code, the API and the tests
all agree on what the features are called.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "telco_churn.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
PREDICTIONS_DB_PATH = ROOT_DIR / "data" / "predictions.db"

RANDOM_STATE = 42
TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# "Add-on" services: Yes / No / "No internet service"
SERVICE_FEATURES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *SERVICE_FEATURES,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
