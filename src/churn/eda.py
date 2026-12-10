"""Exploratory data analysis: summary statistics and plots.

Run with:  python -m churn.eda

EDA is done on the *training split only*. If we looked at the test set to
decide which features matter, our final test score would be slightly
optimistic, because the test set would have influenced our choices.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no display needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from churn.config import CATEGORICAL_FEATURES, FIGURES_DIR, NUMERIC_FEATURES, ROOT_DIR, TARGET
from churn.data import load_clean, load_raw, split_features_target, train_val_test_split

sns.set_theme(style="whitegrid")
CHURN_PALETTE = {0: "#4C72B0", 1: "#DD8452"}


def data_quality_report(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    total_charges = pd.to_numeric(raw["TotalCharges"].astype(str).str.strip(), errors="coerce")
    return {
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "duplicate_customer_ids": int(raw["customerID"].duplicated().sum()),
        "identical_rows_ignoring_id": int(raw.drop(columns="customerID").duplicated().sum()),
        "blank_total_charges": int(total_charges.isna().sum()),
        "churn_rate": float(clean[TARGET].mean()),
    }


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.Series:
    return df.groupby(column, observed=True)[TARGET].mean().sort_values(ascending=False)


def _save(fig, name: str, out_dir: Path) -> Path:
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_target_distribution(df, out_dir):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Stayed (0)", "Churned (1)"], counts.values, color=[CHURN_PALETTE[0], CHURN_PALETTE[1]])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / counts.sum():.0%})", ha="center", va="bottom")
    ax.set_title("Class balance in the training set")
    ax.set_ylabel("Customers")
    return _save(fig, "eda_target_distribution.png", out_dir)


def plot_numeric_distributions(df, out_dir):
    fig, axes = plt.subplots(1, len(NUMERIC_FEATURES), figsize=(15, 4))
    for ax, col in zip(axes, NUMERIC_FEATURES):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, stat="density",
                     common_norm=False, palette=CHURN_PALETTE, ax=ax)
        ax.set_title(f"{col} by churn")
    return _save(fig, "eda_numeric_distributions.png", out_dir)


def plot_categorical_churn_rates(df, out_dir):
    cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner", "gender"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    overall = df[TARGET].mean()
    for ax, col in zip(axes.flat, cols):
        rates = churn_rate_by(df, col)
        sns.barplot(x=rates.values, y=rates.index.astype(str), ax=ax, color="#DD8452")
        ax.axvline(overall, color="black", linestyle="--", linewidth=1, label="overall rate")
        ax.set_xlim(0, 0.6)
        ax.set_title(f"Churn rate by {col}")
        ax.set_xlabel("Churn rate")
        ax.set_ylabel("")
    axes.flat[0].legend(loc="lower right")
    return _save(fig, "eda_categorical_churn_rates.png", out_dir)


def plot_correlations(df, out_dir):
    numeric = df[NUMERIC_FEATURES + [TARGET]]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation between numeric features and churn")
    return _save(fig, "eda_correlations.png", out_dir)


def plot_tenure_contract(df, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="Contract", y="tenure", hue=TARGET, palette=CHURN_PALETTE, ax=ax)
    ax.set_title("Tenure by contract type and churn")
    return _save(fig, "eda_tenure_contract.png", out_dir)


def run_eda(out_dir: Path = FIGURES_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    clean = load_clean()
    X, y = split_features_target(clean)
    X_train, _, _, y_train, _, _ = train_val_test_split(X, y)
    train = X_train.assign(**{TARGET: y_train})

    quality = data_quality_report(raw, clean)
    figures = [
        plot_target_distribution(train, out_dir),
        plot_numeric_distributions(train, out_dir),
        plot_categorical_churn_rates(train, out_dir),
        plot_correlations(train, out_dir),
        plot_tenure_contract(train, out_dir),
    ]

    lines = ["# EDA summary (training split)", "", "## Data quality", ""]
    lines += [f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in quality.items()]
    lines += ["", "## Numeric features: mean by churn", "",
              train.groupby(TARGET)[NUMERIC_FEATURES].mean().round(2).to_markdown(), ""]
    lines += ["## Churn rate by category (highest first)", ""]
    for col in CATEGORICAL_FEATURES:
        rates = churn_rate_by(train, col)
        lines.append(f"- **{col}**: " + ", ".join(f"{k} {v:.0%}" for k, v in rates.items()))
    (ROOT_DIR / "reports" / "eda_summary.md").write_text("\n".join(lines) + "\n")

    return {"quality": quality, "figures": [str(p) for p in figures]}


if __name__ == "__main__":
    result = run_eda()
    for k, v in result["quality"].items():
        print(f"{k}: {v}")
    print("Figures written to", FIGURES_DIR)
