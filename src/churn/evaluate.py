"""Metrics, threshold selection and evaluation plots.

Why not just accuracy? About 74% of customers stay, so a model that always
answers "no churn" scores 74% accuracy while catching zero churners. We
therefore report:

* precision: of the customers we flag as churners, how many really churn?
  (low precision = wasted retention offers)
* recall: of the customers who really churn, how many did we catch?
  (low recall = lost customers we never contacted)
* F1: harmonic mean of precision and recall; high only if both are high.
* ROC-AUC: probability that a random churner gets a higher score than a
  random non-churner. It does not depend on the 0.5 threshold, so it is a
  good way to rank models.
* confusion matrix: the raw counts behind all of the above.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from churn.features import get_feature_names


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def find_best_threshold(y_true, y_proba) -> float:
    """Decision threshold that maximises F1 on the given (validation) data.

    A classifier outputs a probability; turning it into yes/no needs a cut-off.
    0.5 is only a convention. We pick the cut-off on the validation set, never
    the test set, otherwise the test score would be tuned to the test data.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision/recall have one more element than thresholds; drop the last.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def feature_importance(pipeline: Pipeline, top_n: int = 15) -> list[dict]:
    """Most influential features of a fitted pipeline.

    * Logistic regression: coefficient on the scaled feature. Positive means
      the feature pushes towards churn, negative towards staying.
    * Trees / forests: impurity-based importance (always >= 0, no direction).
    """
    model = pipeline.named_steps["model"]
    names = get_feature_names(pipeline)
    if hasattr(model, "coef_"):
        values = model.coef_.ravel()
        kind = "coefficient"
    elif hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        kind = "importance"
    else:
        return []
    order = np.argsort(-np.abs(values))[:top_n]
    return [{"feature": names[i], "value": float(values[i]), "kind": kind} for i in order]


# ----------------------------------------------------------------- plotting

def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_confusion_matrix(cm: dict, title: str, path: Path) -> Path:
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return _save(fig, path)


def plot_roc_curves(y_true, probas: dict[str, np.ndarray], labels: dict[str, str], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, label=f"{labels[name]} (AUC {roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves (validation set)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def plot_model_comparison(rows: pd.DataFrame, path: Path) -> Path:
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    long = rows.melt(id_vars="label", value_vars=metrics, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.barplot(data=long, x="metric", y="score", hue="label", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the validation set (threshold 0.5)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return _save(fig, path)


def plot_threshold_tradeoff(y_true, y_proba, chosen: float, path: Path) -> Path:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, p, label="precision")
    ax.plot(thresholds, r, label="recall")
    ax.plot(thresholds, f1, label="F1")
    ax.axvline(chosen, color="black", linestyle="--", label=f"chosen = {chosen:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_title("Precision / recall trade-off (validation set)")
    ax.legend()
    return _save(fig, path)


def plot_feature_importance(items: list[dict], title: str, path: Path) -> Path:
    df = pd.DataFrame(items).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#DD8452" if v > 0 else "#4C72B0" for v in df["value"]]
    ax.barh(df["feature"], df["value"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    return _save(fig, path)
