"""Train, compare and select a churn model.

Run with:  python -m churn.train

Workflow (each dataset has exactly one job):
  training set   -> fit models; 5-fold cross-validation picks hyperparameters
  validation set -> compare the tuned models, pick the winner, pick a threshold
  test set       -> used ONCE at the end to report an honest final score
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from churn.config import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)
from churn.data import load_clean, split_features_target, train_val_test_split
from churn.evaluate import (
    compute_metrics,
    feature_importance,
    find_best_threshold,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
    plot_threshold_tradeoff,
)
from churn.features import build_pipeline
from churn.models import COMPLEXITY_ORDER, get_candidates

# If a simpler model is within this ROC-AUC of the best one, prefer it.
SELECTION_TOLERANCE = 0.01


def tune_model(name: str, spec: dict, X_train, y_train, cv_folds: int = 5) -> dict:
    """Grid-search one model with stratified k-fold cross-validation.

    Cross-validation splits the training set into k folds, trains on k-1 and
    scores on the remaining one, k times. Averaging the k scores is much more
    reliable than a single split, and the validation/test sets stay untouched.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        build_pipeline(spec["estimator"]),
        param_grid=spec["param_grid"],
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,  # refit the best settings on the whole training set
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    best = search.best_index_
    return {
        "name": name,
        "label": spec["label"],
        "pipeline": search.best_estimator_,
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "cv_roc_auc_mean": float(search.cv_results_["mean_test_score"][best]),
        "cv_roc_auc_std": float(search.cv_results_["std_test_score"][best]),
        "train_seconds": round(time.perf_counter() - start, 2),
    }


def select_model(results: list[dict]) -> dict:
    """Pick the simplest model whose validation ROC-AUC is near the best."""
    contenders = [r for r in results if r["name"] != "baseline"]
    best_auc = max(r["val_metrics"]["roc_auc"] for r in contenders)
    close = [r for r in contenders if best_auc - r["val_metrics"]["roc_auc"] <= SELECTION_TOLERANCE]
    return min(close, key=lambda r: COMPLEXITY_ORDER.index(r["name"]))


def feature_options(X: pd.DataFrame) -> dict:
    """Allowed values for each input, used by the API and the frontend form."""
    return {
        "categorical": {c: sorted(X[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
        "numeric": {
            c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
            for c in NUMERIC_FEATURES
        },
    }


def run_training(candidates: dict | None = None, save: bool = True, make_plots: bool = True) -> dict:
    df = load_clean()
    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)
    candidates = candidates or get_candidates()

    # 1) tune every candidate on the training set, 2) score it on validation
    results = []
    for name, spec in candidates.items():
        res = tune_model(name, spec, X_train, y_train)
        res["val_proba"] = res["pipeline"].predict_proba(X_val)[:, 1]
        res["val_metrics"] = compute_metrics(y_val, res["val_proba"], threshold=0.5)
        results.append(res)
        print(f"{res['label']:<32} CV AUC {res['cv_roc_auc_mean']:.3f} ± {res['cv_roc_auc_std']:.3f}"
              f" | val AUC {res['val_metrics']['roc_auc']:.3f} F1 {res['val_metrics']['f1']:.3f}"
              f" ({res['train_seconds']}s)")

    # 3) choose the model and its decision threshold using validation data only
    chosen = select_model(results)
    threshold = find_best_threshold(y_val, chosen["val_proba"])
    val_at_threshold = compute_metrics(y_val, chosen["val_proba"], threshold)

    # 4) the one and only look at the test set
    test_proba = chosen["pipeline"].predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold)
    test_metrics_default = compute_metrics(y_test, test_proba, 0.5)
    importance = feature_importance(chosen["pipeline"])

    print(f"\nSelected: {chosen['label']}  threshold={threshold:.3f}")
    print("Test:", {k: round(v, 3) for k, v in test_metrics.items() if isinstance(v, float)})

    comparison = [
        {
            "name": r["name"],
            "label": r["label"],
            "best_params": r["best_params"],
            "cv_roc_auc_mean": r["cv_roc_auc_mean"],
            "cv_roc_auc_std": r["cv_roc_auc_std"],
            "train_seconds": r["train_seconds"],
            **{k: v for k, v in r["val_metrics"].items()},
        }
        for r in results
    ]
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "churn_rate": {"train": float(y_train.mean()), "validation": float(y_val.mean()),
                       "test": float(y_test.mean())},
        "selection_rule": (f"Highest validation ROC-AUC; a simpler model is preferred when within "
                           f"{SELECTION_TOLERANCE} of the best."),
        "comparison": comparison,
        "selected_model": {
            "name": chosen["name"],
            "label": chosen["label"],
            "best_params": chosen["best_params"],
            "threshold": threshold,
            "validation_metrics": val_at_threshold,
        },
        "test_metrics": test_metrics,
        "test_metrics_threshold_0_5": test_metrics_default,
        "feature_importance": importance,
    }

    if make_plots:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plot_model_comparison(pd.DataFrame(comparison), FIGURES_DIR / "model_comparison.png")
        plot_roc_curves(y_val, {r["name"]: r["val_proba"] for r in results},
                        {r["name"]: r["label"] for r in results}, FIGURES_DIR / "roc_curves.png")
        plot_threshold_tradeoff(y_val, chosen["val_proba"], threshold, FIGURES_DIR / "threshold_tradeoff.png")
        plot_confusion_matrix(test_metrics["confusion_matrix"],
                              f"{chosen['label']} on test set (t={threshold:.2f})",
                              FIGURES_DIR / "confusion_matrix_test.png")
        if importance:
            plot_feature_importance(importance, f"Top features: {chosen['label']}",
                                    FIGURES_DIR / "feature_importance.png")

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "pipeline": chosen["pipeline"],
            "threshold": threshold,
            "model_name": chosen["name"],
            "model_label": chosen["label"],
            "feature_options": feature_options(X_train),
            "trained_at": report["trained_at"],
            "sklearn_version": sklearn.__version__,
        }
        joblib.dump(bundle, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(report, indent=2, default=_json_default))
        print(f"Saved model to {MODEL_PATH} and metrics to {METRICS_PATH}")

    return report


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


if __name__ == "__main__":
    run_training()
