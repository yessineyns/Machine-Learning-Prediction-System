from churn.models import get_candidates
from churn.train import run_training, select_model


def test_select_model_prefers_simpler_when_close():
    results = [
        {"name": "baseline", "val_metrics": {"roc_auc": 0.5}},
        {"name": "logistic_regression", "val_metrics": {"roc_auc": 0.830}},
        {"name": "random_forest", "val_metrics": {"roc_auc": 0.835}},
    ]
    assert select_model(results)["name"] == "logistic_regression"


def test_select_model_picks_clearly_better_complex_model():
    results = [
        {"name": "logistic_regression", "val_metrics": {"roc_auc": 0.70}},
        {"name": "random_forest", "val_metrics": {"roc_auc": 0.85}},
    ]
    assert select_model(results)["name"] == "random_forest"


def test_training_beats_baseline():
    all_candidates = get_candidates()
    small = {k: all_candidates[k] for k in ("baseline", "logistic_regression")}
    report = run_training(candidates=small, save=False, make_plots=False)
    by_name = {r["name"]: r for r in report["comparison"]}
    assert by_name["logistic_regression"]["roc_auc"] > 0.80
    assert by_name["baseline"]["roc_auc"] == 0.5
    assert report["test_metrics"]["recall"] > 0.5
    assert 0 < report["selected_model"]["threshold"] < 1
