import numpy as np
import pytest

from churn.evaluate import compute_metrics, find_best_threshold


def test_compute_metrics_perfect_predictions():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["accuracy"] == m["precision"] == m["recall"] == m["f1"] == m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_accuracy_is_misleading_on_imbalanced_data():
    # 3 of 4 customers stay; always predicting "stay" gives 75% accuracy but 0 recall
    m = compute_metrics([0, 0, 0, 1], [0.1, 0.1, 0.1, 0.1])
    assert m["accuracy"] == 0.75
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0


def test_threshold_changes_predictions():
    y, p = [0, 1, 1], [0.3, 0.4, 0.9]
    assert compute_metrics(y, p, 0.5)["recall"] == 0.5
    assert compute_metrics(y, p, 0.35)["recall"] == 1.0


def test_find_best_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7])
    t = find_best_threshold(y, p)
    assert 0.3 < t <= 0.6
    assert compute_metrics(y, p, t)["f1"] == pytest.approx(1.0)
