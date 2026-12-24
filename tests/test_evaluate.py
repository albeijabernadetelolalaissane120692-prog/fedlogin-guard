import numpy as np

from fedlogin.evaluate import (best_f1_threshold, full_report, metrics_at, recall_at_fpr,
                               threshold_for_fpr, threshold_for_recall)


def test_threshold_for_recall_meets_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(200), np.zeros(800)].astype(int)
    s = np.r_[rng.normal(1, 1, 200), rng.normal(-1, 1, 800)]
    for r in (0.9, 0.95, 0.99):
        thr = threshold_for_recall(s, y, r)
        assert metrics_at(s, y, thr)["recall"] >= r - 1e-12


def test_threshold_for_fpr_respects_budget_with_ties():
    y = np.r_[np.ones(50), np.zeros(1000)].astype(int)
    s = np.r_[np.linspace(0.5, 1, 50), np.round(np.linspace(0, 0.9, 1000), 1)]  # many ties
    for f in (0.001, 0.01, 0.05):
        thr = threshold_for_fpr(s, y, f)
        assert metrics_at(s, y, thr)["fpr"] <= f + 1e-12


def test_metrics_perfect_and_known():
    y = np.array([1, 1, 0, 0])
    m = metrics_at([0.9, 0.8, 0.2, 0.1], y, 0.5)
    assert m["f1"] == 1.0 and m["fpr"] == 0.0
    m = metrics_at([0.9, 0.2, 0.8, 0.1], y, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert recall_at_fpr([0.9, 0.8, 0.2, 0.1], y, 0.0) == 1.0


def test_report_uses_validation_threshold_not_test():
    rng = np.random.default_rng(1)
    yv = rng.integers(0, 2, 500); sv = yv + rng.normal(0, 0.6, 500)
    yt = rng.integers(0, 2, 500); st = yt + rng.normal(0, 0.6, 500)
    rep = full_report(sv, yv, st, yt)
    assert abs(rep["at_best_val_f1"]["threshold"] - best_f1_threshold(sv, yv)) < 1e-12
    assert set(rep["at_target_recall"]) == {"0.9", "0.95", "0.99"}
