"""Metrics. Thresholds are ALWAYS chosen on validation scores and then applied to test."""
from __future__ import annotations

import math
import time

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def threshold_for_recall(scores, labels, target_recall: float) -> float:
    """Largest threshold with recall >= target on these (validation) scores."""
    s, y = _arr(scores), np.asarray(labels).astype(int)
    pos = np.sort(s[y == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("no positives")
    k = max(int(math.ceil(target_recall * len(pos))), 1)
    return float(pos[k - 1])


def threshold_for_fpr(scores, labels, target_fpr: float) -> float:
    """Smallest threshold such that at most floor(fpr*n_neg) negatives score >= threshold."""
    s, y = _arr(scores), np.asarray(labels).astype(int)
    neg = np.sort(s[y == 0])[::-1]
    if len(neg) == 0:
        raise ValueError("no negatives")
    allowed = int(math.floor(target_fpr * len(neg)))
    if allowed >= len(neg):
        return float("-inf")
    return float(np.nextafter(neg[allowed], np.inf))


def best_f1_threshold(scores, labels) -> float:
    p, r, thr = precision_recall_curve(np.asarray(labels).astype(int), _arr(scores))
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def metrics_at(scores, labels, thr: float) -> dict:
    s, y = _arr(scores), np.asarray(labels).astype(int)
    pred = s >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"threshold": float(thr), "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def rank_metrics(scores, labels) -> dict:
    y = np.asarray(labels).astype(int)
    if y.min() == y.max():
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {"roc_auc": float(roc_auc_score(y, _arr(scores))),
            "pr_auc": float(average_precision_score(y, _arr(scores)))}


def full_report(val_scores, val_labels, test_scores, test_labels,
                target_recalls=(0.90, 0.95, 0.99), target_fprs=(0.001, 0.01)) -> dict:
    """Validation picks every threshold; test only measures."""
    out = {"n_val": int(len(val_labels)), "n_test": int(len(test_labels)),
           "test_positive_rate": float(np.mean(np.asarray(test_labels))),
           **{f"test_{k}": v for k, v in rank_metrics(test_scores, test_labels).items()}}
    out["at_best_val_f1"] = metrics_at(test_scores, test_labels, best_f1_threshold(val_scores, val_labels))
    out["at_target_recall"] = {
        str(r): metrics_at(test_scores, test_labels, threshold_for_recall(val_scores, val_labels, r))
        for r in target_recalls}
    out["at_target_fpr"] = {
        str(f): metrics_at(test_scores, test_labels, threshold_for_fpr(val_scores, val_labels, f))
        for f in target_fprs}
    return out


def recall_at_fpr(scores, labels, fpr: float) -> float:
    return metrics_at(scores, labels, threshold_for_fpr(scores, labels, fpr))["recall"]


def measure_latency(fn, n_runs: int = 100, warmup: int = 5) -> dict:
    """Wall-clock ms of fn() (one URL+page through the full pipeline)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n_runs):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    a = np.asarray(times)
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "runs": n_runs}
