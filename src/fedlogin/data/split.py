"""Leakage-aware splits. Random row splits inflate phishing results, so we never use them."""
from __future__ import annotations

import numpy as np


def group_split(groups, fractions=(0.7, 0.15, 0.15), seed: int = 42):
    """Train/val/test indices where every group (e.g. registered domain) lands in one part."""
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    sizes = np.bincount(inverse, minlength=len(uniq))
    n = len(groups)
    cut_train, cut_val = fractions[0] * n, (fractions[0] + fractions[1]) * n
    part = np.empty(len(uniq), dtype=np.int8)
    running = 0
    for g in order:
        part[g] = 0 if running < cut_train else (1 if running < cut_val else 2)
        running += sizes[g]
    row_part = part[inverse]
    return tuple(np.flatnonzero(row_part == k) for k in range(3))


def time_split(timestamps, fractions=(0.7, 0.15, 0.15)):
    """Oldest rows train, newest rows test (tests drift, as in deployment)."""
    ts = np.asarray(timestamps)
    order = np.argsort(ts, kind="stable")
    n = len(order)
    a, b = int(fractions[0] * n), int((fractions[0] + fractions[1]) * n)
    return order[:a], order[a:b], order[b:]


def brand_split(brands, groups, heldout, fractions=(0.7, 0.15, 0.15), seed: int = 42):
    """Test = rows imitating held-out brands; train/val = grouped split of the rest.

    Measures generalisation to brands never seen in training.
    """
    brands = np.asarray(brands)
    held = np.isin(brands, list(heldout))
    if not held.any():
        raise ValueError(f"No rows match held-out brands {list(heldout)}")
    rest = np.flatnonzero(~held)
    f_train = fractions[0] / (fractions[0] + fractions[1])
    tr, va, _ = group_split(np.asarray(groups)[rest], (f_train, 1 - f_train, 0.0), seed)
    return rest[tr], rest[va], np.flatnonzero(held)


def assert_disjoint(*index_sets) -> None:
    seen: set[int] = set()
    for idx in index_sets:
        s = set(int(i) for i in idx)
        if seen & s:
            raise AssertionError("splits overlap")
        seen |= s
