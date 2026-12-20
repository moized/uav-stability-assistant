"""Bootstrap helpers shared by the evaluations (decision 27).

Records that come from the same geometry share one drawing (only the parts placement differs), so their errors are
not independent. With `groups` (the geometry id of each record), whole geometries are resampled: a cluster
bootstrap. Without `groups`, records are resampled one by one, as before.
"""
from __future__ import annotations

import numpy as np


def geometry_of(record_id: str) -> str:
    """Geometry id from a record id such as 'g00002_l0'."""
    return record_id.rsplit("_l", 1)[0]


def _members(groups: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, cuts)


def resample_indices(n_items: int, rng: np.random.Generator, n: int, groups: np.ndarray | None = None) -> list:
    """n bootstrap index sets over n_items records; whole groups are drawn when `groups` is given."""
    if groups is None:
        return list(rng.integers(0, n_items, (n, n_items)))
    members = _members(groups)
    draws = rng.integers(0, len(members), (n, len(members)))
    return [np.concatenate([members[j] for j in d]) for d in draws]


def boot_ci_median(v: np.ndarray, rng: np.random.Generator, n: int = 2000, groups: np.ndarray | None = None) -> list:
    """95 % bootstrap interval of the median of v (record or cluster bootstrap). boot_ci gives the mean's."""
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    if groups is None:
        s = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    else:
        members = _members(groups)
        s = np.array([np.median(np.concatenate([v[members[k]] for k in rng.integers(0, len(members), len(members))]))
                      for _ in range(n)])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def boot_ci(v: np.ndarray, rng: np.random.Generator, n: int = 2000, groups: np.ndarray | None = None) -> list:
    """95 % bootstrap interval of the mean of v (record or cluster bootstrap)."""
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    if groups is None:
        s = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    else:
        members = _members(groups)
        sums = np.array([v[m].sum() for m in members])
        counts = np.array([len(m) for m in members], dtype=float)
        draws = rng.integers(0, len(members), (n, len(members)))
        s = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
