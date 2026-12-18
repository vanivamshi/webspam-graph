"""Folds and out-of-fold computation for label-seeded features.

Features that use known labels (anti-TrustRank seeds, "shares a cluster with a known-bad
domain") must not see a row's own label. Train rows get values computed from seeds in the
other folds; test rows get values computed from all train seeds; test labels are never seeds.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .config import SEED


def assign_folds(labels: pd.DataFrame, k: int = 5, seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=labels.index)
    for y in (0, 1):
        idx = labels.index[(labels["split"] == "train") & (labels["label"] == y)].to_numpy().copy()
        rng.shuffle(idx)
        fold.loc[idx] = np.arange(len(idx)) % k
    return fold


SeedFn = Callable[[np.ndarray, np.ndarray], pd.DataFrame]


def out_of_fold(labels: pd.DataFrame, folds: pd.Series, fn: SeedFn) -> pd.DataFrame:
    """fn(bad_seed_mask, good_seed_mask) -> features for every row (same index as labels)."""
    is_train = (labels["split"] == "train").to_numpy()
    y = labels["label"].to_numpy()
    f = folds.to_numpy()
    parts = []
    for k in sorted(set(f[is_train])):
        seed = is_train & (f != k)
        res = fn(seed & (y == 1), seed & (y == 0))
        parts.append(res.loc[is_train & (f == k)])
    res = fn(is_train & (y == 1), is_train & (y == 0))
    parts.append(res.loc[~is_train])
    return pd.concat(parts).loc[labels.index]
