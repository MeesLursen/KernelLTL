"""Per-target values of Experiment 1.

Everything here is a pure function of the loaded records. The unit of analysis
is the target formula (thesis Sec. "Statistical conventions"): the five draws
of the sampling pass are reduced to one value per target before any averaging
or resampling. A value that exists only on a subset of the targets (the valid
misses, or the paired set of the shuffle comparison) is NaN elsewhere, so that
the NaN-aware mean of the bootstrap re-forms that subset in every resample.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def valid_miss_distance(df: pd.DataFrame) -> np.ndarray:
    """The semantic distance where the output is a valid miss, NaN elsewhere."""
    miss = ~df["is_invalid"] & ~df["is_semantic_equivalent"]
    return np.where(miss, df["semantic_distance"].astype(float), np.nan)


def per_target(
    greedy: pd.DataFrame,
    topk: pd.DataFrame,
    shuffle: pd.DataFrame,
    *,
    k_max: int,
) -> pd.DataFrame:
    """One row per target, indexed and sorted by formula_id.

    greedy pass     equiv, invalid, valid_miss_distance
    sampling pass   equivalent_draws (c in the pass@k estimator) and
                    pass_at_1 .. pass_at_{k_max}; with n = k_max draws,
                    pass_at_{k_max} is 1 exactly when a draw recovered the target
    paired          pass_at_k_minus_greedy = pass_at_k - equiv, whose mean is
                    pass@k minus the greedy equivalence rate
    shuffle pass    shuffle_equiv, shuffle_invalid
    paired set      the targets on which both the greedy and the shuffled pass
                    produced a valid miss: paired_greedy_distance,
                    paired_shuffle_distance, greedy_closer (strictly) and tie
    """
    g = greedy.set_index("formula_id").sort_index()
    s = shuffle.set_index("formula_id").sort_index()
    draws = topk.groupby("formula_id", sort=True)
    if not (g.index.equals(s.index) and g.index.equals(draws.size().index)):
        raise ValueError("the greedy, sampling and shuffled passes cover different formula_ids")
    # the per-depth slices of the sampling pass take the depth from the greedy records
    if (draws["target_depth"].first() != g["target_depth"]).any():
        raise ValueError("the greedy and sampling passes disagree on target depths")

    pt = pd.DataFrame({"target_depth": g["target_depth"]}, index=g.index)
    pt["equiv"] = g["is_semantic_equivalent"].astype(float)
    pt["invalid"] = g["is_invalid"].astype(float)
    pt["valid_miss_distance"] = valid_miss_distance(g)

    c = draws["is_semantic_equivalent"].sum()            # k_max draws each, checked on load
    pt["equivalent_draws"] = c
    for k in range(1, k_max + 1):
        by_count = np.array([pass_at_k(k_max, j, k) for j in range(k_max + 1)])
        pt[f"pass_at_{k}"] = by_count[c.to_numpy()]
        pt[f"pass_at_{k}_minus_greedy"] = pt[f"pass_at_{k}"] - pt["equiv"]

    pt["shuffle_equiv"] = s["is_semantic_equivalent"].astype(float)
    pt["shuffle_invalid"] = s["is_invalid"].astype(float)
    g_miss = pt["valid_miss_distance"].to_numpy()
    s_miss = valid_miss_distance(s)
    paired = ~np.isnan(g_miss) & ~np.isnan(s_miss)
    pt["paired_greedy_distance"] = np.where(paired, g_miss, np.nan)
    pt["paired_shuffle_distance"] = np.where(paired, s_miss, np.nan)
    pt["greedy_closer"] = np.where(paired, g_miss < s_miss, np.nan)
    pt["tie"] = np.where(paired, g_miss == s_miss, np.nan)
    return pt
