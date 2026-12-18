"""Experiment 2, step 2 of 2 (CPU): feature tables -> statistical tables.

Reads the tables written by ``analysis.exp2.features`` and writes the numbers that the results of
Experiment 2 report. Intervals are 95% percentile-bootstrap intervals over targets (thesis Sec.
"Statistical conventions"), given where the thesis gives one: a finding gets an interval, a description
(a count, a median that only enters a gap) does not, and a comparison gets the interval of the comparison
itself (misc/analysis_decisions.md, T24).

  keeps_by_depth.csv     the mean fractions kept, R^2_phi and R^2_{phi phi'}, at each depth
  counts.csv             the counts quoted in the text, the chance level r/N and the smallest R^2 of a miss
  miss_groups.csv        the valid misses by the share of the traces on which target and output disagree
                         (under 0.1%, 0.1-1%, 1-10%, 10% or more) and over all: their number and mean R^2
  miss_outputs.csv       the shares of the valid misses whose output is a formula of the training data, is
                         its target's nearest training formula, or lies closer to its target than every
                         training formula
  invalid_rates.csv      the targets by their squared distance to the trivial formulae after
                         reconstruction (under 1e-3, 1e-3 to 1e-2, 1e-2 to 1e-1, 1e-1 or more): the
                         targets, the invalid outputs and the invalid rate
  invalid_distances.csv  the median squared distance to the trivial formulae before and after
                         reconstruction, over all targets and over the targets of the invalid outputs; the
                         gap (all over invalid) before and after, and the factor by which reconstruction
                         widened it; over all targets and at each depth. And the trend across depth: the
                         all-target median at the shallowest depth over that at the deepest.
  regression_*.csv       the readings, the form search, the separation counts and the shares held at the
                         ceiling (see analysis.exp2.regression)
  checks.csv, manifest.json

The squared distance of a target to the trivial formulae is ||f(phi)||^2 = Var(phi) before reconstruction
and R^2_phi Var(phi) after it (the trivial formulae have the zero feature vector).

Intervals: one index matrix per slice, shared by every metric of the slice. A depth's resamples are drawn
within that depth; an overall resample is the union of the depth resamples with the same index. A value
that exists only on a subset of the targets (the misses, a group, the invalid outputs) is re-formed in
every resample. A statistic that cannot be evaluated in more than 2.5% of the resamples (a subset empty
too often, as for the two invalid outputs at depth 2) gets no interval. The regression uses the overall
resamples.

Usage (from the repository root, as a module)::

    python -m analysis.exp2.run_exp2 \
        --features-dir <artifacts>/analysis/exp2/features \
        --output-dir <artifacts>/analysis/exp2 --workers 16
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.exp2.run_exp2 ...")

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common.bootstrap import (ALPHA, DEFAULT_B, DEFAULT_SEED, depth_slices, percentile_ci,
                                       replicate, slice_estimate)
from analysis.exp2 import regression

MISS_EDGES = (0.001, 0.01, 0.1)                     # share of the traces on which target and output disagree
MISS_GROUPS = ("under_0.1pct", "0.1_to_1pct", "1_to_10pct", "10pct_or_more")
DISTANCE_EDGES = (1e-3, 1e-2, 1e-1)                 # squared distance to the trivial formulae, after reconstruction
DISTANCE_RANGES = ("under_1e-3", "1e-3_to_1e-2", "1e-2_to_1e-1", "1e-1_or_more")
OUTPUT_KINDS = ("output_in_training", "output_is_nearest", "output_closer_than_training")
MEDIANS = ("median_all_before", "median_invalid_before", "median_all_after", "median_invalid_after")
COMPARISONS = ("gap_before", "gap_after", "factor")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--features-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--bootstrap-samples", type=int, default=DEFAULT_B)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=1, help="Processes for the bootstrap of non-mean statistics.")
    p.add_argument("--allow-check-failures", action="store_true")
    return p.parse_args()


def estimate_rows(values: dict[str, np.ndarray], positions: np.ndarray, idx: np.ndarray,
                  label: dict, **kwargs) -> list[dict]:
    """Estimate + 95% interval of every metric on one slice: its mean, or another statistic."""
    return [{**label, "metric": metric, **slice_estimate(v, positions, idx, **kwargs)}
            for metric, v in values.items()]


def only(values: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """The same values, NaN outside the mask."""
    return {k: np.where(mask, np.asarray(v, dtype=np.float64), np.nan) for k, v in values.items()}


def distance_statistics(before: np.ndarray, after: np.ndarray, invalid: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The four medians, the two gaps and the factor on the targets ``rows``, in the order MEDIANS + COMPARISONS."""
    inv = invalid[rows]
    b, a = before[rows], after[rows]
    if not inv.any():                                                  # no invalid outputs: only the all-target medians
        return np.array([np.median(b), np.nan, np.median(a), np.nan] + [np.nan] * len(COMPARISONS))
    m = np.array([np.median(b), np.median(b[inv]), np.median(a), np.median(a[inv])])
    gap_before, gap_after = m[0] / m[1], m[2] / m[3]
    return np.concatenate([m, [gap_before, gap_after, gap_after / gap_before]])


def with_interval(point: np.ndarray, reps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Percentile interval per column, NaN where more than ALPHA/2 of the resamples could not be evaluated."""
    lo, hi = percentile_ci(reps)
    failed = np.isnan(reps).sum(axis=0)
    undefined = failed > ALPHA / 2 * reps.shape[0]
    return np.where(undefined, np.nan, lo), np.where(undefined, np.nan, hi), failed


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fdir = args.features_dir
    fman = json.loads((fdir / "manifest.json").read_text())
    r, N = int(fman["r"]), int(fman["N"])
    t = pd.read_csv(fdir / "targets.csv")
    misses = pd.read_csv(fdir / "misses.csv")
    checks: list[dict] = []

    def check(name: str, value, ok: bool) -> None:
        checks.append({"check": name, "value": value, "ok": bool(ok)})

    depth = t["depth"].to_numpy()
    sl = depth_slices(depth, b=args.bootstrap_samples, seed=args.seed)
    depths = [d for d in sl if d != "all"]

    # ------------- the premise of the depth reading: what is kept --------- #
    keep_vals = {"R2_phi": t["R2_phi"], "nearest_R2": t["nearest_R2"]}
    pd.DataFrame([row for d in depths for row in estimate_rows(keep_vals, *sl[d], {"target_depth": d})]
                 ).to_csv(out / "keeps_by_depth.csv", index=False)

    # ------------------------------ misses --------------------------------- #
    # one row per target, aligned with t; a recovered or invalid target has NaN in every column
    mi = misses.set_index("formula_id").reindex(t["formula_id"]).reset_index()
    is_miss = mi["R2"].notna().to_numpy()
    check("misses_matched_to_targets", int(is_miss.sum()), int(is_miss.sum()) == len(misses))
    share = mi["share"].to_numpy(np.float64)
    miss_group = np.where(is_miss, np.digitize(np.nan_to_num(share), MISS_EDGES), -1)
    check("every_miss_in_a_group", int((miss_group[is_miss] >= 0).sum()), bool((miss_group[is_miss] >= 0).all()))
    rows = []
    for group, mask in [("all", is_miss)] + [(g, miss_group == j) for j, g in enumerate(MISS_GROUPS)]:
        rows += estimate_rows(only({"R2": mi["R2"]}, mask), *sl["all"], {"group": group})
    pd.DataFrame(rows).to_csv(out / "miss_groups.csv", index=False)
    # beside the misses: did the decoder fall back on formulae it was trained on?
    kinds = only({k: mi[k] for k in OUTPUT_KINDS}, is_miss)
    pd.DataFrame(estimate_rows(kinds, *sl["all"], {"group": "all"})).to_csv(out / "miss_outputs.csv", index=False)

    # -------------------------- invalid outputs ---------------------------- #
    invalid = (t["invalid"] == 1).to_numpy()
    before = t["var"].to_numpy(np.float64)                             # ||f(phi)||^2
    after = (t["R2_phi"] * t["var"]).to_numpy(np.float64)              # R^2_phi ||f(phi)||^2
    distance_range = np.digitize(after, DISTANCE_EDGES)
    rows = []
    for j, name in enumerate(DISTANCE_RANGES):
        in_range = distance_range == j
        rows += [{**row, "invalid_outputs": int(invalid[in_range].sum())}
                 for row in estimate_rows(only({"invalid_rate": invalid}, in_range), *sl["all"], {"range": name})]
    pd.DataFrame(rows).to_csv(out / "invalid_rates.csv", index=False)

    rows = []
    for key in ("all", *depths):
        pos, idx = sl[key]
        resamples = idx if key == "all" else pos[idx]                  # global target indices
        point = distance_statistics(before, after, invalid, pos)
        reps = replicate(lambda rr: distance_statistics(before, after, invalid, rr), resamples, workers=args.workers)
        lo, hi, failed = with_interval(point, reps)
        for k, measure in enumerate(MEDIANS + COMPARISONS):
            has_ci = measure in COMPARISONS                            # the medians only enter the gaps (T24)
            rows.append({"slice": str(key), "measure": measure, "estimate": point[k],
                         "ci_lo": lo[k] if has_ci else np.nan, "ci_hi": hi[k] if has_ci else np.nan,
                         "failed_resamples": int(failed[k]) if has_ci else 0,
                         "n_targets": len(pos), "n_invalid": int(invalid[pos].sum())})
    lo_d, hi_d = depths[0], depths[-1]

    def trend(rr: np.ndarray) -> np.ndarray:
        """The all-target median at the shallowest depth over that at the deepest, before and after."""
        d = depth[rr]
        return np.array([np.median(x[rr][d == lo_d]) / np.median(x[rr][d == hi_d]) for x in (before, after)])

    point = trend(np.arange(len(t)))
    lo, hi, failed = with_interval(point, replicate(trend, sl["all"][1], workers=args.workers))
    rows += [{"slice": f"{lo_d}_over_{hi_d}", "measure": f"trend_{x}", "estimate": point[k], "ci_lo": lo[k],
              "ci_hi": hi[k], "failed_resamples": int(failed[k]),
              "n_targets": int(np.isin(depth, (lo_d, hi_d)).sum()), "n_invalid": np.nan}
             for k, x in enumerate(("before", "after"))]
    pd.DataFrame(rows).to_csv(out / "invalid_distances.csv", index=False)

    # ------------------------- counts and the floor ------------------------ #
    counts = {"targets": len(t), "recovered": int(t["recovered"].sum()), "invalid": int(invalid.sum()),
              "misses": len(misses), **{f"misses_{k}": int(misses[k].sum()) for k in OUTPUT_KINDS},
              "chance_level": r / N, "smallest_miss_R2": float(misses["R2"].min())}
    pd.DataFrame([counts]).to_csv(out / "counts.csv", index=False)
    check("outcomes_add_up", counts["recovered"] + counts["invalid"] + counts["misses"],
          counts["recovered"] + counts["invalid"] + counts["misses"] == counts["targets"])

    # ----------------------------- regression ------------------------------ #
    res = regression.run(t, sl["all"][1], workers=args.workers)
    for name, frame in res.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(out / f"regression_{name}.csv", index=False)
    flagged = int(res["separation"]["flagged_resamples"].sum())
    check("regression_flagged_resamples_info_only", flagged, True)

    # --------------------------- checks, manifest -------------------------- #
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(out / "checks.csv", index=False)
    failed = checks_df.loc[~checks_df["ok"], "check"].tolist()
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "features_dir": str(fdir), "features_manifest": fman,
        "regression_forms": res["forms"],
        "bootstrap": {"samples": args.bootstrap_samples, "seed": args.seed,
                      "by_depth": "resampled within the depth; seed + 100 * target_depth",
                      "overall": "depth-stratified: resample i is the union of the depth resamples i",
                      "subsets": "re-formed in every resample (misses, groups, ranges, invalid outputs)",
                      "regression": "the overall resamples; both models refitted in every resample, with "
                                    "every target's quantities and the transforms held fixed",
                      "interval": "percentile 2.5/97.5; none where more than 2.5% of the resamples "
                                  "cannot evaluate the statistic"},
        "check_failures": failed,
        "thesis_objects": {
            "The valid misses, fig:exp2_miss_terms": {
                "points and running mean": "features/misses.csv (share, R2)",
                "numbers and caption": "miss_groups.csv (n_effective, estimate, interval)"},
            "The valid misses, what the outputs are (text)": {
                "file": "miss_outputs.csv (output_in_training, output_closer_than_training)",
                "counts": "counts.csv (misses_output_*)"},
            "The chance level and the smallest retention (text)": "counts.csv (chance_level, smallest_miss_R2)",
            "The invalid outputs, fig:exp2_invalid_terms (a)": {
                "points": "features/targets.csv (var, R2_phi * var, invalid)",
                "ranges": "invalid_rates.csv"},
            "The invalid outputs, fig:exp2_invalid_terms (b) and text": {
                "file": "invalid_distances.csv",
                "drawn": "the medians (no intervals); the gaps and factors above each stack",
                "caption": "the intervals of the gaps and factors at 'all' and the deepest three depths",
                "text": "the trend across depth (slice '<lo>_over_<hi>'), with its intervals inline"},
            "The premise of the fall with depth, fig:exp2_kept_by_depth": "keeps_by_depth.csv",
            "The regressions, fig:exp2_regressions (a)": {
                "observed": "analysis/exp1/by_depth.csv (greedy, semantic_equivalent_rate)",
                "drawn": "regression_readings.csv (model depth, predicted_recovery)",
                "text": "regression_readings.csv (model depth, gap and observed_minus_predicted_gap)"},
            "The regressions, fig:exp2_regressions (b)": {
                "drawn": "regression_readings.csv (model fractions, predicted_recovery)",
                "text": "regression_readings.csv (step of r2_phi, rise of r2_pair) and regression_forms"},
            "The nearest training formula among the misses (regression results, text)":
                "miss_outputs.csv (output_is_nearest), counts.csv (misses_output_is_nearest)",
            "Appendix": ["regression_spec_search.csv", "regression_separation.csv"],
            "Discussion only": "regression_ceiling.csv (share of targets held at their ceiling per curve point)",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[exp2] wrote tables to {out}  (failed checks: {failed or 'none'})", flush=True)
    if failed and not args.allow_check_failures:
        raise SystemExit(f"{len(failed)} failed checks (see checks.csv): {failed}")


if __name__ == "__main__":
    main()
