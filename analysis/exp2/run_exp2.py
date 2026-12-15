"""Experiment 2, step 2 of 2 (CPU): feature tables -> statistical tables.

Reads the tables written by ``analysis.exp2.features`` and emits tidy CSVs with point
estimates and 95% percentile-bootstrap intervals over targets (thesis Sec. "Statistical
conventions"). The design is recorded in misc/analysis_decisions.md, Sec. 9 (and Secs. 7
and 8 where Sec. 9 does not replace them).

  keeps_by_depth.csv   R^2_phi and the retention of the difference from the nearest training
                       behaviour, over all targets and by depth
  counts.csv           counts quoted in the text, with the chance level r/N and the pairs at
                       or below it
  miss_groups.csv      the three terms of eq. miss_terms over all misses and by the size of the
                       disagreement, the share of misses that lost more than half, and the
                       median of what reached the decoder
  miss_outputs.csv     what the wrong outputs are: the shares of the misses whose output is a
                       behaviour of the training data, its target's nearest training behaviour,
                       or closer to its target than every training behaviour
  invalid_groups.csv   the same terms for the pair (target, nearer constant), by the share of
                       the traces on which the two differ, for the targets of the invalid and of
                       the valid outputs
  invalid_rates.csv    the invalid rate per group, and each depth's invalid rate at equal group
                       sizes
  regression_*.csv     the readings, the specification search, the separation counts and the
                       positivity counts (see analysis.exp2.regression)
  checks.csv, manifest.json

Groups. A pair is grouped by |D|/N: under 1%, 1% to 10%, and 10% or more. These are round
numbers chosen after seeing the data, a grouping and not thresholds.

Intervals: one index matrix per slice, shared by every metric of the slice. A depth's
resamples are drawn within that depth; an overall resample is the union of the depth
resamples with the same index. A value that exists only on a subset of the targets (the
misses, a group) is NaN elsewhere, so that every resample re-forms that subset. The
regression uses the overall resamples.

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

from analysis.common.bootstrap import (DEFAULT_B, DEFAULT_SEED, depth_slices, percentile_ci,
                                       replicate, slice_estimate)
from analysis.exp2 import regression

SMALL, LARGE = 0.01, 0.1
GROUPS = ("under_1pct", "1_to_10pct", "over_10pct")
OUTPUT_KINDS = ("output_in_training", "output_is_nearest", "output_closer_than_training")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--features-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--bootstrap-samples", type=int, default=DEFAULT_B)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=1, help="Processes for the regression bootstrap.")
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


def group_of(share: pd.Series) -> np.ndarray:
    """Index into GROUPS of a pair's disagreement share; -1 where there is no pair."""
    x = share.to_numpy(np.float64)
    return np.where(np.isnan(x), -1, np.digitize(x, (SMALL, LARGE)))


def equalised_rates(invalid: np.ndarray, group: np.ndarray, depth: np.ndarray, depths: list[int],
                    rows: np.ndarray) -> np.ndarray:
    """Each depth's invalid rate if its targets were spread over the groups like all targets are."""
    y, g, d = invalid[rows], group[rows], depth[rows]
    weight = np.array([np.mean(g == j) for j in range(len(GROUPS))])
    out = []
    for dd in depths:
        cells = [y[(d == dd) & (g == j)] for j in range(len(GROUPS))]
        out.append(sum(w * c.mean() for w, c in zip(weight, cells)) if all(c.size for c in cells) else np.nan)
    return np.array(out)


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
    slices = [(d, *sl[d]) for d in ("all", *depths)]

    # ------------- the premise of the depth reading: what is kept --------- #
    keep_vals = {"R2_phi": t["R2_phi"], "nearest_R2": t["nearest_R2"]}
    pd.DataFrame([row for d, pos, idx in slices for row in
                  estimate_rows(keep_vals, pos, idx, {"target_depth": d})]
                 ).to_csv(out / "keeps_by_depth.csv", index=False)

    # ------------------------------ misses --------------------------------- #
    # one row per target, aligned with t; a recovered or invalid target has NaN in every column
    mi = misses.set_index("formula_id").reindex(t["formula_id"]).reset_index()
    is_miss = mi["R2"].notna().to_numpy()
    check("misses_matched_to_targets", int(is_miss.sum()), int(is_miss.sum()) == len(misses))
    terms = {"out_of_reach": 1.0 - mi["kappa_D"], "further_loss": mi["kappa_D"] - mi["R2"], "R2": mi["R2"]}
    means = only({**terms, "more_than_half_lost": mi["R2"] < 0.5}, is_miss)
    miss_group = group_of(mi["share"])
    rows = []
    for by, group, mask in [("all", "all", is_miss)] + [("size", g, miss_group == j) for j, g in enumerate(GROUPS)]:
        label = {"by": by, "group": group}
        rows += estimate_rows(only(means, mask), *sl["all"], label)
        rows += estimate_rows(only({"median_reached": mi["kept"]}, mask), *sl["all"], label, statistic=np.nanmedian)
    pd.DataFrame(rows).to_csv(out / "miss_groups.csv", index=False)
    # beside the split: did the decoder fall back on behaviours it was trained on?
    kinds = only({k: mi[k] for k in OUTPUT_KINDS}, is_miss)
    pd.DataFrame(estimate_rows(kinds, *sl["all"], {"by": "all", "group": "all"})
                 ).to_csv(out / "miss_outputs.csv", index=False)

    # -------------------------- invalid outputs ---------------------------- #
    invalid = (t["invalid"] == 1).to_numpy()
    group = group_of(t["minority_share"])                              # distance to the nearer constant
    terms_phi = {"out_of_reach": 1.0 - t["kappa_phi"], "further_loss": t["kappa_phi"] - t["R2_phi"],
                 "R2": t["R2_phi"]}
    rows = [row for output, who in (("invalid", invalid), ("valid", ~invalid))
            for j, g in enumerate(GROUPS)
            for row in estimate_rows(only(terms_phi, who & (group == j)), *sl["all"], {"output": output, "group": g})]
    pd.DataFrame(rows).to_csv(out / "invalid_groups.csv", index=False)

    rows = [row for j, g in enumerate(GROUPS)
            for row in estimate_rows(only({"invalid_rate": invalid}, group == j), *sl["all"], {"group": g})]

    def equalised(resample: np.ndarray) -> np.ndarray:
        return equalised_rates(invalid.astype(float), group, depth, depths, resample)

    point = equalised(np.arange(len(t)))
    lo, hi = percentile_ci(replicate(equalised, sl["all"][1], workers=args.workers))
    rows += [{"target_depth": d, "group": "all", "metric": "invalid_rate_at_equal_group_sizes",
              "estimate": float(point[i]), "ci_lo": float(lo[i]), "ci_hi": float(hi[i]),
              "n_targets": len(t), "n_effective": int(np.sum(depth == d))} for i, d in enumerate(depths)]
    pd.DataFrame(rows).to_csv(out / "invalid_rates.csv", index=False)

    # ------------------------- counts and the floor ------------------------ #
    floor = r / N
    counts = {"targets": len(t), "recovered": int(t["recovered"].sum()), "invalid": int(invalid.sum()),
              "misses": len(misses), "neighbour_pool_behaviours": int(fman["neighbour_pool"]["behaviours"]),
              **{f"misses_{k}": int(misses[k].sum()) for k in OUTPUT_KINDS},
              "r": r, "N": N, "chance_level": floor,
              "misses_at_or_below_chance_level": int((misses["R2"] <= floor).sum()),
              "smallest_miss_R2": float(misses["R2"].min()),
              "targets_at_or_below_chance_level": int((t["R2_phi"] <= floor).sum()),
              "smallest_target_R2_phi": float(t["R2_phi"].min())}
    pd.DataFrame([counts]).to_csv(out / "counts.csv", index=False)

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
                      "subsets": "re-formed in every resample (misses, size groups, invalid and valid outputs)",
                      "regression": "the overall resamples, with every target's quantities, the "
                                    "transforms and the decile edges held fixed",
                      "interval": "percentile 2.5/97.5"},
        "check_failures": failed,
        "thesis_objects": {
            "The fall with depth, its premise, fig:exp2_depth_fall (a)": "keeps_by_depth.csv",
            "Counts and the chance level in the text": "counts.csv",
            "The misses, fig:exp2_miss_terms": {
                "file": "miss_groups.csv", "figure": ["out_of_reach", "further_loss", "R2"],
                "text": ["median_reached", "more_than_half_lost"]},
            "The misses, what the outputs are (text only)": {
                "file": "miss_outputs.csv", "counts": "counts.csv (misses_output_*)"},
            "The invalid outputs, fig:exp2_invalid_terms": {
                "bars": "invalid_groups.csv", "rates": "invalid_rates.csv (metric invalid_rate)",
                "text": "invalid_rates.csv (metric invalid_rate_at_equal_group_sizes)"},
            "The regression, fig:exp2_recovery_by_retention": {
                "file": "regression_readings.csv",
                "panels": ["reading curve, quantity r2_phi, models M3 and M4",
                           "reading curve, quantity r2_pair, model M4; caption: reading rise_p25_p75"],
                "text": "reading top_minus_ninth_tenth (M3, M4, M4_minus_M3)"},
            "The fall with depth, fig:exp2_depth_fall (b)": {
                "file": "regression_readings.csv",
                "figure": "reading depth_curve, models refit_depth, refit_closeness, refit_retention",
                "text": "reading depth_gap: refit_depth (the observed gap), closeness_step, "
                        "retention_step, refit_retention (what remains)"},
            "Positivity, design sentence and results clause": "regression_positivity.csv",
            "Appendix": ["regression_spec_search.csv", "regression_separation.csv"],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[exp2] wrote tables to {out}  (failed checks: {failed or 'none'})", flush=True)
    if failed and not args.allow_check_failures:
        raise SystemExit(f"{len(failed)} failed checks (see checks.csv): {failed}")


if __name__ == "__main__":
    main()
