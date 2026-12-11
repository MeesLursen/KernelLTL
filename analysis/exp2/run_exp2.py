"""Experiment 2, step 2 of 2 (CPU): feature tables -> statistical tables.

Reads the tables written by ``analysis.exp2.features`` and emits tidy CSVs with point
estimates and 95% percentile-bootstrap intervals over targets (thesis Sec. "Statistical
conventions"). The design is recorded in misc/analysis_decisions.md, Secs. 7 and 8.

  What is kept
    keeps_by_depth.csv      R^2_phi and the retention of the difference from the nearest
                            training behaviour, each with its ceiling, overall and by depth
    counts.csv              counts quoted in the text
    relative_distance.csv   how far apart the pairs lie: target and nearest behaviours, and
                            target and wrong output (why the neighbours come from training)
  The misses
    miss_groups.csv         the three terms of eq. miss_terms (out_of_reach, further_loss, R2)
                            and what reached the decoder, over all misses, by the size of the
                            disagreement, and by depth
    miss_neighbours.csv     wrong outputs that are training behaviours, and their rank among
                            the target's neighbours
  The invalid outputs
    invalid_groups.csv      the same terms for the pair (target, nearer constant), by the share
                            of the traces on which the two differ, for the targets with an
                            invalid and with a valid output
    invalid_rates.csv       the invalid rate per group and depth, the share of each depth's
                            targets in each group, and each depth's invalid rate at equal
                            group sizes
    invalid_strings.csv     what the invalid outputs look like
  The regression
    regression_*.csv        the ladder (see analysis.exp2.regression)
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
from analysis.exp2.invalid_strings import DEEP, LONG, echoes

SMALL, LARGE = 0.01, 0.1
GROUPS = ("under_1pct", "1_to_10pct", "over_10pct")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--features-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--k", type=int, default=1, help="Neighbour count that is reported.")
    p.add_argument("--check-ks", default="5", help="Neighbour counts the regression is checked with.")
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
    K, check_ks = args.k, [int(k) for k in args.check_ks.split(",") if k.strip()]
    if missing := sorted({K, *check_ks} - set(fman["ks"])):
        raise SystemExit(f"the features hold neighbour counts {fman['ks']}, not {missing}")
    t = pd.read_csv(fdir / "targets.csv")
    misses = pd.read_csv(fdir / "misses.csv")
    neighbours = pd.read_csv(fdir / "neighbours.csv", usecols=["formula_id", "rank", "share", "relative_d2"])
    strings = pd.read_csv(fdir / "invalid_outputs.csv")
    checks: list[dict] = []

    def check(name: str, value, ok: bool) -> None:
        checks.append({"check": name, "value": value, "ok": bool(ok)})

    depth = t["depth"].to_numpy()
    sl = depth_slices(depth, b=args.bootstrap_samples, seed=args.seed)
    depths = [d for d in sl if d != "all"]
    slices = [(d, *sl[d]) for d in ("all", *depths)]
    everyone = np.ones(len(t), bool)

    # --------------------------- what is kept ------------------------------ #
    keep_vals = {
        "var": t["var"], "R2_phi": t["R2_phi"], "kappa_phi": t["kappa_phi"],
        "nearest_d2": t[f"mean_d2_k{K}"], "nearest_share": t[f"mean_share_k{K}"],
        "nearest_R2": t[f"pooled_R2_k{K}"], "nearest_kappa": t[f"pooled_kappa_k{K}"],
        "nearest_above_chance": t[f"frac_above_chance_k{K}"],
    }
    pd.DataFrame([row for d, pos, idx in slices for row in
                  estimate_rows(keep_vals, pos, idx, {"target_depth": d})]
                 ).to_csv(out / "keeps_by_depth.csv", index=False)

    pairs = [(f"target and its {'nearest behaviour' if k == 1 else f'{k} nearest behaviours'}",
              neighbours[neighbours["rank"] <= k]) for k in sorted({K, *check_ks})]
    pairs.append(("target and wrong output", misses))
    pd.DataFrame([{"pairs": label, "n_pairs": len(p), "quantity": q, "at": at, "value": float(p[q].quantile(at))}
                  for label, p in pairs for q in ("relative_d2", "share") for at in (0.25, 0.5, 0.75)]
                 ).to_csv(out / "relative_distance.csv", index=False)

    # ------------------------------ misses --------------------------------- #
    total = misses["out_of_reach"] + misses["further_loss"] + misses["R2"]
    err = float(np.max(np.abs(total - 1.0))) if len(misses) else 0.0
    check("miss_terms_sum_to_one_max_abs_error", err, err < 1e-12)
    slack_ok = bool(((misses["ceiling_slack"] >= -1e-12)
                     & (misses["ceiling_slack"] <= misses["share"] + 1e-12)).all())
    check("ceiling_slack_within_0_and_share", slack_ok, slack_ok)

    # one row per target, aligned with t; a recovered or invalid target has NaN in every column
    mi = misses.set_index("formula_id").reindex(t["formula_id"]).reset_index()
    is_miss = mi["R2"].notna().to_numpy()
    check("misses_matched_to_targets", int(is_miss.sum()), int(is_miss.sum()) == len(misses))
    means = only({
        "out_of_reach": mi["out_of_reach"], "further_loss": mi["further_loss"], "R2": mi["R2"],
        "ceiling_slack": mi["ceiling_slack"], "more_than_half_lost": mi["R2"] < 0.5,
        # ||d||^2 <= |D|/N, so this is more than the whole difference of any pair under 1%
        "reached_more_than_0.01": mi["kept"] > SMALL,
        "above_chance": mi["R2"] > mi["mean_leverage"],
        "scale_above_mean_eigenvalue": mi["scale"] > float(fman["eigenvalues_of_W"]["mean"]),
    }, is_miss)
    medians = {"median_reached": mi["kept"], "median_share": mi["share"], "median_scale": mi["scale"]}
    miss_group = group_of(mi["share"])
    sets = ([("all", "all", is_miss, *sl["all"])]
            + [("size", g, miss_group == j, *sl["all"]) for j, g in enumerate(GROUPS)]
            + [("depth", d, is_miss, *sl[d]) for d in depths])
    rows = []
    for by, group, mask, pos, idx in sets:
        label = {"by": by, "group": group}
        rows += estimate_rows(only(means, mask), pos, idx, label)
        rows += estimate_rows(only(medians, mask), pos, idx, label, statistic=np.nanmedian)
    pd.DataFrame(rows).to_csv(out / "miss_groups.csv", index=False)

    trained = (mi["output_in_training"] == 1).to_numpy()
    rank = mi["output_neighbour_rank"]
    rows = estimate_rows(only({"output_in_training": trained}, is_miss), *sl["all"], {})
    rows += estimate_rows(only({f"output_among_the_{k}_nearest_if_in_training": rank <= k
                                for k in sorted({K, *check_ks})}, trained), *sl["all"], {})
    pd.DataFrame(rows).to_csv(out / "miss_neighbours.csv", index=False)

    # -------------------------- invalid outputs ---------------------------- #
    invalid = (t["invalid"] == 1).to_numpy()
    check("invalid_outputs_matched_to_targets", len(strings),
          sorted(strings["formula_id"]) == t.loc[invalid, "formula_id"].tolist())
    group = group_of(t["minority_share"])                              # distance to the nearer constant
    terms = {"out_of_reach": 1.0 - t["kappa_phi"], "further_loss": t["kappa_phi"] - t["R2_phi"],
             "R2": t["R2_phi"]}
    rows = []
    for output, who in (("invalid", invalid), ("valid", ~invalid)):
        for g, mask in (("all", everyone), *((g, group == j) for j, g in enumerate(GROUPS))):
            label = {"output": output, "group": g}
            rows += estimate_rows(only(terms, who & mask), *sl["all"], label)
            rows += estimate_rows(only({"median_reached": t["kept_phi"]}, who & mask), *sl["all"], label,
                                  statistic=np.nanmedian)
    pd.DataFrame(rows).to_csv(out / "invalid_groups.csv", index=False)

    rows = []
    for d, pos, idx in slices:
        for j, g in (("all", "all"), *enumerate(GROUPS)):
            mask = everyone if j == "all" else group == j
            label = {"target_depth": d, "group": g}
            rows += estimate_rows(only({"invalid_rate": invalid}, mask), pos, idx, label)
            if j != "all":
                rows += estimate_rows({"share_of_targets": mask}, pos, idx, label)

    def equalised(rows: np.ndarray) -> np.ndarray:
        return equalised_rates(invalid.astype(float), group, depth, depths, rows)

    point = equalised(np.arange(len(t)))
    lo, hi = percentile_ci(replicate(equalised, sl["all"][1], workers=args.workers))
    rows += [{"target_depth": d, "group": "all", "metric": "invalid_rate_at_equal_group_sizes",
              "estimate": float(point[i]), "ci_lo": float(lo[i]), "ci_hi": float(hi[i]),
              "n_targets": len(t), "n_effective": int(np.sum(depth == d))} for i, d in enumerate(depths)]
    pd.DataFrame(rows).to_csv(out / "invalid_rates.csv", index=False)

    tok = t["output_tokens"].to_numpy()
    strings = strings.merge(t[["formula_id"]].assign(group=group), on="formula_id")
    rows = [{"group": "all", "statistic": k, "value": v} for k, v in {
        "invalid_outputs": len(strings), "median_tokens": float(strings["output_tokens"].median()),
        "min_tokens": int(strings["output_tokens"].min()),
        f"invalid_outputs_over_{LONG}_tokens": int(np.sum(invalid & (tok > LONG))),
        f"valid_outputs_over_{LONG}_tokens": int(np.sum(~invalid & (tok > LONG))),
        "median_tokens_of_valid_outputs": float(np.median(tok[~invalid])),
        f"share_of_training_strings_over_{LONG}_tokens":
            fman["training_strings"][f"share_over_{LONG}_tokens"],
        "median_binary_operators": float(strings["binary_operators"].median()),
        f"mean_share_of_propositions_nested_{DEEP}_deep":
            float(strings["share_of_propositions_nested_deep"].mean()),
        "one_unclosed_bracket": int(np.sum(strings["unclosed_brackets"] == 1))}.items()]
    for j, g in enumerate(GROUPS):
        sub = strings[strings["group"] == j]
        if len(sub) > 1:
            own, other = echoes(sub["target"], sub["output"])
            rows += [{"group": g, "statistic": "contains_a_piece_of_its_target", "value": float(own.mean())},
                     {"group": g, "statistic": "contains_a_piece_of_another_target", "value": float(other.mean())}]
    pd.DataFrame(rows).to_csv(out / "invalid_strings.csv", index=False)

    counts = {"targets": len(t), "recovered": int(t["recovered"].sum()), "invalid": int(invalid.sum()),
              "misses": len(misses), "targets_with_ceiling_below_1": int((t["kappa_phi"] < 1).sum()),
              "targets_with_even_division_ceiling_below_1": int((t["kappa_even_phi"] < 1).sum()),
              "misses_with_ceiling_below_1": int((misses["kappa_D"] < 1).sum()),
              "misses_with_even_division_ceiling_below_1": int((misses["kappa_even"] < 1).sum()),
              "neighbour_pool_behaviours": int(fman["neighbour_pool"]["behaviours"]), "r": r, "N": N}
    pd.DataFrame([counts]).to_csv(out / "counts.csv", index=False)

    # ----------------------------- regression ------------------------------ #
    res = regression.run(t, sl["all"][1], k=K, check_ks=check_ks, workers=args.workers)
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
        "k": K, "check_ks": check_ks, "regression_forms": res["forms"],
        "bootstrap": {"samples": args.bootstrap_samples, "seed": args.seed,
                      "by_depth": "resampled within the depth; seed + 100 * target_depth",
                      "overall": "depth-stratified: resample i is the union of the depth resamples i",
                      "subsets": "re-formed in every resample (misses, invalid outputs, size groups)",
                      "regression": "the overall resamples, with every target's quantities, the "
                                    "transforms and the decile edges held fixed",
                      "interval": "percentile 2.5/97.5"},
        "check_failures": failed,
        "thesis_objects": {
            "What is kept, fig:exp2_keeps_by_depth": ["keeps_by_depth.csv", "counts.csv"],
            "Neighbours": ["relative_distance.csv", "miss_neighbours.csv"],
            "The misses, fig:exp2_miss_terms": {"file": "miss_groups.csv", "filter": "by in ('all', 'size')",
                                                "terms": ["out_of_reach", "further_loss", "R2"]},
            "The invalid outputs, fig:exp2_invalid_terms": [
                {"file": "invalid_groups.csv", "filter": "output == 'invalid'"},
                {"file": "invalid_rates.csv", "filter": "target_depth == 'all' & metric == 'invalid_rate'"},
                {"file": "invalid_strings.csv"}],
            "The regression, fig:exp2_recovery_by_retention": {
                "file": "regression_readings.csv",
                "filter": "reading == 'curve' & quantity == 'r2_phi'"},
            "eq:diag_ladder, tab:diag_readings": [
                "regression_readings.csv", "regression_predictions.csv", "regression_coefficients.csv"],
            "Regression checks": [
                "regression_spec_search.csv", "regression_checks.csv", "regression_adequacy.csv",
                "regression_occupancy_summary.csv", "regression_occupancy_cells.csv",
                "regression_separation.csv", "regression_design_sparsity.csv"],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[exp2] wrote tables to {out}  (failed checks: {failed or 'none'})", flush=True)
    if failed and not args.allow_check_failures:
        raise SystemExit(f"{len(failed)} failed checks (see checks.csv): {failed}")


if __name__ == "__main__":
    main()
