"""Experiment 1 analysis driver: validation records -> tables of estimates.

Reads the per-output records of the greedy and sampling passes on the
validation set and of the greedy pass with shuffled embeddings, and writes the
quantities that the Experiment 1 results report, each with its 95% percentile-
bootstrap interval, as tidy CSVs. No plotting here (see ``analysis/plotting/``).

Outputs (under --output-dir):
    overall.csv      pass x metric over all targets
    by_depth.csv     pass x metric x target depth
    paired.csv       comparisons of two passes on the same targets: pass@k minus
                     the greedy equivalence rate, and the greedy and shuffled
                     valid misses on the targets where both passes produced one
    contingency.csv  the targets by greedy recovery x recovery by >= 1 draw
    checks.csv       consistency-check violation counts, including the
                     shuffle's construction (see ``shuffle_checks``)
    manifest.json    inputs, settings, thesis object -> (file, filter) map

Intervals (thesis Sec. "Statistical conventions"): one index matrix per slice,
shared by every metric of the slice. A depth's resamples are drawn within that
depth, seeded ``seed + 100 * depth``. An overall resample is the union of the
depth resamples with the same index, so it keeps each depth's number of
targets (depth-stratified).

Usage (from the repository root, as a module)::

    python -m analysis.exp1.run_exp1 \
        --run-dir <validation_root>/ce_base \
        --shuffle-dir <validation_root>/ce_base_ablation_shuffle \
        --dataset-dir <artifacts>/datasets/validation \
        --shuffle-dataset-dir <artifacts>/datasets/validation_ablation_shuffle \
        --output-dir <artifacts>/analysis/exp1
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.exp1.run_exp1 ...")

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.common.bootstrap import DEFAULT_B, DEFAULT_SEED, index_matrix, mean_ci
from analysis.common.load import check_alignment, load_greedy, load_topk, read_dataset_size
from analysis.exp1.metrics import per_target


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-dir", required=True, type=Path,
                   help="Validation run on the embeddings as built (per_sample/greedy.jsonl "
                        "and per_sample/topk_flat.jsonl).")
    p.add_argument("--shuffle-dir", required=True, type=Path,
                   help="Validation run on the shuffled embeddings (per_sample/greedy.jsonl).")
    p.add_argument("--dataset-dir", required=True, type=Path,
                   help="Validation dataset dir; metadata.json supplies the target count, "
                        "formulas.jsonl the formula_id alignment check.")
    p.add_argument("--shuffle-dataset-dir", required=True, type=Path,
                   help="Dataset the shuffled pass ran on; its embeddings.pt against the one "
                        "in --dataset-dir gives the permutation the shuffle applied.")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--top-k", type=int, default=5, help="Draws per target in the sampling pass.")
    p.add_argument("--bootstrap-samples", type=int, default=DEFAULT_B)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def slices(depth: np.ndarray, *, b: int, seed: int) -> dict:
    """(positions, index matrix) per slice: each depth, then ``"all"``.

    A depth's matrix indexes into the positions of that depth. The overall
    matrix maps every depth's matrix to global positions and joins them, so
    overall resample i is the union of the depth resamples i.
    """
    out: dict = {}
    for d in sorted(set(depth.tolist())):
        pos = np.flatnonzero(depth == d)
        out[d] = (pos, index_matrix(len(pos), b=b, seed=seed + 100 * d))
    out["all"] = (np.arange(len(depth)),
                  np.concatenate([pos[idx] for pos, idx in out.values()], axis=1))
    return out


def estimate_rows(
    pt: pd.DataFrame,
    specs: list[tuple[str, str, str]],
    positions: np.ndarray,
    idx: np.ndarray,
    *,
    depth: int | str,
    group: str = "pass",
) -> list[dict]:
    """Estimate + 95% interval of each (group value, metric, column) on one slice."""
    rows = []
    for name, metric, col in specs:
        est, lo, hi, n_eff = mean_ci(pt[col].to_numpy()[positions], idx)
        rows.append({group: name, "metric": metric, "target_depth": depth,
                     "estimate": est, "ci_lo": lo, "ci_hi": hi,
                     "n_targets": len(positions), "n_effective": n_eff})
    return rows


def shuffle_checks(
    greedy: pd.DataFrame,
    shuffle: pd.DataFrame,
    dataset_dir: Path,
    shuffle_dataset_dir: Path,
    *,
    name: str,
) -> list[dict]:
    """Violation counts for the shuffle's construction as the thesis states it.

    The permutation is read off the embeddings: shuffled row i is original row
    perm[i] (rows are formula_ids). Checked: the shuffled embeddings are a
    permutation of the originals; no target kept its own embedding; and the
    shuffled pass's output for target i is, token for token, the greedy output
    for target perm[i].
    """
    orig, shuf = (torch.load(d / "embeddings.pt", map_location="cpu").to(torch.float32).numpy()
                  for d in (dataset_dir, shuffle_dataset_dir))
    row_of = {row.tobytes(): j for j, row in enumerate(orig)}
    if len(row_of) != len(orig) or shuf.shape != orig.shape:
        raise ValueError(f"the embeddings in {dataset_dir} are not pairwise distinct or differ in shape "
                         f"from those in {shuffle_dataset_dir}: the permutation is not determined")
    perm = np.array([row_of.get(row.tobytes(), -1) for row in shuf])
    g_out = greedy.set_index("formula_id")["token_ids"]
    s_out = shuffle.set_index("formula_id")["token_ids"]
    counts = {
        "shuffled_embeddings_are_a_permutation": len(perm) - len(set(perm[perm >= 0].tolist())),
        "no_target_keeps_own_embedding": int(np.sum(perm == np.arange(len(perm)))),
        "outputs_equal_greedy_outputs_permuted": sum(j < 0 or s_out.at[i] != g_out.at[j]
                                                     for i, j in enumerate(perm.tolist())),
    }
    return [{"source": name, "check": c, "violations": int(v)} for c, v in counts.items()]


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    k = args.top_k
    expected_n = read_dataset_size(args.dataset_dir)

    # ---- load --------------------------------------------------------------- #
    greedy, checks_g = load_greedy(args.run_dir, expected_n=expected_n)
    topk, checks_t = load_topk(args.run_dir, expected_n=expected_n, k=k)
    shuffle, checks_s = load_greedy(args.shuffle_dir, expected_n=expected_n)
    check_alignment(greedy, args.dataset_dir, name=f"{args.run_dir.name}/greedy")
    check_alignment(shuffle, args.dataset_dir, name=f"{args.shuffle_dir.name}/greedy")
    checks_p = shuffle_checks(greedy, shuffle, args.dataset_dir, args.shuffle_dataset_dir,
                              name=f"{args.shuffle_dir.name}/permutation")

    pt = per_target(greedy, topk, shuffle, k_max=k)
    sl = slices(pt["target_depth"].to_numpy(), b=args.bootstrap_samples, seed=args.seed)
    depths = [d for d in sl if d != "all"]

    # ---- per pass ----------------------------------------------------------- #
    greedy_specs = [("greedy", "semantic_equivalent_rate", "equiv"),
                    ("greedy", "invalid_rate", "invalid"),
                    ("greedy", "valid_miss_distance", "valid_miss_distance")]
    pass_specs = [("sampling", f"pass_at_{j}", f"pass_at_{j}") for j in range(1, k + 1)]
    shuffle_specs = [("shuffle", "semantic_equivalent_rate", "shuffle_equiv"),
                     ("shuffle", "invalid_rate", "shuffle_invalid")]
    overall = estimate_rows(pt, greedy_specs + pass_specs + shuffle_specs, *sl["all"], depth="all")
    by_depth = [row for d in depths
                for row in estimate_rows(pt, greedy_specs + pass_specs[-1:], *sl[d], depth=d)]

    # ---- paired comparisons ------------------------------------------------- #
    diff_specs = [("sampling_vs_greedy", f"pass_at_{j}_minus_greedy_rate", f"pass_at_{j}_minus_greedy")
                  for j in range(1, k + 1)]
    shuffle_pair_specs = [("greedy_vs_shuffle", "greedy_valid_miss_distance", "paired_greedy_distance"),
                          ("greedy_vs_shuffle", "shuffle_valid_miss_distance", "paired_shuffle_distance"),
                          ("greedy_vs_shuffle", "greedy_closer_share", "greedy_closer"),
                          ("greedy_vs_shuffle", "tie_share", "tie")]
    paired = (estimate_rows(pt, diff_specs, *sl["all"], depth="all", group="comparison")
              + [row for d in depths
                 for row in estimate_rows(pt, diff_specs[-1:], *sl[d], depth=d, group="comparison")]
              + estimate_rows(pt, shuffle_pair_specs, *sl["all"], depth="all", group="comparison"))

    greedy_rec = pt["equiv"].to_numpy() == 1.0
    draw_rec = pt["equivalent_draws"].to_numpy() > 0
    contingency = [{"greedy_recovered": gv, "any_draw_recovered": dv,
                    "n_targets": int(np.sum((greedy_rec == gv) & (draw_rec == dv)))}
                   for gv in (True, False) for dv in (True, False)]

    pd.DataFrame(overall).to_csv(out / "overall.csv", index=False)
    pd.DataFrame(by_depth).to_csv(out / "by_depth.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(contingency).to_csv(out / "contingency.csv", index=False)

    # ---- checks + manifest -------------------------------------------------- #
    checks_df = pd.DataFrame(checks_g + checks_t + checks_s + checks_p)
    checks_df.to_csv(out / "checks.csv", index=False)
    n_violations = int(checks_df["violations"].sum())

    pk = f"pass_at_{k}"
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(args.run_dir),
        "shuffle_dir": str(args.shuffle_dir),
        "dataset_dir": str(args.dataset_dir),
        "shuffle_dataset_dir": str(args.shuffle_dataset_dir),
        "expected_n_targets": expected_n,
        "top_k": k,
        "bootstrap": {"samples": args.bootstrap_samples, "seed": args.seed,
                      "by_depth": "resampled within the depth; seed + 100 * target_depth",
                      "overall": "depth-stratified: resample i is the union of the depth resamples i",
                      "interval": "percentile 2.5/97.5"},
        "check_violations": n_violations,
        "thesis_objects": {
            "fig:exp1_equivalence_by_depth": [
                {"files": ["by_depth.csv", "overall.csv"],
                 "filter": f"(pass=='greedy' & metric=='semantic_equivalent_rate') | "
                           f"(pass=='sampling' & metric=='{pk}')"},
                {"file": "paired.csv", "filter": f"metric=='{pk}_minus_greedy_rate' & target_depth!='all'"}],
            "fig:exp1_pass_at_k": [
                {"file": "overall.csv",
                 "filter": "pass=='sampling' | (pass=='greedy' & metric=='semantic_equivalent_rate')"},
                {"file": "paired.csv", "filter": "comparison=='sampling_vs_greedy' & target_depth=='all'"}],
            "fig:exp1_greedy_draws_mosaic": [{"file": "contingency.csv"}],
            "fig:exp1_invalid_by_depth": [
                {"files": ["by_depth.csv", "overall.csv"], "filter": "pass=='greedy' & metric=='invalid_rate'"}],
            "fig:exp1_valid_miss_distance": [
                {"files": ["by_depth.csv", "overall.csv"],
                 "filter": "pass=='greedy' & metric=='valid_miss_distance'", "n": "n_effective"}],
            "sec:exp1_res_recovery": [
                {"file": "overall.csv", "filter": "pass=='shuffle' & metric=='semantic_equivalent_rate'"},
                {"file": "contingency.csv"}],
            "sec:exp1_res_failure": [
                {"file": "overall.csv", "filter": "pass=='shuffle' & metric=='invalid_rate'"},
                {"file": "paired.csv", "filter": "comparison=='greedy_vs_shuffle'", "n": "n_effective"},
                {"file": "checks.csv", "filter": "source.str.endswith('/permutation')",
                 "backs": "the shuffled pass returned the greedy outputs, permuted as the embeddings "
                          "were, each target receiving another target's embedding"}],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"[exp1] wrote tables to {out}  (check violations: {n_violations})")
    if n_violations:
        raise SystemExit(f"{n_violations} consistency violations (see checks.csv)")


if __name__ == "__main__":
    main()
