"""Experiment 2, step 1 of 2 (GPU): the representation quantities of targets, neighbours, misses.

Reads the kernel, the fixed objects of the geometry analysis (used as they are: the
tolerance, the rank and the eigendecomposition fix the basis), the validation dataset,
the stage-4 training set and the greedy validation records, and writes the tables the
statistics step reads:

  targets.csv     one row per validation target: syntax (depth, operator presence),
                  outcome (recovered, invalid), Var(phi), R^2_phi with the ceiling of the
                  target's minority set, and the neighbour aggregates for every k in --ks
  neighbours.csv  one row per (target, rank) over the k_max nearest training behaviours
                  (see ``analysis.exp2.neighbours``)
  misses.csv      one row per valid greedy output that is not equivalent to its target,
                  with the terms of thesis eq. miss_terms (the third is R2), the scale at which the
                  kept difference reaches the decoder, and where the output sits among the
                  target's neighbours

  invalid_outputs.csv  one row per invalid greedy output: the two strings, and what the output
                  looks like (see ``analysis.exp2.invalid_strings``)

plus checks.csv and manifest.json. Every quantity comes from the satisfaction vectors in
exact counts and float64; the stored embeddings are only used to check that the counts
reproduce them bit for bit, and to tell the training behaviours apart.

Usage (from the repository root, as a module, on a GPU node)::

    python -m analysis.exp2.features \
        --kernel-dir <artifacts>/kernel \
        --geometry-dir <artifacts>/analysis/geometry \
        --dataset-dir <artifacts>/datasets/validation \
        --train-dir <artifacts>/datasets/stage4/train \
        --run-dir <artifacts>/validation/ce_base \
        --output-dir <artifacts>/analysis/exp2/features
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.exp2.features ...")

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.common.formulas import OPERATOR_NAMES, operator_presence, satisfaction
from analysis.common.kernel_geometry import (Projector, ceiling, embedding_numerators,
                                             even_ceiling, exact_counts, load_kernel,
                                             resolve_device, set_exact_matmul, stored_embeddings)
from analysis.common.load import check_alignment, load_greedy, read_dataset_size, read_formulas
from analysis.exp2.invalid_strings import LONG, describe, tokens
from analysis.exp2.neighbours import load_pool, nearest
from formula_utils import str_to_formula


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--kernel-dir", required=True, type=Path)
    p.add_argument("--geometry-dir", required=True, type=Path,
                   help="Output dir of analysis.geometry.run_geometry (its fixed/ objects are used).")
    p.add_argument("--dataset-dir", required=True, type=Path, help="Validation dataset dir.")
    p.add_argument("--train-dir", required=True, type=Path,
                   help="Stage-4 training set dir, whose distinct behaviours are the neighbour pool.")
    p.add_argument("--run-dir", required=True, type=Path,
                   help="Conditioned validation run dir (per_sample/greedy.jsonl).")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--ks", default="1,5",
                   help="Neighbour counts for the aggregates: 1 is reported, the others are checks.")
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-check-failures", action="store_true")
    return p.parse_args()


def pair_quantities(proj: Projector, Sa: torch.Tensor, Sb: torch.Tensor, Ca: int, Cb: int,
                    kept: float) -> dict:
    """Every quantity of a pair of formulae, from their satisfaction vectors.

    ``Ca`` and ``Cb`` count the satisfying traces and ``kept`` is ||d~||^2. ``relative_d2``
    is ||d||^2 over the sum of the two variances: 0 for equivalent formulae, 1 for
    unrelated ones.
    """
    N = proj.N
    st = proj.set_stats((Sa ^ Sb).nonzero().squeeze(1))
    size, diff = st["size"], int(Ca) - int(Cb)
    share = size / N
    d2 = share - (diff / N) ** 2
    variances = Ca / N * (1.0 - Ca / N) + Cb / N * (1.0 - Cb / N)
    return {"D_size": size, "share": share, "n_plus": (size + diff) // 2, "n_minus": (size - diff) // 2,
            "d2": d2, "relative_d2": d2 / variances, "kept": kept, "R2": kept / d2,
            "L_D": st["L"], "l_D": st["l"], "kappa_D": ceiling(st["l"], share),
            "mean_leverage": st["L"] / size, "even_L_D": proj.r * share,
            "kappa_even": even_ceiling(proj.r, share)}


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    ks = sorted({int(k) for k in args.ks.split(",")})
    k_max = ks[-1]
    set_exact_matmul()
    device = resolve_device(args.device)
    kd = load_kernel(args.kernel_dir, device)
    N = kd.N
    checks: list[dict] = []

    def check(name: str, value, ok: bool) -> None:
        checks.append({"check": name, "value": value, "ok": bool(ok)})

    def evaluate(formulas: list[str]) -> torch.Tensor:
        return torch.stack([satisfaction(str_to_formula(f), kd.traces, time_index=kd.time_index)
                            for f in formulas])

    # ------------------------- basis from the geometry run ------------------ #
    spec = np.load(args.geometry_dir / "fixed" / "spectrum.npz")
    B = exact_counts(kd.F, kd.F)[1]
    check("anchor_counts_match_geometry", int(np.sum(B != spec["anchor_counts"])),
          np.array_equal(B, spec["anchor_counts"]))
    proj = Projector(kd.F, B, spec["eigenvalues"], spec["eigenvectors"], float(spec["tolerance"]))
    r = proj.r
    lev_diff = float(np.max(np.abs(proj.leverage.cpu().numpy()
                                   - np.load(args.geometry_dir / "fixed" / "leverage.npy"))))
    check("rank_matches_geometry", r, r == int(spec["rank"]))
    check("leverage_matches_geometry_max_abs", lev_diff, lev_diff < 1e-12)
    print(f"[exp2-features] basis rebuilt: r={r}, N={N}, device={device}", flush=True)

    # ------------------------------ validation data -------------------------- #
    n = read_dataset_size(args.dataset_dir)
    formulas = read_formulas(args.dataset_dir)
    emb = torch.load(args.dataset_dir / "embeddings.pt", map_location="cpu").numpy()
    S = torch.load(args.dataset_dir / "satisfactions.pt", map_location="cpu").to(torch.bool).to(device)
    if S.shape != (n, N) or len(formulas) != n:
        raise SystemExit(f"dataset shapes {tuple(S.shape)} / {len(formulas)} do not match n={n}, N={N}")
    greedy, load_checks = load_greedy(args.run_dir, expected_n=n)
    check_alignment(greedy, args.dataset_dir, name=f"{args.run_dir.name}/greedy")
    for c in load_checks:
        check(f"records_{c['check']}", c["violations"], c["violations"] == 0)
    greedy = greedy.set_index("formula_id").sort_index()

    # ---------------------------------- targets ------------------------------ #
    A, C = exact_counts(S, kd.F)
    num = embedding_numerators(A, C, B, N)
    mism = int((stored_embeddings(num, N) != emb).any(axis=1).sum())
    check("embeddings_reproduced_bit_for_bit_mismatched_rows", mism, mism == 0)
    rate = C / N
    var = rate * (1.0 - rate)
    kept_phi = proj.kept_sq(num)
    satisfied_side = C <= N - C
    minority = np.minimum(C, N - C) / N
    t_rows = []
    for i in range(n):
        D = (S[i] if satisfied_side[i] else ~S[i]).nonzero().squeeze(1)
        st = proj.set_stats(D)
        f = str_to_formula(formulas[i])
        t_rows.append({
            "formula_id": i, "formula": formulas[i], "depth": f.depth(),
            **{f"op_{k}": v for k, v in operator_presence(f).items()},
            "recovered": int(greedy.at[i, "is_semantic_equivalent"]),
            "invalid": int(greedy.at[i, "is_invalid"]),
            "output_tokens": len(tokens(greedy.at[i, "generated_formula_str"])),
            "rate": rate[i], "var": var[i], "minority_share": minority[i],
            "minority_side": "satisfying" if satisfied_side[i] else "falsifying",
            "kept_phi": kept_phi[i], "R2_phi": kept_phi[i] / var[i],
            "L_D_phi": st["L"], "l_D_phi": st["l"], "kappa_phi": ceiling(st["l"], minority[i]),
            "mean_leverage_phi": st["L"] / st["size"], "kappa_even_phi": even_ceiling(r, minority[i]),
        })
        if (i + 1) % 1000 == 0:
            print(f"[exp2-features] targets: {i + 1}/{n}", flush=True)
    targets = pd.DataFrame(t_rows)

    # -------------------------------- neighbours ----------------------------- #
    pool = load_pool(args.train_dir)
    print(f"[exp2-features] neighbour pool: {len(pool.formulas)} training behaviours", flush=True)
    seen = sum(p is not None for p in pool.positions_of(emb))
    if seen:
        raise SystemExit(f"{seen} targets are training behaviours: they have no nearest other formula")
    position = nearest(S, C, pool, kd, k=k_max)                        # (n, k_max), nearest first
    used = np.unique(position)
    n_rows, mism = [], 0
    for s in range(0, used.size, 512):
        block = used[s:s + 512]
        Sb = evaluate([pool.formulas[j] for j in block])
        Ab, Cb = exact_counts(Sb, kd.F)
        num_b = embedding_numerators(Ab, Cb, B, N)
        mism += int((stored_embeddings(num_b, N) != pool.stored(block)).any(axis=1).sum())
        tgt, rank = np.nonzero(np.isin(position, block))
        loc = np.searchsorted(block, position[tgt, rank])
        kept = proj.kept_sq(num[tgt] - num_b[loc])
        for a, q, b, kp in zip(tgt, rank, loc, kept):
            n_rows.append({"formula_id": int(a), "rank": int(q) + 1, "train_row": int(pool.rows[block[b]]),
                           "neighbour": pool.formulas[block[b]],
                           **pair_quantities(proj, S[int(a)], Sb[int(b)], C[a], Cb[b], kp)})
        if (s // 512) % 10 == 0:
            print(f"[exp2-features] neighbours: {len(n_rows)}/{position.size} pairs", flush=True)
    neighbours = pd.DataFrame(n_rows).sort_values(["formula_id", "rank"], ignore_index=True)
    check("neighbour_embeddings_reproduced_bit_for_bit_mismatched_rows", mism, mism == 0)
    by_rank = neighbours.pivot(index="formula_id", columns="rank", values="d2").to_numpy()
    disorder = int((np.diff(by_rank, axis=1) < -1e-12).any(axis=1).sum())
    check("targets_whose_neighbours_are_out_of_order", disorder, disorder == 0)

    neighbours["above_chance"] = (neighbours["R2"] > neighbours["mean_leverage"]).astype(float)
    weighted_kappa = neighbours["kappa_D"] * neighbours["d2"]
    for k in ks:
        sel = neighbours["rank"] <= k
        g = neighbours[sel].groupby("formula_id")
        d2_sum = g["d2"].sum()
        agg = pd.DataFrame({
            f"mean_d2_k{k}": g["d2"].mean(),
            # pooled = ratio of sums: the fraction of the summed squared distance that is kept
            f"pooled_R2_k{k}": g["kept"].sum() / d2_sum,
            # the pooled retention if every pair kept up to its own ceiling
            f"pooled_kappa_k{k}": weighted_kappa[sel].groupby(neighbours.loc[sel, "formula_id"]).sum() / d2_sum,
            f"mean_share_k{k}": g["share"].mean(),
            f"mean_relative_d2_k{k}": g["relative_d2"].mean(),
            f"frac_above_chance_k{k}": g["above_chance"].mean(),
        })
        targets = targets.merge(agg, left_on="formula_id", right_index=True, how="left")

    # ---------------------------------- misses ------------------------------- #
    miss_rec = greedy[(~greedy["is_invalid"]) & (~greedy["is_semantic_equivalent"])]
    fids = np.array(miss_rec.index.to_numpy(), dtype=np.int64)
    So = evaluate(list(miss_rec["generated_formula_str"]))
    m_size = (S[torch.from_numpy(fids).to(device)] ^ So).sum(dim=1).cpu().numpy()
    if not m_size.all():
        raise SystemExit(f"{int((m_size == 0).sum())} misses agree with their target on every trace")
    bad = int(np.sum(np.abs(miss_rec["semantic_distance"].to_numpy() * N - m_size) >= 0.5))
    check("miss_recorded_distance_reproduced_mismatches", bad, bad == 0)
    Ao, Co = exact_counts(So, kd.F)
    num_o = embedding_numerators(Ao, Co, B, N)
    diff = num[fids] - num_o
    m_kept = proj.kept_sq(diff)
    # ||e - e'||^2, the distance between the two embeddings as the decoder receives them
    emb_d2 = ((diff.astype(np.float64) / float(N * N)) ** 2).sum(axis=1)
    out_position = pool.positions_of(stored_embeddings(num_o, N))
    mi_rows = []
    for j, fid in enumerate(fids):
        q = pair_quantities(proj, S[int(fid)], So[j], C[fid], Co[j], m_kept[j])
        ranks = np.flatnonzero(position[fid] == out_position[j]) if out_position[j] is not None else ()
        mi_rows.append({
            "formula_id": int(fid), "depth": int(miss_rec.at[fid, "target_depth"]),
            "generated_formula": miss_rec.at[fid, "generated_formula_str"],
            "generated_depth": int(miss_rec.at[fid, "generated_depth"]), **q,
            "out_of_reach": 1.0 - q["kappa_D"], "further_loss": q["kappa_D"] - q["R2"],
            "ceiling_slack": q["kappa_D"] - q["l_D"],
            # the eigenvalue of W along the kept difference: how strongly it reaches the decoder
            "emb_d2": emb_d2[j], "scale": emb_d2[j] / q["kept"],
            "output_in_training": int(out_position[j] is not None),
            "output_neighbour_rank": int(ranks[0]) + 1 if len(ranks) else np.nan,
        })
        if (j + 1) % 500 == 0:
            print(f"[exp2-features] misses: {j + 1}/{len(fids)}", flush=True)
    misses = pd.DataFrame(mi_rows)

    # ---------------------------- invalid outputs ---------------------------- #
    inv = greedy[greedy["is_invalid"]]
    invalid = pd.DataFrame([{"formula_id": int(i), "target": formulas[i], "output": s,
                             "output_tokens": len(tokens(s)), **describe(s)}
                            for i, s in inv["generated_formula_str"].items()])
    train_tokens = np.array([len(tokens(s)) for s in read_formulas(args.train_dir)])

    # --------------------------------- checks -------------------------------- #
    tol = 1e-9
    for name, frame, r2, kap in (("targets", targets, "R2_phi", "kappa_phi"),
                                 ("neighbours", neighbours, "R2", "kappa_D"),
                                 ("misses", misses, "R2", "kappa_D")):
        v = int(((frame[r2] < -tol) | (frame[r2] > frame[kap] + tol)).sum())
        check(f"{name}_retention_within_0_and_ceiling_violations", v, v == 0)
    for name, frame, L, l in (("targets", targets, "L_D_phi", "l_D_phi"),
                              ("neighbours", neighbours, "L_D", "l_D"),
                              ("misses", misses, "L_D", "l_D")):
        v = int(((frame[l] < frame[L] / r - tol) | (frame[l] > np.minimum(1.0, frame[L]) + tol)).sum())
        check(f"{name}_group_leverage_within_bounds_violations", v, v == 0)

    targets.to_csv(out / "targets.csv", index=False)
    neighbours.to_csv(out / "neighbours.csv", index=False)
    misses.to_csv(out / "misses.csv", index=False)
    invalid.to_csv(out / "invalid_outputs.csv", index=False)
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(out / "checks.csv", index=False)
    failed = checks_df.loc[~checks_df["ok"], "check"].tolist()
    nonzero = spec["eigenvalues"][:r]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {"kernel_dir": str(args.kernel_dir), "geometry_dir": str(args.geometry_dir),
                   "dataset_dir": str(args.dataset_dir), "train_dir": str(args.train_dir),
                   "run_dir": str(args.run_dir)},
        "r": r, "N": N, "n_targets": n, "ks": ks,
        "neighbour_pool": {"behaviours": len(pool.formulas), "source": "distinct non-trivial behaviours "
                           "of the stage-4 training set, told apart by their stored embedding"},
        "eigenvalues_of_W": {"mean": float(nonzero.mean()), "median": float(np.median(nonzero)),
                             "min": float(nonzero.min()), "max": float(nonzero.max())},
        "counts": {"recovered": int(targets["recovered"].sum()), "invalid": int(targets["invalid"].sum()),
                   "misses": int(len(misses)), "neighbour_pairs": len(neighbours)},
        "training_strings": {"n": int(train_tokens.size), "median_tokens": float(np.median(train_tokens)),
                             "max_tokens": int(train_tokens.max()),
                             f"share_over_{LONG}_tokens": float(np.mean(train_tokens > LONG))},
        "operators": list(OPERATOR_NAMES),
        "environment": {"torch": torch.__version__, "python": platform.python_version(),
                        "device": str(device),
                        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
        "precision": "0/1 counts in fp32 (exact, TF32 off); everything after them float64",
        "check_failures": failed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[exp2-features] wrote {out}  (failed checks: {failed or 'none'})", flush=True)
    if failed and not args.allow_check_failures:
        raise SystemExit(f"{len(failed)} failed checks (see checks.csv): {failed}")


if __name__ == "__main__":
    main()
