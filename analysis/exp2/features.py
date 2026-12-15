"""Experiment 2, step 1 of 2 (GPU): the representation quantities of targets and misses.

Reads the kernel, the fixed objects of the geometry analysis (used as they are: the
tolerance, the rank and the eigendecomposition fix the basis), the validation dataset,
the stage-4 training set and the greedy validation records, and writes the tables the
statistics step reads:

  targets.csv     one row per validation target: syntax (depth, operator presence),
                  outcome (recovered, invalid), Var(phi), the share of the traces on which
                  it differs from the nearer of top and bottom, R^2_phi with the ceiling of
                  that set, and the squared distance, retention and ceiling of the difference
                  from its nearest training behaviour (see ``analysis.exp2.neighbours``)
  misses.csv      one row per valid greedy output that is not equivalent to its target: the
                  share of the traces on which the two disagree, the kept squared length
                  ||d~||^2 of their difference, its retention R2 and the ceiling kappa_D
                  (thesis eq. miss_terms); and what the output is: a behaviour of the
                  training data (the trivial ones included), its target's nearest training
                  behaviour (any behaviour at the nearest distance), or a behaviour that lies
                  closer to its target than every training behaviour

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
from analysis.common.kernel_geometry import (Projector, ceiling, embedding_numerators, exact_counts,
                                             load_kernel, resolve_device, set_exact_matmul,
                                             stored_embeddings)
from analysis.common.load import check_alignment, load_greedy, read_dataset_size, read_formulas
from analysis.exp2.neighbours import TRIVIAL, load_pool, nearest
from formula_utils import str_to_formula

# Leverages of the disagreement set, kept only for the bound checks and not written out.
CHECK_ONLY = ["L_D", "l_D"]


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
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-check-failures", action="store_true")
    return p.parse_args()


def pair_quantities(proj: Projector, D: torch.Tensor, Ca: int, Cb: int, kept: float) -> dict:
    """The quantities of the difference between two formulae that disagree on the traces D.

    ``Ca`` and ``Cb`` count the traces that satisfy each formula and ``kept`` is ||d~||^2.
    """
    N = proj.N
    st = proj.set_stats(D)
    share = st["size"] / N
    d2 = share - ((int(Ca) - int(Cb)) / N) ** 2
    return {"share": share, "d2": d2, "kept": kept, "R2": kept / d2,
            "kappa_D": ceiling(st["l"], share), "L_D": st["L"], "l_D": st["l"]}


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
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
    satisfied_side = C <= N - C                      # D: the minority set, against the nearer constant
    minority = np.minimum(C, N - C) / N
    t_rows = []
    for i in range(n):
        st = proj.set_stats((S[i] if satisfied_side[i] else ~S[i]).nonzero().squeeze(1))
        f = str_to_formula(formulas[i])
        t_rows.append({
            "formula_id": i, "depth": f.depth(),
            **{f"op_{k}": v for k, v in operator_presence(f).items()},
            "recovered": int(greedy.at[i, "is_semantic_equivalent"]),
            "invalid": int(greedy.at[i, "is_invalid"]),
            "var": var[i], "minority_share": minority[i],
            "R2_phi": kept_phi[i] / var[i], "kappa_phi": ceiling(st["l"], minority[i]),
            "L_D": st["L"], "l_D": st["l"],
        })
        if (i + 1) % 1000 == 0:
            print(f"[exp2-features] targets: {i + 1}/{n}", flush=True)
    targets = pd.DataFrame(t_rows)

    # ------------------------- nearest training behaviour -------------------- #
    pool = load_pool(args.train_dir)
    print(f"[exp2-features] neighbour pool: {len(pool.formulas)} training behaviours", flush=True)
    seen = sum(p is not None for p in pool.positions_of(emb))
    if seen:
        raise SystemExit(f"{seen} targets are training behaviours: they have no nearest other formula")
    position = nearest(S, C, pool, kd, k=1)[:, 0]
    used = np.unique(position)
    nb = [None] * n
    near_n2d2 = np.empty(n, dtype=np.int64)          # N^2 ||d||^2 to the nearest, an exact integer
    mism = 0
    for s in range(0, used.size, 512):
        block = used[s:s + 512]
        Sb = evaluate([pool.formulas[j] for j in block])
        Ab, Cb = exact_counts(Sb, kd.F)
        num_b = embedding_numerators(Ab, Cb, B, N)
        mism += int((stored_embeddings(num_b, N) != pool.stored(block)).any(axis=1).sum())
        tgt = np.flatnonzero(np.isin(position, block))
        loc = np.searchsorted(block, position[tgt])
        kept = proj.kept_sq(num[tgt] - num_b[loc])
        for a, b, kp in zip(tgt, loc, kept):
            D = (S[int(a)] ^ Sb[int(b)]).nonzero().squeeze(1)
            nb[int(a)] = pair_quantities(proj, D, C[a], Cb[b], kp)
            near_n2d2[a] = N * D.numel() - (C[a] - Cb[b]) ** 2
    check("neighbour_embeddings_reproduced_bit_for_bit_mismatched_rows", mism, mism == 0)
    nearest_pairs = pd.DataFrame(nb)
    targets["nearest_d2"] = nearest_pairs["d2"].to_numpy()
    targets["nearest_R2"] = nearest_pairs["R2"].to_numpy()
    targets["nearest_kappa"] = nearest_pairs["kappa_D"].to_numpy()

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
    m_kept = proj.kept_sq(num[fids] - num_o)
    misses = pd.DataFrame([{"formula_id": int(fid),
                            **pair_quantities(proj, (S[int(fid)] ^ So[j]).nonzero().squeeze(1), C[fid], Co[j],
                                              m_kept[j])}
                           for j, fid in enumerate(fids)])

    # ------------------------ what the wrong outputs are --------------------- #
    # Whether the decoder fell back on a behaviour it was trained on. An output is looked up
    # among the training behaviours by its stored embedding, which tells them apart exactly,
    # and every hit is confirmed on the satisfaction vectors. The trivial formulae are
    # training behaviours too, but outside the neighbour pool; their distance from a target
    # is Var(phi), so N^2 times it is C (N - C).
    out_position = pool.positions_of(stored_embeddings(num_o, N))
    trivial = (Co == 0) | (Co == N)
    v = int(np.sum(trivial != np.array([p == TRIVIAL for p in out_position])))
    check("miss_outputs_trivial_exactly_when_their_embedding_is_zero_violations", v, v == 0)
    hits = np.array([j for j, p in enumerate(out_position) if p is not None and p != TRIVIAL], dtype=np.int64)
    in_pool = np.zeros(len(fids), dtype=bool)
    for s in range(0, hits.size, 512):
        block = hits[s:s + 512]
        Sp = evaluate([pool.formulas[out_position[j]] for j in block])
        in_pool[block] = (Sp == So[torch.from_numpy(block).to(device)]).all(dim=1).cpu().numpy()
    v = int(hits.size - in_pool.sum())
    check("miss_outputs_sharing_an_embedding_with_another_training_behaviour", v, v == 0)
    o_n2d2 = np.int64(N) * m_size.astype(np.int64) - (C[fids] - Co) ** 2       # N^2 ||d||^2, exact
    to_trivial = C[fids] * (np.int64(N) - C[fids])
    v = int(np.sum(in_pool & (o_n2d2 < near_n2d2[fids])))
    check("miss_outputs_in_the_pool_closer_than_the_nearest_violations", v, v == 0)
    misses["output_in_training"] = (in_pool | trivial).astype(int)
    misses["output_is_nearest"] = (in_pool & (o_n2d2 == near_n2d2[fids])).astype(int)
    misses["output_closer_than_training"] = (o_n2d2 < np.minimum(near_n2d2[fids], to_trivial)).astype(int)

    # --------------------------------- checks -------------------------------- #
    tol = 1e-9
    frames = (("targets", targets, "R2_phi", "kappa_phi", "L_D", "l_D", "minority_share"),
              ("nearest_pairs", nearest_pairs, "R2", "kappa_D", "L_D", "l_D", "share"),
              ("misses", misses, "R2", "kappa_D", "L_D", "l_D", "share"))
    for name, frame, r2, kap, L, l, share in frames:
        v = int(((frame[r2] < -tol) | (frame[r2] > frame[kap] + tol)).sum())
        check(f"{name}_retention_within_0_and_ceiling_violations", v, v == 0)
        v = int(((frame[l] < frame[L] / r - tol) | (frame[l] > np.minimum(1.0, frame[L]) + tol)).sum())
        check(f"{name}_group_leverage_within_bounds_violations", v, v == 0)
        # kappa_D - l_D <= |D|/N: the bound on how far the split of eq. miss_terms can be off
        slack = frame[kap] - frame[l]
        v = int(((slack < -tol) | (slack > frame[share] + tol)).sum())
        check(f"{name}_ceiling_slack_within_0_and_share_violations", v, v == 0)

    targets.drop(columns=CHECK_ONLY).to_csv(out / "targets.csv", index=False)
    misses.drop(columns=CHECK_ONLY + ["d2"]).to_csv(out / "misses.csv", index=False)
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(out / "checks.csv", index=False)
    failed = checks_df.loc[~checks_df["ok"], "check"].tolist()
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {"kernel_dir": str(args.kernel_dir), "geometry_dir": str(args.geometry_dir),
                   "dataset_dir": str(args.dataset_dir), "train_dir": str(args.train_dir),
                   "run_dir": str(args.run_dir)},
        "r": r, "N": N, "n_targets": n,
        "neighbour_pool": {"behaviours": len(pool.formulas), "source": "distinct non-trivial behaviours "
                           "of the stage-4 training set, told apart by their stored embedding"},
        "counts": {"recovered": int(targets["recovered"].sum()), "invalid": int(targets["invalid"].sum()),
                   "misses": int(len(misses))},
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
