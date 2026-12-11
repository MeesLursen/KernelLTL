"""The formulae a target is most easily confused with: its nearest training behaviours.

The regression holds every target against its nearest other formula. The pair retention
says something that the two own retentions do not only when the two formulae lie close
together: for unrelated formulae it is their variance-weighted average. The validation
set is too sparse for that, and by construction it holds no behaviour the decoder was
trained on. The pool is therefore the set of distinct behaviours of the stage-4 training
set. No formula is drawn for it.

Distinct behaviours are told apart by their stored embedding. On the thesis data that is
exact: 410,804 distinct embeddings for the 410,805 distinct satisfaction vectors certified
at the dataset build, with the two trivial formulae sharing the zero embedding. The trivial
formulae are left out of the pool, since R^2_phi already measures the separation from them.

The training set stores no satisfaction vectors, so every behaviour of the pool is
evaluated on the trace sample once. The search is exact: N^2 ||d||^2 is an integer, and
ties go to the behaviour that comes first in the training set.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from analysis.common.formulas import satisfaction
from analysis.common.kernel_geometry import KernelData, exact_counts
from analysis.common.load import read_formulas
from formula_utils import str_to_formula

TRIVIAL = -1          # position of the trivial formulae, which are in the training set but not in the pool


def digest(row: np.ndarray) -> bytes:
    """128-bit key of one stored (float32) embedding."""
    return hashlib.blake2b(row.tobytes(), digest_size=16).digest()


@dataclass
class Pool:
    formulas: list[str]               # one formula per distinct behaviour, in training order
    rows: np.ndarray                  # its row in the training set
    training_embeddings: np.ndarray   # the stored embeddings of the whole training set (memory-mapped)
    position: dict[bytes, int]        # embedding key -> position in the pool, or TRIVIAL

    def stored(self, positions: np.ndarray) -> np.ndarray:
        """The stored embeddings of the behaviours at these positions."""
        return self.training_embeddings[self.rows[positions]]

    def positions_of(self, embeddings: np.ndarray) -> list[int | None]:
        """Position in the pool of each embedding; None for a behaviour that is not in training."""
        return [self.position.get(digest(row)) for row in embeddings]


def load_pool(train_dir: Path) -> Pool:
    """The distinct non-trivial behaviours of a training set, each by its first formula."""
    strings = read_formulas(train_dir)
    emb = torch.load(Path(train_dir) / "embeddings.pt", map_location="cpu", mmap=True).numpy()
    if emb.shape[0] != len(strings) or emb.dtype != np.float32:
        raise ValueError(f"{train_dir}: embeddings {emb.shape} {emb.dtype} for {len(strings)} formulas")
    position: dict[bytes, int] = {}
    rows: list[int] = []
    for i, row in enumerate(emb):
        key = digest(row)
        if key not in position:
            if row.any():
                position[key] = len(rows)
                rows.append(i)
            else:
                position[key] = TRIVIAL
    return Pool([strings[i] for i in rows], np.array(rows, dtype=np.int64), emb, position)


def nearest(S: torch.Tensor, C: np.ndarray, pool: Pool, kd: KernelData, *, k: int,
            chunk: int = 2048) -> np.ndarray:
    """Positions in the pool of the k behaviours with the smallest ||d||^2 to each target (n, k).

    ``S`` holds the targets' satisfaction vectors as rows and ``C`` their counts.
    """
    n, N, P = int(S.shape[0]), kd.N, len(pool.formulas)
    if k > P:
        raise ValueError(f"{k} neighbours asked for from a pool of {P}")
    if N * N > np.iinfo(np.int64).max // P:
        raise ValueError("N^2 times the pool size does not fit in int64")
    targets = S.to(torch.float32)
    best = np.empty((n, 0), dtype=np.int64)
    for s in range(0, P, chunk):
        block = torch.stack([satisfaction(str_to_formula(f), kd.traces, time_index=kd.time_index)
                             for f in pool.formulas[s:s + chunk]])
        joint, Cb = exact_counts(block, targets)                       # (b, n), (b,)
        if ((Cb == 0) | (Cb == N)).any():
            raise ValueError("the pool holds a trivial formula with a non-zero stored embedding")
        size = C[:, None] + Cb[None, :] - 2 * joint.T
        d2 = N * size - (C[:, None] - Cb[None, :]) ** 2                # N^2 ||d||^2, exact
        # one integer per candidate that orders by distance first and by position second
        key = np.concatenate([best, d2 * P + np.arange(s, s + Cb.size)], axis=1)
        if key.shape[1] > k:
            key = np.take_along_axis(key, np.argpartition(key, k - 1, axis=1)[:, :k], axis=1)
        best = key
        if (s // chunk) % 20 == 0:
            print(f"[exp2-features] neighbour search: {min(s + chunk, P)}/{P} behaviours", flush=True)
    return np.sort(best, axis=1) % P
