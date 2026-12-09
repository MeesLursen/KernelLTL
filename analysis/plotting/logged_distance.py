"""Thesis figure: the logged mean semantic distance over all targets, per curriculum stage.

The figure of the Experiment 1 discussion (fig:exp1_logged_distance). After
every epoch the training run logged the mean semantic distance over all
targets of the stage's evaluation set, a recovery counting 0 and an invalid
output 1 (``eval_semantic_distance``). As each invalid output adds 1/n to that
mean, it splits into the part of the invalid outputs, which equals the invalid
rate (``eval_invalid_rate``), and the part of the valid misses.

One panel per stage (2x2), drawn at the size it is printed (\\textwidth, 6.69 in):
  solid line    the logged mean distance
  dashed line   the part of the valid misses: the logged distance minus the invalid rate
  band          between the two lines: the part of the invalid outputs (the invalid rate)
  dotted line   the restored checkpoint (minimum evaluation cross-entropy), labelled
                with its epoch as in fig:training_curves; no other epoch is marked

Colour follows the measure across the thesis figures: the invalid rate is
yellow (fig:training_curves) and the valid misses are blue (Experiment 1).

Input: the per-stage ``logs/metrics_history.jsonl`` files, read by
``training_curves.load_metrics``.

Usage (from the repository root, as a module)::

    python -m analysis.plotting.logged_distance \
        --model-dir <artifacts>/models/CE/final \
        --output-dir <artifacts>/analysis/figures/exp1

Outputs: exp1_logged_distance.png and .pdf in --output-dir.
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.plotting.logged_distance ...")

import argparse
from pathlib import Path

from analysis.plotting.style import AQUA, BLUE, DARK, INK, INK_2, YELLOW, label_point, style_axes
from analysis.plotting.training_curves import STAGES, load_metrics
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

C_TOTAL, C_MISS, C_INV, RESTORE = AQUA, BLUE, YELLOW, DARK
BAND_ALPHA = 0.35


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path,
                   help="Trained model dir holding stage1..stage4/logs/ (e.g. <artifacts>/models/CE/final).")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Where exp1_logged_distance.png/.pdf are written (e.g. <artifacts>/analysis/figures/exp1).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = load_metrics(args.model_dir)
    fig, axes = plt.subplots(2, 2, figsize=(6.69, 4.7), constrained_layout=True)

    for j, (st, ax) in enumerate(zip(STAGES, axes.flat)):
        rows = data[st]
        ep = np.array([r["epoch"] for r in rows])
        dist = np.array([r["distance"] for r in rows])
        miss = dist - np.array([r["inv_rate"] for r in rows])
        restored = min(rows, key=lambda r: r["eval_loss"])["epoch"]

        style_axes(ax)
        ax.fill_between(ep, miss, dist, color=C_INV, alpha=BAND_ALPHA, lw=0, zorder=1)
        # where there are no invalid outputs the lines coincide: the wider solid line
        # under the narrower dashed one keeps both visible
        ax.plot(ep, dist, color=C_TOTAL, lw=2.6, zorder=3)
        ax.plot(ep, miss, color=C_MISS, lw=1.4, ls="--", zorder=4)
        ax.axvline(restored, color=RESTORE, lw=1.0, ls=":", zorder=2)
        top = dist.max() * 1.12
        ax.set_ylim(0, top)
        label_point(ax, f"ep {restored:.0f}", restored, top, ep.max(), -2, halo=True)
        ax.set_xlim(ep.min() - 0.5, ep.max() + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
        ax.set_title(f"Stage {j + 1}", fontsize=10, color=INK, pad=4)
        if j >= 2:
            ax.set_xlabel("epoch", fontsize=9, color=INK)
        if j % 2 == 0:
            ax.set_ylabel("mean semantic distance", fontsize=9, color=INK)

        # the quantities the discussion reads off the panels
        after = ep >= restored
        print(f"  {st}: restored ep{restored:.0f}; logged distance {dist.min():.4f}-{dist.max():.4f}; "
              f"valid-miss part {miss.min():.4f}-{miss.max():.4f} (from the restored epoch on: "
              f"{miss[after].min():.4f}-{miss[after].max():.4f})")

    handles = [Line2D([], [], color=C_TOTAL, lw=2.6),
               Line2D([], [], color=C_MISS, lw=1.4, ls="--"),
               Patch(facecolor=C_INV, alpha=BAND_ALPHA, lw=0),
               Line2D([], [], color=RESTORE, lw=1.0, ls=":")]
    labels = ["mean distance over all targets (invalid output = 1)", "part of the valid misses",
              "part of the invalid outputs (= invalid rate)", "restored checkpoint"]
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8,
               labelcolor=INK_2, handlelength=2.4, columnspacing=1.6)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        out = args.output_dir / f"exp1_logged_distance.{ext}"
        fig.savefig(out, bbox_inches="tight", **kw)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
