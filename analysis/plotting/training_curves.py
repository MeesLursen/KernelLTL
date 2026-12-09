"""Thesis figure: curriculum training curves of the thesis model.

For each of the four curriculum stages this emits a 2x4 panel:
  row 1 -- train vs. eval cross-entropy (nats)
  row 2 -- eval semantic equivalence rate and eval invalid rate (unitless, [0,1]),
           both over all targets of the stage's evaluation set

Markers, each labelled only with its epoch ("ep n"); the legend says what they mean:
  * dotted vertical line + filled dot  -> the restored checkpoint (min eval cross-entropy),
    i.e. the epoch actually handed to the next stage.
  * open square on the rate curve       -> epoch of maximum semantic equivalence rate.

The semantic distance is deliberately not plotted (decision of 2026-11-30): every
mean of it is taken over a subset of the targets (valid outputs, or valid misses)
that changes from epoch to epoch, so its curve cannot be read across epochs.

Input: the per-stage ``logs/metrics_history.jsonl`` files of the trained model,
written at full precision by the training run's metrics logger.

Usage (from the repository root, as a module)::

    python -m analysis.plotting.training_curves \
        --model-dir <artifacts>/models/CE/final \
        --output-dir <artifacts>/analysis/figures/training

Outputs: training_curves.png and training_curves.pdf in --output-dir. Every
analysis writes its figures to its own folder under <artifacts>/analysis/figures/
(training, exp1, geometry, exp2).
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.plotting.training_curves ...")

import argparse
import json
from pathlib import Path

from analysis.plotting.style import (BLUE, DARK, INK, INK_2, ORANGE, VIOLET,
                                     YELLOW, label_point, style_axes)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

STAGES = ["stage1", "stage2", "stage3", "stage4"]

# colour roles in this figure (unchanged hues: colour follows the series, not its slot)
C_TRAIN, C_EVAL, C_RATE, C_INV, RESTORE = BLUE, ORANGE, VIOLET, YELLOW, DARK


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path,
                   help="Trained model dir holding stage1..stage4/logs/ (e.g. <artifacts>/models/CE/final).")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Where training_curves.png/.pdf are written (e.g. <artifacts>/analysis/figures/training).")
    return p.parse_args()


def load_metrics(model_dir: Path) -> dict[str, list[dict]]:
    """Per stage, one row per epoch: train/eval cross-entropy, equivalence rate, invalid rate
    and the logged mean semantic distance (plotted by ``logged_distance``, not here).

    Refuses files that hold more than one run (the logger appends, so a rerun
    into the same output dir would add a second run whose epoch counter restarts).
    """
    out = {}
    for st in STAGES:
        path = model_dir / st / "logs" / "metrics_history.jsonl"
        train, evals = {}, {}
        last = {"train_epoch_end": -1.0, "eval_epoch_end": -1.0}
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                kind = r.get("event_type")
                if kind not in last:
                    continue
                ep = float(r["epoch"])
                if ep <= last[kind]:
                    raise ValueError(f"{path}: epoch counter goes back ({last[kind]} -> {ep}); "
                                     "the file holds more than one run")
                last[kind] = ep
                if kind == "train_epoch_end":
                    train[ep] = r["train_loss_mean"]
                else:
                    evals[ep] = r
        if set(train) != set(evals):
            raise ValueError(f"{path}: train and eval epochs differ")
        out[st] = [{"epoch": ep,
                    "train_loss": train[ep],
                    "eval_loss": evals[ep]["eval_loss"],
                    "sem_rate": evals[ep]["eval_semantic_equivalent_rate"],
                    "inv_rate": evals[ep]["eval_invalid_rate"],
                    "distance": evals[ep]["eval_semantic_distance"]}
                   for ep in sorted(train)]
    return out


def main():
    args = parse_args()
    data = load_metrics(args.model_dir)
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 5.6), constrained_layout=True)

    for j, st in enumerate(STAGES):
        rows = data[st]
        ep = np.array([r["epoch"] for r in rows])
        tr = np.array([r.get("train_loss", np.nan) for r in rows], float)
        ev = np.array([r.get("eval_loss", np.nan) for r in rows], float)
        sr = np.array([r.get("sem_rate", np.nan) for r in rows], float)
        ir = np.array([r.get("inv_rate", np.nan) for r in rows], float)

        restored = min((r for r in rows if "eval_loss" in r), key=lambda r: r["eval_loss"])
        best_r = max((r for r in rows if "sem_rate" in r), key=lambda r: r["sem_rate"])
        re_ep = restored["epoch"]

        # ---- row 1: cross-entropy ----
        ax = axes[0, j]
        style_axes(ax)
        ax.plot(ep, tr, color=C_TRAIN, lw=1.8, label="train")
        ax.plot(ep, ev, color=C_EVAL, lw=1.8, ls="--", label="eval")
        ax.axvline(re_ep, color=RESTORE, lw=1.0, ls=":", zorder=1)
        ax.plot([re_ep], [restored["eval_loss"]], "o", ms=7, mfc=C_EVAL,
                mec="white", mew=1.5, zorder=5)
        # the legend names the mark; the label adds only its epoch
        label_point(ax, f"ep {re_ep:.0f}", re_ep, restored["eval_loss"], ep.max(), 9, halo=True)
        ax.set_title(f"Stage {j+1}", fontsize=11, color=INK, pad=5)
        if j == 0:
            ax.set_ylabel("cross-entropy (nats)", fontsize=9, color=INK)

        # ---- row 2: equivalence and invalid rate ----
        ax = axes[1, j]
        style_axes(ax)
        ax.plot(ep, sr, color=C_RATE, lw=1.8, ls="--", label="equivalence rate")
        ax.plot(ep, ir, color=C_INV, lw=1.8, ls="-.", label="invalid rate")
        ax.axvline(re_ep, color=RESTORE, lw=1.0, ls=":", zorder=1)
        top = max(np.nanmax(sr), np.nanmax(ir))
        ax.set_ylim(0, top * 1.32)
        # optimum marker, labelled above it with its epoch only
        ax.plot([best_r["epoch"]], [best_r["sem_rate"]], "s", ms=6, mfc="none",
                mec=C_RATE, mew=1.4, zorder=5)
        label_point(ax, f"ep {best_r['epoch']:.0f}", best_r["epoch"],
                    best_r["sem_rate"], ep.max(), 8, halo=True)
        ax.set_xlabel("epoch", fontsize=9, color=INK)
        if j == 0:
            ax.set_ylabel("fraction (unitless)", fontsize=9, color=INK)

    # epochs are whole numbers: never place a fractional tick, and step by 1, 2, 5 or 10
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))

    handles = [
        Line2D([], [], color=C_TRAIN, lw=1.8, label="train cross-entropy"),
        Line2D([], [], color=C_EVAL, lw=1.8, ls="--", label="eval cross-entropy"),
        Line2D([], [], color=C_RATE, lw=1.8, ls="--", label="equivalence rate"),
        Line2D([], [], color=C_INV, lw=1.8, ls="-.", label="invalid rate"),
        Line2D([], [], color=RESTORE, lw=1.0, ls=":", marker="o", mfc=C_EVAL,
               mec="white", mew=1.2, ms=7, label="restored checkpoint"),
        Line2D([], [], color="none", marker="s", mfc="none", mec=C_RATE, mew=1.4,
               ms=6, label="max equivalence rate"),
    ]
    fig.legend(handles=handles, ncol=6, frameon=False, fontsize=8,
               labelcolor=INK_2, loc="lower center", bbox_to_anchor=(0.5, -0.075),
               handletextpad=0.5, columnspacing=1.3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = args.output_dir / "training_curves.pdf"
    png_out = args.output_dir / "training_curves.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {pdf_out}")
    print(f"wrote {png_out}")
    # echo the marked epochs for the caption
    for st in STAGES:
        rows = data[st]
        restored = min((r for r in rows if "eval_loss" in r), key=lambda r: r["eval_loss"])
        best_r = max((r for r in rows if "sem_rate" in r), key=lambda r: r["sem_rate"])
        print(f"  {st}: restored ep{restored['epoch']:.0f} (CE {restored['eval_loss']:.4f}, "
              f"rate {restored['sem_rate']:.4f}, invalid {restored['inv_rate']:.4f}) | "
              f"max r ep{best_r['epoch']:.0f} ({best_r['sem_rate']:.4f}) | "
              f"min invalid after restore {min(r['inv_rate'] for r in rows if r['epoch'] >= restored['epoch']):.4f}")


if __name__ == "__main__":
    main()
