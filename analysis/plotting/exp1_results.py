"""Thesis figures: the five figures of the Experiment 1 results.

Reads the tables written by ``analysis.exp1.run_exp1`` and draws each figure at
the size it is printed (0.7\\linewidth: 4.68 in of the 6.69 in text width), so
the fonts print at their set sizes:

    exp1_equivalence_by_depth  greedy equivalence rate and sampling pass@5 per
                               target depth; their values over all targets as
                               dashed lines with bands
    exp1_pass_at_k             pass@k over all targets for k = 1..5; the greedy
                               equivalence rate over all targets as a dashed
                               line with a band
    exp1_greedy_draws_mosaic   the 4,000 targets by greedy recovery (columns) and
                               recovery by at least one of the five draws (cells)
    exp1_invalid_by_depth      greedy invalid rate per target depth; its value
                               over all targets as a dashed line with a band
    exp1_valid_miss_distance   mean semantic distance of the greedy valid misses
                               per target depth and over all of them (bars, n above)

Error bars and bands are the tables' 95% percentile-bootstrap intervals. Colour
follows the measure across the thesis figures: the equivalence rate is violet
and the invalid rate yellow, as in fig:training_curves; the sampling pass is
orange; the valid misses are blue.

Usage (from the repository root, as a module)::

    python -m analysis.plotting.exp1_results \
        --tables-dir <artifacts>/analysis/exp1 \
        --output-dir <artifacts>/analysis/figures/exp1

Outputs: <name>.png and <name>.pdf for each figure in --output-dir.
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.plotting.exp1_results ...")

import argparse
from pathlib import Path

from analysis.plotting.style import BLUE, DARK, INK, INK_2, ORANGE, VIOLET, YELLOW, style_axes
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

WIDTH = 0.7 * 6.69          # in: 0.7\linewidth of the A4 text width (2 cm margins)
HEIGHT = 2.9
DEPTHS = [2, 3, 4, 5]

# colour roles (the measure keeps its colour in every thesis figure)
C_EQ, C_DRAWS, C_INV, C_MISS = VIOLET, ORANGE, YELLOW, BLUE
C_NONE = "#dcdcdc"          # "no draw recovered": the de-emphasised rest, not a series
BAND_ALPHA = 0.16


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--tables-dir", required=True, type=Path,
                   help="Output dir of analysis.exp1.run_exp1 (overall.csv, by_depth.csv, contingency.csv).")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Where the figures are written (e.g. <artifacts>/analysis/figures/exp1).")
    return p.parse_args()


# ---- reading the tables ------------------------------------------------------ #

def pick(df: pd.DataFrame, pass_name: str, metric: str, depth: int | str = "all") -> pd.Series:
    """The one row of (pass, metric, target_depth)."""
    r = df[(df["pass"] == pass_name) & (df["metric"] == metric)
           & (df["target_depth"].astype(str) == str(depth))]
    if len(r) != 1:
        raise KeyError(f"expected one row for {pass_name}/{metric}/{depth}, found {len(r)}")
    return r.iloc[0]


def per_depth(df: pd.DataFrame, pass_name: str, metric: str) -> pd.DataFrame:
    return pd.DataFrame([pick(df, pass_name, metric, d) for d in DEPTHS])


# ---- marks -------------------------------------------------------------------- #

def points(ax, x, rows: pd.DataFrame, color: str, marker: str, ms: float = 5.5) -> None:
    """Estimates joined by a line, each with its interval as an error bar."""
    est = rows["estimate"].to_numpy()
    ax.errorbar(x, est, yerr=[est - rows["ci_lo"].to_numpy(), rows["ci_hi"].to_numpy() - est],
                color=color, lw=1.8, marker=marker, ms=ms, mfc=color, mec="white", mew=1.2,
                elinewidth=1.1, capsize=2.5, capthick=1.1, zorder=4)


def overall(ax, row: pd.Series, color: str) -> None:
    """A value over all targets: a dashed line across the axis, its interval as a band."""
    ax.axhline(row["estimate"], color=color, lw=1.3, ls="--", zorder=2)
    ax.axhspan(row["ci_lo"], row["ci_hi"], color=color, alpha=BAND_ALPHA, lw=0, zorder=1)


def overall_key(color: str):
    """Legend key for ``overall``: the dashed line on its band."""
    return (Patch(facecolor=color, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=color, lw=1.3, ls="--"))


def series_key(color: str, marker: str, ms: float = 5.5) -> Line2D:
    return Line2D([], [], color=color, lw=1.8, marker=marker, ms=ms, mfc=color, mec="white", mew=1.2)


def legend(ax, handles, labels, **kw) -> None:
    ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1)}, frameon=False,
              fontsize=8, labelcolor=INK_2, handlelength=2.4, **kw)


def depth_axis(ax) -> None:
    ax.set_xticks(DEPTHS)
    ax.set_xlim(1.65, 5.35)
    ax.set_xlabel("target depth", fontsize=9, color=INK)


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


# ---- figures ------------------------------------------------------------------ #

def equivalence_by_depth(ov, bd, out) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), constrained_layout=True)
    style_axes(ax)
    overall(ax, pick(ov, "greedy", "semantic_equivalent_rate"), C_EQ)
    overall(ax, pick(ov, "sampling", "pass_at_5"), C_DRAWS)
    x = np.array(DEPTHS, float)
    # both series at the depth itself: an offset would shift the joining lines against each other
    points(ax, x, per_depth(bd, "greedy", "semantic_equivalent_rate"), C_EQ, "o")
    points(ax, x, per_depth(bd, "sampling", "pass_at_5"), C_DRAWS, "s", ms=5)
    depth_axis(ax)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("share of targets recovered", fontsize=9, color=INK)
    legend(ax, [series_key(C_EQ, "o"), series_key(C_DRAWS, "s", 5), overall_key(INK_2)],
           ["greedy pass: equivalence rate", "sampling pass: pass@5", "over all targets"],
           loc="upper right")
    save(fig, out, "exp1_equivalence_by_depth")


def pass_at_k(ov, out) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), constrained_layout=True)
    style_axes(ax)
    overall(ax, pick(ov, "greedy", "semantic_equivalent_rate"), C_EQ)
    ks = np.arange(1, 6)
    points(ax, ks, pd.DataFrame([pick(ov, "sampling", f"pass_at_{k}") for k in ks]), C_DRAWS, "s", ms=5)
    ax.set_xticks(ks)
    ax.set_xlim(0.65, 5.35)
    ax.set_ylim(0.25, 0.50)
    ax.set_xlabel("number of draws $k$", fontsize=9, color=INK)
    ax.set_ylabel("share of targets recovered", fontsize=9, color=INK)
    legend(ax, [series_key(C_DRAWS, "s", 5), overall_key(C_EQ)],
           ["sampling pass: pass@$k$", "greedy pass: equivalence rate"], loc="lower right")
    save(fig, out, "exp1_pass_at_k")


def greedy_draws_mosaic(ct, out) -> None:
    n = {(bool(r.greedy_recovered), bool(r.any_draw_recovered)): int(r.n_targets) for r in ct.itertuples()}
    total = sum(n.values())
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), constrained_layout=True)
    x0 = 0.0
    for greedy in (True, False):
        col = n[(greedy, True)] + n[(greedy, False)]
        w = col / total
        y0 = 0.0
        for draws in (True, False):          # recovered by a draw at the bottom of both columns
            h = n[(greedy, draws)] / col
            # the white edge is the surface gap between touching cells
            ax.add_patch(Rectangle((x0, y0), w, h, facecolor=C_DRAWS if draws else C_NONE,
                                   edgecolor="white", lw=1.6))
            ax.text(x0 + w / 2, y0 + h / 2, f"{n[(greedy, draws)]:,}", ha="center", va="center",
                    fontsize=8.5, fontweight="semibold", color="white" if draws else INK)
            y0 += h
        ax.text(x0 + w / 2, -0.035, f"greedy output {'recovered' if greedy else 'missed'}\n{col:,} targets",
                ha="center", va="top", fontsize=8, color=INK, linespacing=1.4)
        x0 += w
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.legend([Patch(facecolor=C_DRAWS), Patch(facecolor=C_NONE)],
               ["at least one of the five draws recovered", "none of the five draws recovered"],
               loc="outside upper center", ncol=2, frameon=False,
               fontsize=8, labelcolor=INK_2, handlelength=1.2, columnspacing=1.6)
    save(fig, out, "exp1_greedy_draws_mosaic")


def invalid_by_depth(ov, bd, out) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), constrained_layout=True)
    style_axes(ax)
    row = pick(ov, "greedy", "invalid_rate")
    overall(ax, row, C_INV)
    points(ax, np.array(DEPTHS, float), per_depth(bd, "greedy", "invalid_rate"), C_INV, "o")
    # one series: no legend box; the dashed line is named where it ends
    ax.annotate("over all targets", (5.35, row["ci_hi"]), xytext=(-2, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=INK_2)
    depth_axis(ax)
    ax.set_ylim(0, 0.15)
    ax.set_ylabel("share of targets with an invalid output", fontsize=9, color=INK)
    save(fig, out, "exp1_invalid_by_depth")


def valid_miss_distance(ov, bd, out) -> None:
    rows = pd.concat([per_depth(bd, "greedy", "valid_miss_distance"),
                      pick(ov, "greedy", "valid_miss_distance").to_frame().T], ignore_index=True)
    x = np.array([0, 1, 2, 3, 4.75])         # the bar over all valid misses set apart
    est = rows["estimate"].to_numpy(float)
    lo, hi = rows["ci_lo"].to_numpy(float), rows["ci_hi"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), constrained_layout=True)
    style_axes(ax)
    ax.grid(False, axis="x")
    ax.bar(x, est, width=0.55, color=C_MISS, zorder=3)
    ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt="none", ecolor=DARK, elinewidth=1.1,
                capsize=3, capthick=1.1, zorder=4)
    for xi, top, n_eff in zip(x, hi, rows["n_effective"].astype(int)):
        ax.annotate(f"$n$ = {n_eff:,}", (xi, top), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, color=INK_2)
    ax.set_xticks(x, ["2", "3", "4", "5", "all"])
    ax.set_xlim(-0.6, 5.35)
    ax.set_ylim(0, hi.max() * 1.22)
    ax.set_xlabel("target depth", fontsize=9, color=INK)
    ax.set_ylabel("mean semantic distance", fontsize=9, color=INK)
    save(fig, out, "exp1_valid_miss_distance")


def main() -> None:
    args = parse_args()
    ov = pd.read_csv(args.tables_dir / "overall.csv")
    bd = pd.read_csv(args.tables_dir / "by_depth.csv")
    ct = pd.read_csv(args.tables_dir / "contingency.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    equivalence_by_depth(ov, bd, args.output_dir)
    pass_at_k(ov, args.output_dir)
    greedy_draws_mosaic(ct, args.output_dir)
    invalid_by_depth(ov, bd, args.output_dir)
    valid_miss_distance(ov, bd, args.output_dir)


if __name__ == "__main__":
    main()
