"""Thesis figures: the four figures of the Experiment 2 results.

Reads the tables written by ``analysis.exp2.run_exp2`` (and, for one panel, the per-depth table of
``analysis.exp1.run_exp1``) and draws each figure at the size it is printed (A4, 2 cm margins:
0.7\\linewidth = 4.68 in, \\textwidth = 6.69 in), so the fonts print at their set sizes:

    exp2_miss_terms      every valid miss: the fraction R^2 of the squared distance between target and
                         output that reached the decoder, against the share of the traces on which the
                         two disagree (logarithmic), with a running mean over 100 misses; above each
                         factor of ten of that share, its number of misses and their mean R^2
                         (fig:exp2_miss_terms, 0.7\\linewidth)
    exp2_invalid_terms   the squared distance between the targets and the trivial formulae, before and
                         after reconstruction (fig:exp2_invalid_terms, \\textwidth): (a) every target,
                         the invalid outputs marked, with the invalid outputs and the invalid rate per
                         factor of ten of the distance after; (b) the medians over all targets and over
                         the targets of the invalid outputs, per depth and over all, with the gaps
                         between the two and the factor by which reconstruction widened the gap
    exp2_kept_by_depth   the mean fractions kept, R^2_{phi phi'} and R^2_phi, per target depth
                         (fig:exp2_kept_by_depth, 0.7\\linewidth)
    exp2_regressions     predicted recovery (fig:exp2_regressions, \\textwidth): (a) per target depth,
                         beside the equivalence rates of Experiment 1; (b) against each fraction kept,
                         every target held at or below its own ceiling

Every number on a figure comes from a table. The points and the running mean of exp2_miss_terms and the
points of exp2_invalid_terms (a) come from the feature tables, and the script stops unless those
reproduce the tables' counts, means and medians. Error bars and bands are the tables' 95%
percentile-bootstrap intervals. Numbers are rounded half up on their decimal value, as in the text.

Colour follows the measure. As in Experiment 1, the equivalence rate is violet and the invalid outputs
are yellow (with a dark edge, as yellow alone is faint on white). The fraction kept of a distance
between two formulae (R^2 of a miss and its output, R^2_{phi phi'}) is blue, the fraction kept of the
target's own feature vector (R^2_phi) orange. All targets, and the model's predictions by depth, are
grey.

Usage (from the repository root, as a module)::

    python -m analysis.plotting.exp2_results \
        --tables-dir <artifacts>/analysis/exp2 \
        --exp1-tables-dir <artifacts>/analysis/exp1 \
        --output-dir <artifacts>/analysis/figures/exp2

Outputs: <name>.png and <name>.pdf for each figure in --output-dir.
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.plotting.exp2_results ...")

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from analysis.exp2.run_exp2 import DISTANCE_EDGES, DISTANCE_RANGES, MISS_EDGES, MISS_GROUPS
from analysis.plotting.exp1_results import (BAND_ALPHA, DEPTHS, HEIGHT, WIDTH, depth_axis, legend,
                                            per_depth, save)
from analysis.plotting.style import BLUE, DARK, INK, INK_2, ORANGE, VIOLET, YELLOW, style_axes
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd

TEXTWIDTH = 6.69            # in: A4 with 2 cm margins
RUN = 100                   # misses per running mean (decision log T14)

# colour roles (the measure keeps its colour in every thesis figure)
C_PAIR, C_OWN, C_EQ, C_INV = BLUE, ORANGE, VIOLET, YELLOW
C_ALL = "#8a8a8a"           # all targets, and the model's predictions by depth: neutral, 3.4:1 on white
C_EDGE = "#8c8c8c"          # the edges of the ranges of a distance: structure, not data
ALL_ALPHA = 0.35            # the 4,000 grey points; the invalid ones are drawn opaque on top
HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]
PITCH = 10.5                # pt between the rows of numbers above a panel (7.5 pt text)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--tables-dir", required=True, type=Path,
                   help="Output dir of analysis.exp2.run_exp2 (its tables and features/).")
    p.add_argument("--exp1-tables-dir", required=True, type=Path,
                   help="Output dir of analysis.exp1.run_exp1 (by_depth.csv: the equivalence rates).")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Where the figures are written (e.g. <artifacts>/analysis/figures/exp2).")
    return p.parse_args()


# ---- reading the tables ------------------------------------------------------ #

def row(df: pd.DataFrame, **keys) -> pd.Series:
    """The one row whose columns equal ``keys`` (compared as strings)."""
    mask = np.ones(len(df), bool)
    for col, val in keys.items():
        mask &= df[col].astype(str).to_numpy() == str(val)
    if mask.sum() != 1:
        raise KeyError(f"expected one row for {keys}, found {int(mask.sum())}")
    return df[mask].iloc[0]


def num(x: float, places: int) -> str:
    """``x`` rounded half up on its decimal value, as in the text (0.0525 -> 0.053, not 0.052)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def agree(name: str, ours: float, table: float) -> None:
    if not np.isclose(ours, table, rtol=1e-12, atol=0):
        raise ValueError(f"{name}: {ours!r} from the feature table, {table!r} in the table")


# ---- marks -------------------------------------------------------------------- #

def series(ax, x, rows: pd.DataFrame, color: str, marker: str, ms: float = 5.5, ls: str = "-",
           hollow: bool = False) -> None:
    """Estimates joined by a line, each with its interval as an error bar: ``exp1_results.points``,
    with a choice of line style. Series share the x of their depth (no offset); a ``hollow`` marker,
    drawn last, lets a series that coincides with another show through."""
    est = rows["estimate"].to_numpy(float)
    face, edge = ("none", color) if hollow else (color, "white")
    ax.errorbar(x, est, yerr=[est - rows["ci_lo"].to_numpy(float), rows["ci_hi"].to_numpy(float) - est],
                color=color, lw=1.8, ls=ls, marker=marker, ms=ms, mfc=face, mec=edge, mew=1.2,
                elinewidth=1.1, capsize=2.5, capthick=1.1, zorder=4)


def key(color: str, marker: str, ms: float = 5.5, ls: str = "-", hollow: bool = False) -> Line2D:
    """Legend key for ``series`` (``exp1_results.series_key``, with a choice of line style)."""
    face, edge = ("none", color) if hollow else (color, "white")
    return Line2D([], [], color=color, lw=1.8, ls=ls, marker=marker, ms=ms, mfc=face, mec=edge, mew=1.2)


def log_axis(axis, ticks) -> None:
    """Major ticks at the given powers of ten, as 10^k; no minor ticks."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(LogFormatterMathtext())
    axis.set_minor_locator(NullLocator())


def above(ax, k: int, x: float = 0.0, xcoords: str = "axes"):
    """A transform for text in row ``k`` (0 the lowest) of the numbers above a panel.

    The vertical position is in points above the top of the axes, so the rows keep their spacing
    whatever height the layout gives the panel; x is in data or axes coordinates.
    """
    base = ax.get_xaxis_transform() if xcoords == "data" else ax.transAxes
    return offset_copy(base, fig=ax.figure, y=3 + k * PITCH, units="points"), (x, 1.0)


# ---- figures ------------------------------------------------------------------ #

def miss_terms(misses: pd.DataFrame, groups: pd.DataFrame, out: Path) -> None:
    m = misses.sort_values("share", kind="stable")
    share, r2 = m["share"].to_numpy(float), m["R2"].to_numpy(float)
    group = np.digitize(share, MISS_EDGES)                     # the table's groups, re-formed from the points
    rows = [row(groups, group=g, metric="R2") for g in MISS_GROUPS]
    for j, (g, r) in enumerate(zip(MISS_GROUPS, rows)):
        agree(f"misses {g}", (group == j).sum(), r["n_effective"])
        agree(f"mean R2 {g}", r2[group == j].mean(), r["estimate"])
    agree("misses", share.size, row(groups, group="all", metric="R2")["n_effective"])

    fig, ax = plt.subplots(figsize=(WIDTH, 3.25), constrained_layout=True)
    style_axes(ax)
    pct = 100 * share
    ax.scatter(pct, r2, s=7, color=C_PAIR, alpha=0.32, lw=0, zorder=2)
    # the running mean over RUN misses in order of distance, placed at their geometric mean distance
    run_x = 100 * np.exp(pd.Series(np.log(share)).rolling(RUN, center=True).mean().to_numpy())
    run_y = pd.Series(r2).rolling(RUN, center=True).mean().to_numpy()
    ax.plot(run_x, run_y, color="white", lw=3.8, zorder=3)
    ax.plot(run_x, run_y, color=INK, lw=1.8, zorder=4)

    lo, hi = pct.min() / 1.25, 100.0
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1, 10, 100]))
    ax.set_xticklabels(["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 1.02)                                       # room for the misses at R^2 = 1
    ax.set_yticks(np.linspace(0, 1, 6))
    # the edges of the groups, carried up between the numbers of the groups
    cut = [lo, *(100 * e for e in MISS_EDGES), hi]
    for e in cut[1:-1]:
        ax.plot([e, e], [0, 1], transform=ax.get_xaxis_transform(), color=C_EDGE, lw=1.0, zorder=1.5)
        tr, xy = above(ax, 2, e, "data")                        # on up to the top of the numbers
        ax.annotate("", xy, xytext=(e, 1.0), xycoords=tr, textcoords=ax.get_xaxis_transform(),
                    arrowprops=dict(arrowstyle="-", color=C_EDGE, lw=1.0, shrinkA=0, shrinkB=0))
    for (lo_g, hi_g), r in zip(zip(cut, cut[1:]), rows):
        mid = np.sqrt(lo_g * hi_g)                             # the middle of the group on the log axis
        for k, text, color in ((1, f"$n$ = {int(r['n_effective']):,}", INK_2),
                               (0, f"mean {num(r['estimate'], 3)}", INK)):
            tr, xy = above(ax, k, mid, "data")
            ax.text(*xy, text, transform=tr, ha="center", va="bottom", fontsize=7.5, color=color)
        print(f"  {lo_g:9.5f}% to {hi_g:6.2f}%: n {int(r['n_effective']):4d}, mean R2 {num(r['estimate'], 3)}")
    ax.set_xlabel("share of the traces on which target and output disagree", fontsize=9, color=INK)
    ax.set_ylabel(r"share that reached the decoder, $R^2_{\phi\widehat{\phi}}$", fontsize=9, color=INK)
    # one series: no legend box; the running mean is named in the empty space above its start
    at = np.nanargmin(np.abs(np.log(run_x / 0.02)))            # where it passes 0.02% of the traces
    ax.annotate(f"running mean over\n{RUN} misses", (run_x[at], run_y[at]), xytext=(1.5e-3, 0.25),
                ha="left", va="bottom", fontsize=7.5, color=INK_2, linespacing=1.3,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.7, shrinkA=2, shrinkB=3, relpos=(0.6, 0)))
    save(fig, out, "exp2_miss_terms")


def invalid_terms(t: pd.DataFrame, rates: pd.DataFrame, dist: pd.DataFrame, out: Path) -> None:
    before = t["var"].to_numpy(float)                          # ||f(phi)||^2
    after = (t["R2_phi"] * t["var"]).to_numpy(float)           # ||f~(phi)||^2 = R^2_phi ||f(phi)||^2
    invalid = (t["invalid"] == 1).to_numpy()
    depth = t["depth"].to_numpy()

    # the table's ranges and medians, re-formed from the points
    rng = np.digitize(after, DISTANCE_EDGES)
    ranges = [row(rates, range=name, metric="invalid_rate") for name in DISTANCE_RANGES]
    for j, (name, r) in enumerate(zip(DISTANCE_RANGES, ranges)):
        agree(f"targets {name}", (rng == j).sum(), r["n_effective"])
        agree(f"invalid {name}", invalid[rng == j].sum(), r["invalid_outputs"])
    slices = [*DEPTHS, "all"]
    med = {}
    for s in slices:
        pos = np.ones(depth.size, bool) if s == "all" else depth == s
        for who, mask in (("all", pos), ("invalid", pos & invalid)):
            for when, x in (("before", before), ("after", after)):
                med[s, who, when] = row(dist, slice=s, measure=f"median_{who}_{when}")["estimate"]
                agree(f"median {who} {when} at {s}", np.median(x[mask]), med[s, who, when])

    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.9), width_ratios=[1, 1.2],
                               constrained_layout=True)

    # (a) every target: after against before
    style_axes(a)
    a.scatter(before, after, s=6, color=C_ALL, alpha=ALL_ALPHA, lw=0, zorder=2)
    a.scatter(before[invalid], after[invalid], s=12, color=C_INV, edgecolor=INK, linewidth=0.4, zorder=3)
    a.set_xscale("log")
    a.set_yscale("log")
    x0, y0, top = before.min() / 1.7, after.min() / 1.7, 0.42
    a.set_xlim(x0, top)
    a.set_ylim(y0, top)
    log_axis(a.xaxis, [1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    log_axis(a.yaxis, [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    a.plot([x0, top], [x0, top], color=DARK, lw=1.0, ls=":", zorder=4)
    # named on the line, along it (the angle on the page follows from the axes)
    a.text(2.2e-5, 2.2e-5, "unchanged", fontsize=7.5, color=INK_2, ha="left", va="bottom", rotation=45,
           rotation_mode="anchor", transform_rotates_text=True, path_effects=HALO, zorder=5)
    edges = [y0, *DISTANCE_EDGES, top]
    for e in DISTANCE_EDGES:
        a.axhline(e, color=C_EDGE, lw=1.0, zorder=1.5)
    for (lo_e, hi_e), r in zip(zip(edges, edges[1:]), ranges):
        a.annotate(f"{int(r['invalid_outputs'])} of {int(r['n_effective']):,} ({num(r['estimate'], 3)})",
                   (0, hi_e), xycoords=a.get_yaxis_transform(), xytext=(4, -2), textcoords="offset points",
                   ha="left", va="top", fontsize=7.5, color=INK, path_effects=HALO, zorder=5)
        print(f"  after in [{lo_e:.0e}, {hi_e:.0e}): {int(r['invalid_outputs'])} of {int(r['n_effective'])},"
              f" rate {num(r['estimate'], 3)}")
    a.set_xlabel(r"before reconstruction, $\Vert f(\phi)\Vert^2$", fontsize=9, color=INK)
    a.set_ylabel(r"after reconstruction, $\Vert\tilde f(\phi)\Vert^2$", fontsize=9, color=INK)

    # (b) the medians before and after, over all targets and over those of the invalid outputs
    style_axes(b)
    b.grid(False, axis="x")
    xs = dict(zip(slices, [2, 3, 4, 5, 6.45]))
    for s in slices:
        for who, dx, face, edge in (("all", -0.17, C_ALL, C_ALL), ("invalid", 0.17, C_INV, INK)):
            x, y_b, y_a = xs[s] + dx, med[s, who, "before"], med[s, who, "after"]
            b.plot([x, x], [y_b, y_a], color=edge, lw=1.8, zorder=3, solid_capstyle="butt")
            b.plot(x, y_b, "o", ms=6, mfc="white", mec=edge, mew=1.2, zorder=4)
            b.plot(x, y_a, "o", ms=6, mfc=face, mec=edge, mew=1.2 if who == "all" else 0.8, zorder=4)
    b.set_yscale("log")
    b.set_ylim(0.0045, 0.3)
    log_axis(b.yaxis, [1e-2, 1e-1])
    b.set_xticks(list(xs.values()), [str(s) for s in slices])
    b.set_xlim(1.5, 6.95)
    b.set_xlabel("target depth", fontsize=9, color=INK)
    b.set_ylabel("median squared distance", fontsize=9, color=INK)

    # the numbers above (b): counts and rates (context), then the gaps and the factor (the findings)
    rows_b = (("invalid outputs", INK_2), ("invalid rate", INK_2), ("gap before", INK), ("gap after", INK),
              ("factor", INK))
    for k, (label, _) in enumerate(reversed(rows_b)):
        tr, xy = above(b, k, -0.035)
        b.text(*xy, label, transform=tr, ha="right", va="bottom", fontsize=7.5, color=INK_2).set_in_layout(False)
    for s in slices:
        d = {m: row(dist, slice=s, measure=m) for m in ("gap_before", "gap_after", "factor")}
        n_inv, n = int(d["factor"]["n_invalid"]), int(d["factor"]["n_targets"])
        texts = (f"{n_inv:,}", num(n_inv / n, 3), f"{num(d['gap_before']['estimate'], 1)}×",
                 f"{num(d['gap_after']['estimate'], 1)}×", f"(×{num(d['factor']['estimate'], 2)})")
        for k, (text, (_, color)) in enumerate(zip(reversed(texts), reversed(rows_b))):
            tr, xy = above(b, k, xs[s], "data")
            b.text(*xy, text, transform=tr, ha="center", va="bottom", fontsize=7.5, color=color)
        print(f"  {s}: {n_inv} of {n} invalid ({num(n_inv / n, 3)}); gap {num(d['gap_before']['estimate'], 1)}"
              f" -> {num(d['gap_after']['estimate'], 1)}, factor {num(d['factor']['estimate'], 2)}")
    for ax, letter in ((a, "(a)"), (b, "(b)")):
        tr, xy = above(ax, len(rows_b), 0.0)
        ax.text(*xy, letter, transform=tr, ha="left", va="bottom", fontsize=9, color=INK)

    point = lambda face, edge, mew=1.2: Line2D([], [], marker="o", ls="", ms=6, mfc=face, mec=edge, mew=mew)
    fig.legend([point(C_ALL, C_ALL), point(C_INV, INK, 0.8), point("white", INK), point(INK, INK)],
               ["all targets", "invalid output", "median before reconstruction", "median after reconstruction"],
               loc="outside lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK_2,
               handletextpad=0.3, columnspacing=1.4)
    fig.canvas.draw()
    # the numbers above (b) must not touch (the diagonal's label needs no check: R^2_phi <= 1 puts every
    # target on or below the diagonal, and the label sits above it)
    renderer = fig.canvas.get_renderer()
    heads = [x.get_window_extent(renderer) for x in b.texts]
    clash = [(i, j) for i in range(len(heads)) for j in range(i + 1, len(heads)) if heads[i].overlaps(heads[j])]
    if clash:
        pairs = [(b.texts[i].get_text(), b.texts[j].get_text()) for i, j in clash]
        raise ValueError(f"overlapping numbers above (b): {pairs}")
    save(fig, out, "exp2_invalid_terms")


def kept_by_depth(keeps: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), constrained_layout=True)
    style_axes(ax)
    x = np.array(DEPTHS, float)
    for metric, color, marker, ms in (("nearest_R2", C_PAIR, "o", 5.5), ("R2_phi", C_OWN, "s", 5)):
        rows = pd.DataFrame([row(keeps, target_depth=d, metric=metric) for d in DEPTHS])
        series(ax, x, rows, color, marker, ms=ms)
        print(f"  {metric}: " + ", ".join(num(v, 3) for v in rows["estimate"]))
    depth_axis(ax)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("mean fraction kept", fontsize=9, color=INK)
    legend(ax, [key(C_PAIR, "o"), key(C_OWN, "s", 5)],
           [r"$R^2_{\phi\phi'}$: distance to the nearest training formula",
            r"$R^2_\phi$: the target's feature vector"], loc="lower left")
    save(fig, out, "exp2_kept_by_depth")


def regressions(readings: pd.DataFrame, exp1_bd: pd.DataFrame, out: Path) -> None:
    pred = readings[readings["reading"] == "predicted_recovery"]
    by_depth = pd.DataFrame([row(pred, model="depth", quantity="depth", at=d) for d in DEPTHS])
    fr = pred[pred["model"] == "fractions"]
    grid = fr[(fr["quantity"] == "r2_pair") & fr["at"].str.startswith("grid_")].sort_values("value")
    deciles = pd.DataFrame([row(fr, quantity="r2_phi", at=f"decile_{k}") for k in range(1, 11)])

    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.0), sharey=True, width_ratios=[1, 1.3],
                               constrained_layout=True)
    # (a) by depth: the observed equivalence rates and the predicted recovery
    style_axes(a)
    x = np.array(DEPTHS, float)
    # the predictions nearly coincide with the rates: open squares, drawn last, keep both visible
    series(a, x, per_depth(exp1_bd, "greedy", "semantic_equivalent_rate"), C_EQ, "o")
    series(a, x, by_depth, C_ALL, "s", ms=5.5, ls="--", hollow=True)
    depth_axis(a)
    a.set_ylim(0, 1.0)
    a.set_ylabel("share of targets recovered", fontsize=9, color=INK)
    legend(a, [key(C_EQ, "o"), key(C_ALL, "s", 5.5, "--", hollow=True)],
           ["equivalence rate\n(Experiment 1)", "predicted recovery"], loc="upper right")

    # (b) against the fractions kept, each in the form the search chose
    style_axes(b)
    b.fill_between(grid["value"], grid["ci_lo"], grid["ci_hi"], color=C_PAIR, alpha=BAND_ALPHA, lw=0, zorder=1)
    b.plot(grid["value"], grid["estimate"], color=C_PAIR, lw=1.8, zorder=3)
    series(b, deciles["value"].to_numpy(float), deciles, C_OWN, "s", ms=5)
    b.set_xlim(-0.02, 1.02)
    b.set_xticks(np.linspace(0, 1, 6))
    b.set_xlabel(r"fraction kept, at most each target's ceiling $\kappa_D$", fontsize=9, color=INK)
    b.legend([Line2D([], [], color=C_PAIR, lw=1.8), key(C_OWN, "s", 5)],
             [r"$R^2_{\phi\phi'}$: distance to the nearest training formula",
              r"$R^2_\phi$: the target's feature vector"],
             title="predicted recovery against", title_fontsize=8, alignment="left", loc="upper left",
             frameon=False, fontsize=8, labelcolor=INK_2, handlelength=2.4).get_title().set_color(INK_2)
    for ax, letter in ((a, "(a)"), (b, "(b)")):
        ax.set_title(letter, loc="left", fontsize=9, color=INK, pad=4)
    print("  by depth: " + ", ".join(num(v, 3) for v in by_depth["estimate"]))
    print(f"  R2_pair over [{num(grid['value'].min(), 3)}, {num(grid['value'].max(), 3)}]: "
          f"{num(grid['estimate'].iloc[0], 3)} .. {num(grid['estimate'].iloc[-1], 3)}")
    print("  R2_phi deciles: " + ", ".join(num(v, 3) for v in deciles["estimate"]))
    save(fig, out, "exp2_regressions")


def main() -> None:
    args = parse_args()
    tables = args.tables_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("exp2_miss_terms")
    miss_terms(pd.read_csv(tables / "features" / "misses.csv"), pd.read_csv(tables / "miss_groups.csv"),
               args.output_dir)
    print("exp2_invalid_terms")
    invalid_terms(pd.read_csv(tables / "features" / "targets.csv"), pd.read_csv(tables / "invalid_rates.csv"),
                  pd.read_csv(tables / "invalid_distances.csv"), args.output_dir)
    print("exp2_kept_by_depth")
    kept_by_depth(pd.read_csv(tables / "keeps_by_depth.csv"), args.output_dir)
    print("exp2_regressions")
    regressions(pd.read_csv(tables / "regression_readings.csv"), pd.read_csv(args.exp1_tables_dir / "by_depth.csv"),
                args.output_dir)


if __name__ == "__main__":
    main()
