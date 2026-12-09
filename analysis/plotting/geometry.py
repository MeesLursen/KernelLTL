"""Thesis figures: the two figures of the geometry analysis (sec:kernel_geometry).

Reads the outputs of ``analysis.geometry.run_geometry`` and draws each figure at
the size it is printed (A4, 2 cm margins: \\textwidth = 6.69 in), so the fonts
print at their set sizes:

    geom_spectrum   the absolute eigenvalues of the anchor covariance W in
                    decreasing order, on a logarithmic axis: the r nonzero
                    eigenvalues and the two at rounding level
                    (fig:geom_spectrum, 0.7\\linewidth)
    geom_leverage   histograms of the trace leverages relative to the even share
                    r/N, counts on a logarithmic axis: all traces (left) and the
                    traces of the two sampling processes, overlaid (right)
                    (fig:geom_leverage, \\textwidth)

Inputs: spectrum.csv (eigenvalues with a ``retained`` flag), fixed/leverage.npy
(the raw leverages, which sum to r) and fixed/trace_process.npy (codes into
``kernel_geometry.PROCESS_NAMES``: 0 the first, i.i.d. process; 1 the second,
Markov process; 2 and 3 the two constant baseline traces, which belong to
neither process and appear only among all traces).

Usage (from the repository root, as a module)::

    python -m analysis.plotting.geometry \
        --geometry-dir <artifacts>/analysis/geometry \
        --output-dir <artifacts>/analysis/figures/geometry

Outputs: geom_spectrum and geom_leverage, as .png and .pdf, in --output-dir.
"""

from __future__ import annotations

import sys

if not __package__:
    sys.exit("Run this as a module from the repository root:  python -m analysis.plotting.geometry ...")

import argparse
from pathlib import Path

from analysis.plotting.style import BLUE, DARK, INK, INK_2, ORANGE, VIOLET, label_point, style_axes
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np
import pandas as pd

TEXTWIDTH = 6.69            # in: A4 with 2 cm margins
FIRST, SECOND = 0, 1        # codes of the two sampling processes in trace_process.npy

# colour roles: one series per panel takes slot 1; the overlaid processes take the
# pair that stays furthest apart (checked with the dataviz validator, all pairs)
C_ONE, C_FIRST, C_SECOND, REFERENCE = BLUE, VIOLET, ORANGE, DARK
WASH = 0.13


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--geometry-dir", required=True, type=Path,
                   help="Output dir of analysis.geometry.run_geometry (spectrum.csv, fixed/).")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Where the figures are written (e.g. <artifacts>/analysis/figures/geometry).")
    return p.parse_args()


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


def spectrum(geo: Path, out: Path) -> int:
    """The spectrum figure; returns the rank r (the number of retained eigenvalues)."""
    sp = pd.read_csv(geo / "spectrum.csv")
    mu = np.sort(np.abs(sp["eigenvalue"].to_numpy()))[::-1]
    r = int(sp["retained"].sum())
    # the retained eigenvalues are exactly the r largest in absolute value
    if not np.array_equal(mu[:r], np.sort(np.abs(sp.loc[sp["retained"], "eigenvalue"].to_numpy()))[::-1]):
        raise ValueError("the retained eigenvalues are not the r largest in absolute value")
    k = np.arange(1, mu.size + 1)

    fig, ax = plt.subplots(figsize=(0.7 * TEXTWIDTH, 2.9), constrained_layout=True)
    style_axes(ax)
    ax.set_yscale("log")
    ax.plot(k[:r], mu[:r], color=C_ONE, lw=1.8, zorder=3)
    ax.plot(k[r:], mu[r:], "o", ms=5.5, color=C_ONE, mec="white", mew=1.2, zorder=4)
    # no thousands separator: the section writes r and M as 1022 and 1024
    ax.annotate(f"{r} nonzero eigenvalues", (k[r // 3], mu[r // 3]), xytext=(4, 6),
                textcoords="offset points", fontsize=7.5, color=INK_2, ha="left", va="bottom")
    ax.annotate(f"{mu.size - r} at rounding level", (k[r], mu[r]), xytext=(-8, 0),
                textcoords="offset points", fontsize=7.5, color=INK_2, ha="right", va="center")
    ax.set_ylim(1e-17, 1e2)
    ax.yaxis.set_major_locator(FixedLocator([1e-16, 1e-12, 1e-8, 1e-4, 1e0]))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([1, 256, 512, 768, mu.size])
    ax.set_xlim(-20, mu.size + 25)
    ax.set_xlabel("eigenvalues in decreasing order of absolute value", fontsize=9, color=INK)
    ax.set_ylabel(r"absolute eigenvalue $|\mu|$", fontsize=9, color=INK)
    save(fig, out, "geom_spectrum")
    print(f"  r = {r}; nonzero {mu[r - 1]:.3g} .. {mu[0]:.4g}; at rounding level {mu[r:]}")
    return r


def histogram(ax, values: np.ndarray, edges: np.ndarray, color: str) -> None:
    """Counts per bin as a step outline over a light wash of the same hue."""
    counts, _ = np.histogram(values, bins=edges)
    ax.stairs(counts, edges, color=color, lw=1.5, zorder=3)
    ax.stairs(counts, edges, fill=True, color=color, alpha=WASH, lw=0, zorder=2, baseline=0.5)


def leverage(geo: Path, out: Path, r: int) -> None:
    lev = np.load(geo / "fixed" / "leverage.npy")
    proc = np.load(geo / "fixed" / "trace_process.npy")
    n = lev.size
    if abs(lev.sum() - r) > 1e-6 * r:          # the trace of a rank-r projection is r
        raise ValueError(f"leverages sum to {lev.sum()}, not r = {r}")
    rel = lev / (r / n)
    edges = np.arange(0.60, 1.90 + 1e-9, 0.01)
    if rel.min() < edges[0] or rel.max() > edges[-1]:
        raise ValueError(f"relative leverages [{rel.min()}, {rel.max()}] outside the bins")
    first, second = rel[proc == FIRST], rel[proc == SECOND]

    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.75), sharex=True, sharey=True,
                                      constrained_layout=True)
    histogram(left, rel, edges, C_ONE)
    histogram(right, first, edges, C_FIRST)
    histogram(right, second, edges, C_SECOND)
    for ax, title in ((left, f"all {n:,} traces"), (right, "the two processes")):
        style_axes(ax)
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axvline(1.0, color=REFERENCE, lw=1.0, ls=":", zorder=4)
        ax.set_title(title, fontsize=9, color=INK, pad=4)
    left.set_ylim(0.7, 1e5)
    left.set_xlim(edges[0], edges[-1])
    label_point(left, "even share", 1.0, 6e4, edges[-1], -2, halo=True)
    left.set_ylabel("number of traces", fontsize=9, color=INK)
    fig.supxlabel(r"leverage relative to the even share, $\ell_i\,/\,\frac{r}{N}$", fontsize=9, color=INK)
    right.legend([Line2D([], [], color=C_FIRST, lw=1.5), Line2D([], [], color=C_SECOND, lw=1.5)],
                 [f"first process ({first.size:,})", f"second process ({second.size:,})"],
                 loc="upper right", frameon=False, fontsize=8, labelcolor=INK_2, handlelength=1.8)
    save(fig, out, "geom_leverage")
    for name, x in (("all", rel), ("first", first), ("second", second)):
        print(f"  {name:6s} n {x.size:6d} min {x.min():.3f} max {x.max():.3f} mean {x.mean():.3f}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    r = spectrum(args.geometry_dir, args.output_dir)
    leverage(args.geometry_dir, args.output_dir, r)


if __name__ == "__main__":
    main()
