"""Experiment 2: logistic regressions of recovery on what the representation keeps.

The ladder, with depth as cell means (one indicator per depth, no intercept) and
operators as presence indicators:

    M0  depth
    M1  M0 + operator presence
    M2  M1 + Var(phi)
    M3  M2 + R^2_phi
    M4  M3 + ||d||^2 + R^2_{phi phi'} of the nearest training behaviour phi'

Outcome: greedy recovery, for every target. An invalid output is a failure to recover:
it is one of the ways in which poor retention leads to failure, and every covariate is a
property of the target and of its neighbour, so none is missing.

Syntax is adjusted for and not read. The decoder never sees it, but it drives both how
much of a target is kept and how hard its behaviour is to write. The one reading of
depth is the gap between the shallowest and the deepest targets. Its change from M1 to M4
has two parts, told apart by M4 without the two retentions: deeper targets may truly lie
closer to other formulae (Var and ||d||^2, which do not depend on the anchors), and the
embedding may keep less of what separates them (the retentions). What remains at M4 is the
decoder's side.

Functional form. Each quantity enters linearly, then quadratically, then as decile
indicators: the simplest form that the likelihood-ratio test against the deciles does not
reject at 5%. The form is chosen at the rung where the quantity is read (Var at M2,
R^2_phi at M3, the two neighbour quantities jointly at M4), with the earlier quantities
at their chosen forms. The whole search is written out.

Readings are on the probability scale, by g-computation over the targets: curves at the
decile midpoints, the shift of a quantity from its 25th to its 75th percentile (for both
retentions together as well), and the top against the ninth tenth of R^2_phi at M3 and at
M4. The last is also given for the shallowest depth and the deeper ones separately,
through one added term for shallow targets in the top tenth.

Inference. HC1 standard errors with the point fits; every interval is a percentile
bootstrap interval over targets, resampled within depths like every overall figure of the
thesis (Sec. "Statistical conventions"), with each target's quantities, the transforms
and the decile edges held fixed. Separation and non-convergence are counted per fit.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit

from analysis.common.bootstrap import percentile_ci, replicate
from analysis.common.formulas import OPERATOR_NAMES

COVARIATES = ("var", "r2_phi", "d2", "r2_pair")
RETENTIONS = ("r2_phi", "r2_pair")
RUNGS = {"M0": (False, ()), "M1": (True, ()), "M2": (True, ("var",)),
         "M3": (True, ("var", "r2_phi")), "M4": (True, COVARIATES)}
# M4 without the two retentions: how close the target lies to other formulae, but not how much
# of that is kept. It splits the change of the depth gap from M1 to M4 into those two parts.
CLOSENESS = "M4_without_retentions"
MODELS = {**RUNGS, CLOSENESS: (True, ("var", "d2"))}
READ_AT = {"M2": ("var",), "M3": ("r2_phi",), "M4": ("d2", "r2_pair")}    # where each form is chosen
CURVES = {"M2": ("var",), "M3": ("r2_phi",), "M4": ("r2_phi", "d2", "r2_pair")}
DEPTH_GAP_RUNGS = ("M1", CLOSENESS, "M4")

FORMS = ("linear", "quadratic", "deciles")                                # simplest first
SPEC_ALPHA = 0.05
CURVE_Q = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)    # decile midpoints
SHIFT_Q = (0.25, 0.75)
NINTH_Q, TOP_Q = 0.85, 0.95

# Stated before the first fit on the nearest training behaviours. The readings of
# R^2_phi are exploratory: they were seen in the run of 2026-11-18.
PREDICTIONS = (
    ("P1", ("M4", "shift_p25_p75", "r2_pair", ""), +1,
     "a better-kept difference from the nearest training behaviour raises recovery"),
)

Key = tuple[str, str, str, str]           # (rung, reading, quantity, at)


# --------------------------------------------------------------------------- #
# Data and design
# --------------------------------------------------------------------------- #

@dataclass
class Data:
    y: np.ndarray
    invalid: np.ndarray
    depth: np.ndarray
    ops: np.ndarray
    cov: dict[str, np.ndarray]
    depths: tuple[int, ...]           # depth cells present in the data
    op_names: tuple[str, ...]         # operators that vary across targets (others cannot be estimated)

    @classmethod
    def from_targets(cls, df: pd.DataFrame, k: int) -> "Data":
        """The k nearest behaviours enter through their mean ||d||^2 and their pooled retention."""
        present = [o for o in OPERATOR_NAMES if 0 < df[f"op_{o}"].sum() < len(df)]
        return cls(y=df["recovered"].to_numpy(np.float64),
                   invalid=df["invalid"].to_numpy(bool),
                   depth=df["depth"].to_numpy(np.int64),
                   ops=df[[f"op_{o}" for o in present]].to_numpy(np.float64),
                   depths=tuple(int(d) for d in sorted(df["depth"].unique())),
                   op_names=tuple(present),
                   cov={"var": df["var"].to_numpy(np.float64),
                        "r2_phi": df["R2_phi"].to_numpy(np.float64),
                        "d2": df[f"mean_d2_k{k}"].to_numpy(np.float64),
                        "r2_pair": df[f"pooled_R2_k{k}"].to_numpy(np.float64)})


@dataclass(frozen=True)
class Transform:
    form: str
    mean: float = 0.0
    sd: float = 1.0
    edges: tuple = ()

    @classmethod
    def fit(cls, x: np.ndarray, form: str) -> "Transform":
        if form == "deciles":
            return cls(form, edges=tuple(np.unique(np.quantile(x, np.linspace(0.0, 1.0, 11)[1:-1]))))
        return cls(form, float(np.mean(x)), float(np.std(x)) or 1.0)

    def columns(self, x: np.ndarray) -> tuple[np.ndarray, list[str]]:
        x = np.asarray(x, dtype=np.float64)
        if self.form == "deciles":
            bins = np.searchsorted(np.asarray(self.edges), x, side="left")   # right-closed bins
            nb = len(self.edges) + 1
            return (np.column_stack([(bins == b).astype(np.float64) for b in range(1, nb)]),
                    [f"bin{b}" for b in range(1, nb)])
        z = (x - self.mean) / self.sd
        if self.form == "linear":
            return z[:, None], ["z"]
        return np.column_stack([z, z ** 2]), ["z", "z^2"]


def design(data: Data, spec: tuple, transforms: dict, *, depth: int | None = None,
           cov: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Design matrix for all targets, optionally with the depth or some covariates set."""
    use_ops, covs = spec
    n = data.y.size
    dep = data.depth if depth is None else np.full(n, depth)
    cols = [(dep == d).astype(np.float64)[:, None] for d in data.depths]
    names = [f"depth_{d}" for d in data.depths]
    if use_ops:
        cols.append(data.ops)
        names += [f"op_{o}" for o in data.op_names]
    for c in covs:
        x = data.cov[c] if cov is None or c not in cov else np.full(n, float(cov[c]))
        block, bnames = transforms[c].columns(x)
        cols.append(block)
        names += [f"{c}:{b}" for b in bnames]
    return np.hstack(cols), names


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #

def fit_glm(y: np.ndarray, X: np.ndarray, *, cov_type: str | None = None):
    """Logistic GLM; returns (result or None, flagged), flagged on separation or non-convergence."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = sm.GLM(y, X, family=sm.families.Binomial())
            res = model.fit(cov_type=cov_type) if cov_type else model.fit()
        except Exception:                                     # noqa: BLE001 -- counted, not raised
            return None, True
    kinds = {type(w.message).__name__ for w in caught}
    params = np.asarray(res.params)
    flagged = (not bool(getattr(res, "converged", True))
               or bool(kinds & {"PerfectSeparationWarning", "ConvergenceWarning"})
               or not np.all(np.isfinite(params))
               or float(np.max(np.abs(X @ params))) > 30.0)
    return res, flagged


def lr_test(llf_small: float, k_small: int, llf_big: float, k_big: int) -> tuple[float, int, float]:
    lr = 2.0 * (llf_big - llf_small)
    df = k_big - k_small
    return lr, df, float(stats.chi2.sf(lr, df)) if df > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Functional forms
# --------------------------------------------------------------------------- #

def spec_search(data: Data) -> tuple[pd.DataFrame, dict[str, str]]:
    """Choose every quantity's form at the rung where it is read; returns (search table, forms)."""
    rows: list[dict] = []
    chosen: dict[str, str] = {}
    for rung, new in READ_AT.items():
        grid = {}
        for cell in itertools.product(FORMS, repeat=len(new)):
            forms = {**chosen, **dict(zip(new, cell))}
            transforms = {c: Transform.fit(data.cov[c], f) for c, f in forms.items()}
            X, _ = design(data, RUNGS[rung], transforms)
            res, _ = fit_glm(data.y, X)
            if res is None:
                raise RuntimeError(f"specification search: the fit of {rung} with forms {forms} failed")
            grid[cell] = float(res.llf), X.shape[1], float(res.aic)
        full = ("deciles",) * len(new)
        llf_ref, k_ref, _ = grid[full]
        admissible = []
        for cell, (llf, k, aic) in grid.items():
            lr, df, p = lr_test(llf, k, llf_ref, k_ref)
            if cell == full or p >= SPEC_ALPHA:
                admissible.append((k, aic, cell))
            rows.append({"rung": rung, "forms": ",".join(f"{c}={f}" for c, f in zip(new, cell)),
                         "reference": "deciles", "params": k, "lr": lr, "df": df, "p": p, "aic": aic})
        best = min(admissible)[2]                              # fewest parameters, then the lowest AIC
        chosen.update(zip(new, best))
        label = ",".join(f"{c}={f}" for c, f in zip(new, best))
        for row in rows:
            if row["rung"] == rung:
                row["selected"] = row["forms"] == label
    return pd.DataFrame(rows), chosen


# --------------------------------------------------------------------------- #
# Models and readings (g-computation)
# --------------------------------------------------------------------------- #

@dataclass
class Model:
    """One fitted design and the designs its readings set the targets to."""
    X: np.ndarray
    names: list[str]
    scenarios: dict[tuple, np.ndarray]


@dataclass
class Ladder:
    """Everything that stays fixed over the resamples."""
    data: Data
    models: dict[str, Model]
    groups: dict[str, np.ndarray]     # the shallowest depth and the deeper ones


def depth_groups(data: Data) -> dict[str, np.ndarray]:
    first, *rest = data.depths
    groups = {f"depth_{first}": data.depth == first}
    if rest:
        groups["depth_" + "_".join(map(str, rest))] = data.depth != first
    return groups


def build_ladder(data: Data, transforms: dict) -> Ladder:
    q = {c: (lambda p, x=data.cov[c]: float(np.quantile(x, p))) for c in COVARIATES}
    models: dict[str, Model] = {}
    for rung, spec in MODELS.items():
        X, names = design(data, spec, transforms)
        sc: dict[tuple, np.ndarray] = {}
        if rung in DEPTH_GAP_RUNGS:
            for d in (data.depths[0], data.depths[-1]):
                sc[("depth", d)] = design(data, spec, transforms, depth=d)[0]
        for c in CURVES.get(rung, ()):
            for p in sorted({*CURVE_Q, *SHIFT_Q}):
                sc[(c, p)] = design(data, spec, transforms, cov={c: q[c](p)})[0]
        if set(RETENTIONS) <= set(spec[1]):
            for p in SHIFT_Q:
                sc[("both", p)] = design(data, spec, transforms, cov={c: q[c](p) for c in RETENTIONS})[0]
        models[rung] = Model(X, names, sc)

    # M3 and M4 with one more term, for targets of the shallowest depth in the top tenth of R^2_phi
    groups = depth_groups(data)
    shallow = groups[f"depth_{data.depths[0]}"].astype(np.float64)
    top = (data.cov["r2_phi"] > q["r2_phi"](0.9)).astype(np.float64)
    for rung in ("M3", "M4"):
        base = models[rung]
        models[f"{rung}_split"] = Model(
            np.column_stack([base.X, top * shallow]), base.names + ["r2_phi:top_tenth_shallowest"],
            {("r2_phi", NINTH_Q): np.column_stack([base.scenarios[("r2_phi", NINTH_Q)], 0.0 * shallow]),
             ("r2_phi", TOP_Q): np.column_stack([base.scenarios[("r2_phi", TOP_Q)], shallow])})
    return Ladder(data, models, groups)


def readings(name: str, model: Model, ladder: Ladder, beta: np.ndarray, rows: np.ndarray) -> dict[Key, float]:
    """The readings of one fitted model, averaged over the resampled targets."""
    def mean_p(key: tuple, mask: np.ndarray | None = None) -> float:
        use = rows if mask is None else rows[mask[rows]]
        return float(expit(model.scenarios[key][use] @ beta).mean()) if use.size else float("nan")

    if name.endswith("_split"):
        rung = name.removesuffix("_split")
        return {(rung, "top_minus_ninth_tenth", "r2_phi", g):
                mean_p(("r2_phi", TOP_Q), mask) - mean_p(("r2_phi", NINTH_Q), mask)
                for g, mask in ladder.groups.items()}
    out: dict[Key, float] = {}
    if name in DEPTH_GAP_RUNGS:
        lo, hi = ladder.data.depths[0], ladder.data.depths[-1]
        out[(name, "depth_gap", "depth", f"{lo}_minus_{hi}")] = mean_p(("depth", lo)) - mean_p(("depth", hi))
    for c in CURVES.get(name, ()):
        for p in CURVE_Q:
            out[(name, "curve", c, f"{p:.2f}")] = mean_p((c, p))
        out[(name, "shift_p25_p75", c, "")] = mean_p((c, SHIFT_Q[1])) - mean_p((c, SHIFT_Q[0]))
    if ("both", SHIFT_Q[0]) in model.scenarios:
        out[(name, "shift_p25_p75", "both_retentions", "")] = (mean_p(("both", SHIFT_Q[1]))
                                                              - mean_p(("both", SHIFT_Q[0])))
    if "r2_phi" in CURVES.get(name, ()):
        out[(name, "top_minus_ninth_tenth", "r2_phi", "all")] = (out[(name, "curve", "r2_phi", f"{TOP_Q:.2f}")]
                                                                 - out[(name, "curve", "r2_phi", f"{NINTH_Q:.2f}")])
    return out


# a reading at the second rung minus the same reading at the first
CHANGES = (("M1", "M4", "depth_gap"), ("M1", CLOSENESS, "depth_gap"), (CLOSENESS, "M4", "depth_gap"),
           ("M3", "M4", "top_minus_ninth_tenth"))


def all_values(ladder: Ladder, rows: np.ndarray) -> dict[Key, float]:
    """Every bootstrapped number for one resample (rows), keyed; missing where a fit failed."""
    vals: dict[Key, float] = {}
    y = ladder.data.y[rows]
    for name, model in ladder.models.items():
        res, flagged = fit_glm(y, model.X[rows])
        vals[(name, "flag", "", "")] = float(flagged)
        if res is None:
            continue
        beta = np.asarray(res.params)
        if not name.endswith("_split"):
            vals.update({(name, "coefficient", nm, ""): float(b) for nm, b in zip(model.names, beta)})
        vals.update(readings(name, model, ladder, beta, rows))
    for first, second, reading in CHANGES:
        for (rung, rd, c, at) in [key for key in vals if key[0] == second and key[1] == reading]:
            if (first, rd, c, at) in vals:
                vals[(f"{second}_minus_{first}", rd, c, at)] = vals[(rung, rd, c, at)] - vals[(first, rd, c, at)]
    return vals


def estimate(ladder: Ladder, idx: np.ndarray, *, workers: int, drop: np.ndarray | None = None) -> pd.DataFrame:
    """Point value and interval of every number; ``drop`` marks targets left out of every (re)sample."""
    def kept(rows: np.ndarray) -> np.ndarray:
        return rows if drop is None else rows[~drop[rows]]

    point = all_values(ladder, kept(np.arange(ladder.data.y.size)))
    keys = list(point)

    def statistic(rows: np.ndarray) -> np.ndarray:
        vals = all_values(ladder, kept(rows))
        return np.array([vals.get(key, np.nan) for key in keys], dtype=np.float64)

    reps = replicate(statistic, idx, workers=workers)
    lo, hi = percentile_ci(reps)
    table = pd.DataFrame(keys, columns=["rung", "reading", "quantity", "at"])
    table["estimate"], table["ci_lo"], table["ci_hi"] = [point[key] for key in keys], lo, hi
    table["failed_resamples"] = np.isnan(reps).sum(axis=0)
    table["resample_mean"] = np.nanmean(reps, axis=0)
    return table


# --------------------------------------------------------------------------- #
# Checks of the specification
# --------------------------------------------------------------------------- #

def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Concordance: P(a recovered target scores above a failed one)."""
    ranks = stats.rankdata(p)
    n1 = float(y.sum())
    n0 = float(y.size - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def adequacy(ladder: Ladder) -> pd.DataFrame:
    """Per rung: concordance, Pregibon's link test, and the largest influence of one target."""
    rows: list[dict] = []
    for rung in MODELS:
        model = ladder.models[rung]
        res, _ = fit_glm(ladder.data.y, model.X)
        eta = model.X @ np.asarray(res.params)
        link, _ = fit_glm(ladder.data.y, np.column_stack([np.ones_like(eta), eta, eta ** 2]))
        rows.append({"statistic": f"auc_{rung}", "value": auc(ladder.data.y, eta)})
        rows.append({"statistic": f"link_test_z_eta2_{rung}", "value": float(link.params[2] / link.bse[2])})
        dfb = np.abs(np.asarray(res.get_influence().dfbetas)).max(axis=0)
        rows += [{"statistic": f"max_abs_dfbeta_{rung}_{nm}", "value": float(v)}
                 for nm, v in zip(model.names, dfb)]
    return pd.DataFrame(rows)


def occupancy(data: Data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How the targets fill the decile cross-tabs of every pair of covariates."""
    bins = {}
    for c in COVARIATES:
        edges = np.asarray(Transform.fit(data.cov[c], "deciles").edges)
        bins[c] = np.searchsorted(edges, data.cov[c], side="left"), len(edges) + 1
    cells, summary = [], []
    for a, b in itertools.combinations(COVARIATES, 2):
        (ba, na), (bb, nb) = bins[a], bins[b]
        counts = np.zeros((na, nb), dtype=np.int64)
        np.add.at(counts, (ba, bb), 1)
        cells += [{"rows": a, "cols": b, "row_decile": i, "col_decile": j, "targets": int(counts[i, j])}
                  for i in range(na) for j in range(nb)]
        summary.append({"rows": a, "cols": b, "spearman": float(stats.spearmanr(data.cov[a], data.cov[b]).statistic),
                        "cells": na * nb, "empty_cells": int((counts == 0).sum()),
                        "cells_below_10": int((counts < 10).sum())})
    return pd.DataFrame(cells), pd.DataFrame(summary)


def design_sparsity(ladder: Ladder) -> pd.DataFrame:
    """Recovered and failed targets per binary design column of M4 (separation risk)."""
    model, y = ladder.models["M4"], ladder.data.y
    rows = []
    for j, nm in enumerate(model.names):
        col = model.X[:, j]
        if not np.all(np.isin(col, (0.0, 1.0))):
            continue
        on = col == 1.0
        rows.append({"column": nm, "targets": int(on.sum()), "recovered": int(y[on].sum()),
                     "failed": int((1 - y[on]).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run(targets: pd.DataFrame, idx: np.ndarray, *, k: int, check_ks: list[int],
        workers: int) -> dict[str, pd.DataFrame | dict]:
    """All regression tables; ``idx`` holds the depth-stratified resamples of the targets (rows)."""
    data = Data.from_targets(targets, k)
    spec_table, forms = spec_search(data)

    def ladder_for(d: Data) -> Ladder:
        return build_ladder(d, {c: Transform.fit(d.cov[c], forms[c]) for c in COVARIATES})

    ladder = ladder_for(data)
    table = estimate(ladder, idx, workers=workers)
    is_coef, is_flag = table["reading"] == "coefficient", table["reading"] == "flag"

    coef = table[is_coef].rename(columns={"quantity": "term"}).reset_index(drop=True)
    se, flagged = {}, {}
    for rung in MODELS:
        res, flagged[rung] = fit_glm(data.y, ladder.models[rung].X, cov_type="HC1")
        if res is None:
            raise RuntimeError(f"the point fit of {rung} failed")
        se.update({(rung, nm): float(s) for nm, s in zip(ladder.models[rung].names, np.asarray(res.bse))})
    coef["se_hc1"] = [se[key] for key in zip(coef["rung"], coef["term"])]
    coef["flagged_in_point_fit"] = coef["rung"].map(flagged)

    read = table[~is_coef & ~is_flag].reset_index(drop=True)
    by_key = read.set_index(["rung", "reading", "quantity", "at"])
    pred_rows = []
    for pid, key, sign, text in PREDICTIONS:
        row = by_key.loc[key]
        verdict = ("supported" if (sign > 0 and row["ci_lo"] > 0) or (sign < 0 and row["ci_hi"] < 0)
                   else "contradicted" if (sign > 0 and row["ci_hi"] < 0) or (sign < 0 and row["ci_lo"] > 0)
                   else "inconclusive")
        pred_rows.append({"prediction": pid, "statement": text, "reading": "/".join(filter(None, key)),
                          "expected_sign": sign, "estimate": row["estimate"], "ci_lo": row["ci_lo"],
                          "ci_hi": row["ci_hi"], "verdict": verdict})

    # The same readings, curves aside, under two variations: more neighbours, and the invalid
    # outputs left out. The forms, and for the second the deciles, are those of the main fit.
    variants = [(f"neighbours_k{c}", ladder_for(Data.from_targets(targets, c)), None) for c in check_ks]
    variants.append(("invalid_outputs_left_out", ladder, data.invalid))
    check_tables = []
    for label, lad, drop in variants:
        t = estimate(lad, idx, workers=workers, drop=drop)
        t = t[~t["reading"].isin(["coefficient", "flag", "curve"])].drop(columns="resample_mean")
        if drop is None:                                   # the neighbours enter at M4 only
            t = t[t["rung"].str.startswith("M4")]
        check_tables.append(t.assign(variant=label))

    separation = table[is_flag].reset_index(drop=True)
    occ_cells, occ_summary = occupancy(data)
    return {
        "forms": forms,
        "spec_search": spec_table,
        "coefficients": coef[["rung", "term", "estimate", "se_hc1", "ci_lo", "ci_hi", "flagged_in_point_fit"]],
        "readings": read.drop(columns="resample_mean"),
        "predictions": pd.DataFrame(pred_rows),
        "checks": pd.concat(check_tables, ignore_index=True)[
            ["variant", "rung", "reading", "quantity", "at", "estimate", "ci_lo", "ci_hi", "failed_resamples"]],
        "adequacy": adequacy(ladder),
        "occupancy_cells": occ_cells,
        "occupancy_summary": occ_summary,
        "separation": pd.DataFrame({
            "rung": separation["rung"], "flagged_in_point_fit": separation["estimate"] == 1.0,
            "flagged_resamples": (separation["resample_mean"] * idx.shape[0]).round().astype(int),
            "resamples": idx.shape[0]}),
        "design_sparsity": design_sparsity(ladder),
    }
