"""Experiment 2: logistic regressions of recovery on what the representation keeps.

Two models over all targets; the outcome is greedy recovery (an invalid output is a failure to recover).
Both describe a target by four quantities: the squared length ||f(phi)||^2 of its feature vector, the
fraction R^2_phi of it that is kept, the squared distance ||d||^2 to its nearest training formula, and the
fraction R^2_{phi phi'} of that distance that is kept.

    depth model      depth (one indicator per depth, no intercept) and the four quantities. No operator
                     presence: depth fixes which operator profiles can occur (a formula of depth 2 holds at
                     most three operators), so a depth contrast at equal operators would ask for formulae
                     that do not exist.
    fractions model  the depth model with operator presence added. Both curves are read from it.

Functional form. One quantity at a time, in the fractions model, with the other three by deciles: the
quantity enters linearly, then quadratically, then by deciles, the first form that the likelihood-ratio
test against its own deciles does not reject at 5%. The depth model uses the same forms. The transforms
(standardisation, decile edges) are fitted once on all targets and held fixed.

Readings, on the probability scale, averaged over the targets (g-computation):
    depth model      the predicted recovery at every depth (drawn), the gap between the shallowest and the
                     deepest depth, and the observed gap minus the predicted one.
    fractions model  R^2_phi at its decile midpoints (drawn), the step from the first to the second decile
                     and from the ninth to the tenth; R^2_{phi phi'} on a grid over its observed range
                     (drawn, as a smooth curve where it does not enter by deciles) and its rise from its 1st
                     to its 99th percentile.
A curve point sets every target's fraction to one value, but never above the target's own ceiling
kappa_D, i.e. to min(value, ceiling); a fraction entered by deciles falls into its decile after the cap.
The share of targets held at their ceiling at every curve point is written out for the discussion.

Inference: percentile bootstrap over targets, resampled within depths (Sec. "Statistical conventions");
both models are refitted in every resample, with every target's quantities and the transforms held fixed.
Separation and non-convergence are counted per model. The decisions are in misc/analysis_decisions.md
(T20, T21, T23, T24).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit

from analysis.common.bootstrap import ALPHA, percentile_ci, replicate
from analysis.common.formulas import OPERATOR_NAMES

COVARIATES = ("var", "r2_phi", "d2", "r2_pair")
COLUMNS = {"var": "var", "r2_phi": "R2_phi", "d2": "nearest_d2", "r2_pair": "nearest_R2"}
CEILINGS = {"r2_phi": "kappa_phi", "r2_pair": "nearest_kappa"}            # the ceiling of each fraction
MODELS = {"depth": False, "fractions": True}                              # model -> operator presence

FORMS = ("linear", "quadratic", "deciles")                                # simplest first
SPEC_ALPHA = 0.05
DECILE_MIDPOINTS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
GRID_POINTS = 60                                                          # smooth curves: over the observed range
RISE_Q = (0.01, 0.99)                                                     # the rise of R^2_{phi phi'} (T24)

Key = tuple[str, str, str, str]                                           # (model, reading, quantity, at)


# --------------------------------------------------------------------------- #
# Data and design
# --------------------------------------------------------------------------- #

@dataclass
class Data:
    y: np.ndarray
    depth: np.ndarray
    ops: np.ndarray
    cov: dict[str, np.ndarray]
    ceil: dict[str, np.ndarray]
    depths: tuple[int, ...]           # depth cells present in the data
    op_names: tuple[str, ...]         # operators that vary across targets (others cannot be estimated)

    @classmethod
    def from_targets(cls, df: pd.DataFrame) -> "Data":
        present = [o for o in OPERATOR_NAMES if 0 < df[f"op_{o}"].sum() < len(df)]
        return cls(y=df["recovered"].to_numpy(np.float64),
                   depth=df["depth"].to_numpy(np.int64),
                   ops=df[[f"op_{o}" for o in present]].to_numpy(np.float64),
                   depths=tuple(int(d) for d in sorted(df["depth"].unique())),
                   op_names=tuple(present),
                   cov={c: df[col].to_numpy(np.float64) for c, col in COLUMNS.items()},
                   ceil={c: df[col].to_numpy(np.float64) for c, col in CEILINGS.items()})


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


def fitted_transforms(data: Data, forms: dict[str, str]) -> dict[str, Transform]:
    return {c: Transform.fit(data.cov[c], forms[c]) for c in COVARIATES}


def design(data: Data, use_ops: bool, transforms: dict, *, depth: int | None = None,
           fraction: tuple[str, float] | None = None) -> np.ndarray:
    """Design matrix for all targets; optionally every target set to one depth, or one fraction set to a
    value, capped at each target's own ceiling."""
    n = data.y.size
    dep = data.depth if depth is None else np.full(n, depth)
    cols = [(dep == d).astype(np.float64)[:, None] for d in data.depths]
    if use_ops:
        cols.append(data.ops)
    for c in COVARIATES:
        x = data.cov[c]
        if fraction is not None and fraction[0] == c:
            x = np.minimum(fraction[1], data.ceil[c])          # never above the target's own ceiling (T20)
        cols.append(transforms[c].columns(x)[0])
    return np.hstack(cols)


# --------------------------------------------------------------------------- #
# Fitting and the form search
# --------------------------------------------------------------------------- #

def fit_glm(y: np.ndarray, X: np.ndarray):
    """Logistic GLM; returns (result or None, flagged), flagged on separation or non-convergence."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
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


def spec_search(data: Data) -> tuple[pd.DataFrame, dict[str, str]]:
    """Every quantity's form, chosen in the fractions model; returns (the tests, the forms)."""
    use_ops = MODELS["fractions"]

    def fit(forms: dict[str, str]) -> tuple[float, int]:
        X = design(data, use_ops, fitted_transforms(data, forms))
        res, _ = fit_glm(data.y, X)
        if res is None:
            raise RuntimeError(f"form search: the fit with forms {forms} failed")
        return float(res.llf), X.shape[1]

    reference = {c: "deciles" for c in COVARIATES}
    llf_ref, k_ref = fit(reference)
    rows, chosen = [], {}
    for c in COVARIATES:
        chosen[c] = "deciles"
        for form in FORMS[:-1]:
            llf, k = fit({**reference, c: form})
            lr, df, p = lr_test(llf, k, llf_ref, k_ref)
            rows.append({"quantity": c, "form": form, "against": "deciles", "params": k,
                         "params_against": k_ref, "lr": lr, "df": df, "p": p})
            if chosen[c] == "deciles" and p >= SPEC_ALPHA:     # the first form not rejected
                chosen[c] = form
    table = pd.DataFrame(rows)
    table["chosen"] = [chosen[q] == f for q, f in zip(table["quantity"], table["form"])]
    return table, chosen


# --------------------------------------------------------------------------- #
# Models, curve points and readings (g-computation)
# --------------------------------------------------------------------------- #

@dataclass
class Model:
    use_ops: bool
    X: np.ndarray
    points: dict[tuple[str, str], np.ndarray]     # (quantity, at) -> design with that value set


@dataclass
class Setup:
    """Everything that stays fixed over the resamples."""
    data: Data
    models: dict[str, Model]
    values: dict[tuple[str, str], float]          # (quantity, at) -> the depth or fraction it sets
    lo: int                                       # the shallowest and the deepest depth
    hi: int


def curve_points(data: Data, forms: dict[str, str]) -> dict[tuple[str, str], float]:
    """The values every curve is read at: R^2_phi at its decile midpoints; R^2_{phi phi'} at its 1st and
    99th percentile; and each fraction that is not entered by deciles on a grid over its observed range."""
    pts: dict[tuple[str, str], float] = {}
    for k, q in enumerate(DECILE_MIDPOINTS, start=1):
        pts[("r2_phi", f"decile_{k}")] = float(np.quantile(data.cov["r2_phi"], q))
    for q in RISE_Q:
        pts[("r2_pair", f"p{round(100 * q):02d}")] = float(np.quantile(data.cov["r2_pair"], q))
    for c in CEILINGS:
        if forms[c] == "deciles":
            if c != "r2_phi":
                for k, q in enumerate(DECILE_MIDPOINTS, start=1):
                    pts[(c, f"decile_{k}")] = float(np.quantile(data.cov[c], q))
        else:
            for i, v in enumerate(np.linspace(data.cov[c].min(), data.cov[c].max(), GRID_POINTS)):
                pts[(c, f"grid_{i:02d}")] = float(v)
    return pts


def build(data: Data, forms: dict[str, str]) -> Setup:
    transforms = fitted_transforms(data, forms)
    values = curve_points(data, forms)
    models = {}
    for name, use_ops in MODELS.items():
        if name == "depth":
            points = {("depth", str(d)): design(data, use_ops, transforms, depth=d) for d in data.depths}
        else:
            points = {key: design(data, use_ops, transforms, fraction=(key[0], v)) for key, v in values.items()}
        models[name] = Model(use_ops, design(data, use_ops, transforms), points)
    values.update({("depth", str(d)): float(d) for d in data.depths})
    return Setup(data, models, values, data.depths[0], data.depths[-1])


def readings(name: str, model: Model, setup: Setup, beta: np.ndarray, w: np.ndarray, rows: np.ndarray) -> dict[Key, float]:
    """The readings of one fitted model, averaged over the resampled targets (weights w)."""
    p = {key: float(w @ expit(M @ beta)) for key, M in model.points.items()}
    out: dict[Key, float] = {(name, "predicted_recovery", q, at): v for (q, at), v in p.items()}
    if name == "depth":
        lo, hi = setup.lo, setup.hi
        gap = p[("depth", str(lo))] - p[("depth", str(hi))]
        y, dep = setup.data.y[rows], setup.data.depth[rows]
        observed = y[dep == lo].mean() - y[dep == hi].mean() if (dep == lo).any() and (dep == hi).any() else np.nan
        out[(name, "gap", "depth", f"{lo}_minus_{hi}")] = gap
        out[(name, "observed_minus_predicted_gap", "depth", f"{lo}_minus_{hi}")] = observed - gap
    else:
        out[(name, "step", "r2_phi", "decile_2_minus_decile_1")] = p[("r2_phi", "decile_2")] - p[("r2_phi", "decile_1")]
        out[(name, "step", "r2_phi", "decile_10_minus_decile_9")] = p[("r2_phi", "decile_10")] - p[("r2_phi", "decile_9")]
        out[(name, "rise", "r2_pair", "p99_minus_p01")] = p[("r2_pair", "p99")] - p[("r2_pair", "p01")]
    return out


def all_values(setup: Setup, rows: np.ndarray) -> dict[Key, float]:
    """Every bootstrapped number for one resample (rows); missing where a fit failed."""
    n = setup.data.y.size
    w = np.bincount(rows, minlength=n).astype(np.float64) / rows.size
    y = setup.data.y[rows]
    vals: dict[Key, float] = {}
    for name, model in setup.models.items():
        res, flagged = fit_glm(y, model.X[rows])
        vals[(name, "flag", "", "")] = float(flagged)
        if res is not None:
            vals.update(readings(name, model, setup, np.asarray(res.params), w, rows))
    return vals


def estimate(setup: Setup, idx: np.ndarray, *, workers: int) -> pd.DataFrame:
    """Point value and percentile interval of every number."""
    point = all_values(setup, np.arange(setup.data.y.size))
    keys = list(point)

    def statistic(rows: np.ndarray) -> np.ndarray:
        vals = all_values(setup, rows)
        return np.array([vals.get(key, np.nan) for key in keys], dtype=np.float64)

    reps = replicate(statistic, idx, workers=workers)
    lo, hi = percentile_ci(reps)
    failed = np.isnan(reps).sum(axis=0)
    lo = np.where(failed > ALPHA / 2 * idx.shape[0], np.nan, lo)      # no interval if the tail is undefined
    hi = np.where(failed > ALPHA / 2 * idx.shape[0], np.nan, hi)
    table = pd.DataFrame(keys, columns=["model", "reading", "quantity", "at"])
    table["value"] = [setup.values.get((q, a), np.nan) for q, a in zip(table["quantity"], table["at"])]
    table["estimate"], table["ci_lo"], table["ci_hi"] = [point[key] for key in keys], lo, hi
    table["failed_resamples"] = failed
    table["resample_mean"] = np.nanmean(reps, axis=0)
    return table


def ceiling_shares(setup: Setup) -> pd.DataFrame:
    """Per curve point of a fraction: the share of targets held at their own ceiling (for the discussion)."""
    rows = [{"quantity": q, "at": at, "value": v, "held_at_ceiling": float(np.mean(setup.data.ceil[q] < v))}
            for (q, at), v in setup.values.items() if q in CEILINGS]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run(targets: pd.DataFrame, idx: np.ndarray, *, workers: int) -> dict[str, pd.DataFrame | dict]:
    """All regression tables; ``idx`` holds the depth-stratified resamples of the targets (rows)."""
    data = Data.from_targets(targets)
    spec_table, forms = spec_search(data)
    setup = build(data, forms)
    table = estimate(setup, idx, workers=workers)
    is_flag = table["reading"] == "flag"
    flags = table[is_flag].reset_index(drop=True)
    return {
        "forms": forms,
        "spec_search": spec_table,
        "readings": table[~is_flag].drop(columns="resample_mean").reset_index(drop=True),
        "separation": pd.DataFrame({
            "model": flags["model"], "flagged_in_point_fit": flags["estimate"] == 1.0,
            "flagged_resamples": (flags["resample_mean"] * idx.shape[0]).round().astype(int),
            "resamples": idx.shape[0]}),
        "ceiling": ceiling_shares(setup),
    }
