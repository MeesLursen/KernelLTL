"""Experiment 2: logistic regressions of recovery on what the representation keeps.

Two sets of models, both with depth as cell means (one indicator per depth, no intercept).

The ladder reads the two retentions. Operator presence is in it from M1 on, so that the
syntax is adjusted for; it is never read:

    M0  depth
    M1  M0 + operator presence
    M2  M1 + Var(phi)
    M3  M2 + R^2_phi
    M4  M3 + ||d||^2 + R^2_{phi phi'} of the nearest training behaviour phi'

M0 and M1 carry no reading and are not fitted; M2 is fitted only where the form of Var(phi)
is chosen.

The depth refit reads the fall of recovery with depth. It leaves operator presence out:
depth fixes which operator profiles can occur (a formula of depth 2 holds at most three
operators), so a depth contrast at equal operators would ask for formulae that do not
exist. Its three models are depth alone, depth with closeness (Var(phi) and ||d||^2), and
depth with closeness and the two retentions. What each step takes away from the gap between
the shallowest and the deepest targets splits that gap into closeness, retention, and what
remains for the decoder.

Outcome: greedy recovery, for every target; an invalid output is a failure to recover.

Functional form. Each quantity enters linearly, then quadratically, then as decile
indicators: the simplest form that the likelihood-ratio test against the deciles does not
reject at 5%. The form is chosen on the ladder, at the rung where the quantity is read
(Var(phi) at M2, R^2_phi at M3, the two neighbour quantities jointly at M4), with the earlier
quantities at their chosen forms. The refit uses the same forms. The whole search is written
out.

Readings, on the probability scale by g-computation over the targets: the curve of R^2_phi at
the decile midpoints at M3 and at M4, with its top tenth against its ninth (over all targets,
and for the shallowest and the deeper ones apart); the curve of R^2_{phi phi'} at M4 with its
rise from the 25th to the 75th percentile; and the predicted recovery at every depth in each
model of the refit, with the steps of the gap. Each curve point sets every target to one
value; the targets whose ceiling lies below that value are counted.

Inference: every interval is a percentile bootstrap interval over targets, resampled within
depths like every overall figure of the thesis (Sec. "Statistical conventions"), with each
target's quantities, the transforms and the decile edges held fixed. Separation and
non-convergence are counted per fit.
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
COLUMNS = {"var": "var", "r2_phi": "R2_phi", "d2": "nearest_d2", "r2_pair": "nearest_R2"}
CEILINGS = {"r2_phi": "kappa_phi", "r2_pair": "nearest_kappa"}            # the ceiling of each retention

# (operator presence, quantities) per model
LADDER = {"M2": (True, ("var",)), "M3": (True, ("var", "r2_phi")), "M4": (True, COVARIATES)}
REFIT = {"refit_depth": (False, ()), "refit_closeness": (False, ("var", "d2")),
         "refit_retention": (False, COVARIATES)}
READ_AT = {"M2": ("var",), "M3": ("r2_phi",), "M4": ("d2", "r2_pair")}  # where each form is chosen
CURVES = {"M3": ("r2_phi",), "M4": ("r2_phi", "r2_pair")}
# (name, first, second): the step is the gap in the first model minus the gap in the second
DEPTH_STEPS = (("closeness_step", "refit_depth", "refit_closeness"),
               ("retention_step", "refit_closeness", "refit_retention"))

FORMS = ("linear", "quadratic", "deciles")                                # simplest first
SPEC_ALPHA = 0.05
CURVE_Q = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)    # decile midpoints
RISE_Q = (0.25, 0.75)                                                     # two of the curve points
NINTH_Q, TOP_Q = 0.85, 0.95

Key = tuple[str, str, str, str]           # (model, reading, quantity, at)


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

    def lowest_reachable(self, value: float) -> float:
        """The value a target's quantity must exceed to stand where ``value`` puts it.

        For decile indicators that is the lower edge of the decile holding ``value`` (the
        deciles are right-closed); for a linear or quadratic form it is the value itself,
        approached from below.
        """
        if self.form != "deciles":
            return np.nextafter(value, -np.inf)
        b = int(np.searchsorted(np.asarray(self.edges), value, side="left"))
        return self.edges[b - 1] if b > 0 else -np.inf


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
            X, _ = design(data, LADDER[rung], transforms)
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
    gap_at: str                       # label of the gap between the shallowest and the deepest depth


def depth_groups(data: Data) -> dict[str, np.ndarray]:
    first, *rest = data.depths
    groups = {f"depth_{first}": data.depth == first}
    if rest:
        groups["depth_" + "_".join(map(str, rest))] = data.depth != first
    return groups


def build_ladder(data: Data, transforms: dict) -> Ladder:
    q = {c: (lambda p, x=data.cov[c]: float(np.quantile(x, p))) for c in COVARIATES}
    models: dict[str, Model] = {}
    for rung, spec in LADDER.items():
        if rung not in CURVES:                                 # M2 serves only the form search
            continue
        X, names = design(data, spec, transforms)
        sc = {(c, p): design(data, spec, transforms, cov={c: q[c](p)})[0] for c in CURVES[rung] for p in CURVE_Q}
        models[rung] = Model(X, names, sc)
    for name, spec in REFIT.items():
        X, names = design(data, spec, transforms)
        models[name] = Model(X, names, {("depth", d): design(data, spec, transforms, depth=d)[0]
                                        for d in data.depths})

    # M3 and M4 with one more term, for targets of the shallowest depth in the top tenth of R^2_phi
    groups = depth_groups(data)
    shallow = groups[f"depth_{data.depths[0]}"].astype(np.float64)
    top = (data.cov["r2_phi"] > q["r2_phi"](0.9)).astype(np.float64)
    for rung in CURVES:
        base = models[rung]
        models[f"{rung}_split"] = Model(
            np.column_stack([base.X, top * shallow]), base.names + ["r2_phi:top_tenth_shallowest"],
            {("r2_phi", NINTH_Q): np.column_stack([base.scenarios[("r2_phi", NINTH_Q)], 0.0 * shallow]),
             ("r2_phi", TOP_Q): np.column_stack([base.scenarios[("r2_phi", TOP_Q)], shallow])})
    return Ladder(data, models, groups, f"{data.depths[0]}_minus_{data.depths[-1]}")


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
    if name in REFIT:
        for d in ladder.data.depths:
            out[(name, "depth_curve", "depth", str(d))] = mean_p(("depth", d))
        lo, hi = ladder.data.depths[0], ladder.data.depths[-1]
        out[(name, "depth_gap", "depth", ladder.gap_at)] = (out[(name, "depth_curve", "depth", str(lo))]
                                                            - out[(name, "depth_curve", "depth", str(hi))])
    for c in CURVES.get(name, ()):
        for p in CURVE_Q:
            out[(name, "curve", c, f"{p:.2f}")] = mean_p((c, p))
    if "r2_pair" in CURVES.get(name, ()):
        out[(name, "rise_p25_p75", "r2_pair", "")] = (out[(name, "curve", "r2_pair", f"{RISE_Q[1]:.2f}")]
                                                     - out[(name, "curve", "r2_pair", f"{RISE_Q[0]:.2f}")])
    if "r2_phi" in CURVES.get(name, ()):
        out[(name, "top_minus_ninth_tenth", "r2_phi", "all")] = (out[(name, "curve", "r2_phi", f"{TOP_Q:.2f}")]
                                                                 - out[(name, "curve", "r2_phi", f"{NINTH_Q:.2f}")])
    return out


def all_values(ladder: Ladder, rows: np.ndarray) -> dict[Key, float]:
    """Every bootstrapped number for one resample (rows), keyed; missing where a fit failed."""
    vals: dict[Key, float] = {}
    y = ladder.data.y[rows]
    for name, model in ladder.models.items():
        res, flagged = fit_glm(y, model.X[rows])
        vals[(name, "flag", "", "")] = float(flagged)
        if res is not None:
            vals.update(readings(name, model, ladder, np.asarray(res.params), rows))
    for (rung, rd, c, at) in [key for key in vals if key[0] == "M4" and key[1] == "top_minus_ninth_tenth"]:
        if ("M3", rd, c, at) in vals:                          # how the drop changes once the neighbour enters
            vals[("M4_minus_M3", rd, c, at)] = vals[(rung, rd, c, at)] - vals[("M3", rd, c, at)]
    for step, first, second in DEPTH_STEPS:
        a, b = (vals.get((m, "depth_gap", "depth", ladder.gap_at)) for m in (first, second))
        if a is not None and b is not None:
            vals[(step, "depth_gap", "depth", ladder.gap_at)] = a - b
    return vals


def estimate(ladder: Ladder, idx: np.ndarray, *, workers: int) -> pd.DataFrame:
    """Point value and interval of every number."""
    point = all_values(ladder, np.arange(ladder.data.y.size))
    keys = list(point)

    def statistic(rows: np.ndarray) -> np.ndarray:
        vals = all_values(ladder, rows)
        return np.array([vals.get(key, np.nan) for key in keys], dtype=np.float64)

    reps = replicate(statistic, idx, workers=workers)
    lo, hi = percentile_ci(reps)
    table = pd.DataFrame(keys, columns=["model", "reading", "quantity", "at"])
    table["estimate"], table["ci_lo"], table["ci_hi"] = [point[key] for key in keys], lo, hi
    table["failed_resamples"] = np.isnan(reps).sum(axis=0)
    table["resample_mean"] = np.nanmean(reps, axis=0)
    return table


def positivity(data: Data, transforms: dict) -> pd.DataFrame:
    """Per curve point: the targets set to a value of a retention that their ceiling rules out."""
    rows = []
    for c in CEILINGS:
        for p in CURVE_Q:
            value = float(np.quantile(data.cov[c], p))
            beyond = data.ceil[c] <= transforms[c].lowest_reachable(value)
            rows.append({"quantity": c, "at": f"{p:.2f}", "form": transforms[c].form, "value": value,
                         "targets_beyond_ceiling": int(beyond.sum()), "share": float(beyond.mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run(targets: pd.DataFrame, idx: np.ndarray, *, workers: int) -> dict[str, pd.DataFrame | dict]:
    """All regression tables; ``idx`` holds the depth-stratified resamples of the targets (rows)."""
    data = Data.from_targets(targets)
    spec_table, forms = spec_search(data)
    transforms = {c: Transform.fit(data.cov[c], forms[c]) for c in COVARIATES}
    ladder = build_ladder(data, transforms)
    table = estimate(ladder, idx, workers=workers)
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
        "positivity": positivity(data, transforms),
    }
