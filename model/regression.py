"""
regression.py -- how much does country identity explain, at each level?
=======================================================================

WHAT THIS CAN AND CANNOT BE
---------------------------
A regression of "zabiha origin" on "country" using this model's output is NOT
an empirical estimate. There is no sample of real leather items here. P_zabiha
is a deterministic function of parameters I set and trade matrices I built, so
regressing the output on the input would be circular: at the slaughter level
the R-squared is 1.0 BY CONSTRUCTION, because each country was ASSIGNED its
parameter. No inference about the world can come out of that.

What IS well posed, and is what this module does:

  1. VARIANCE DECOMPOSITION. Treating the Monte Carlo draws as the sampling
     distribution (sampling over PARAMETER UNCERTAINTY, not over real items),
     ask what share of the variance in P_zabiha is explained by knowing which
     country you are looking at, separately at each of the three levels. This
     is eta-squared / ICC, and it is meaningful because the answer DIFFERS
     sharply by level -- which is the real finding.

  2. PASS-THROUGH REGRESSION. Regress a country's level-2 and level-3
     probability on its OWN level-1 slaughter parameter. The slope is the
     share of national slaughter character that survives into its leather.
     Slope near 1 means self-supplied; near 0 means the country's own
     slaughter practice is irrelevant to the leather it ships. This is a real
     structural quantity, not a tautology, because the trade network -- not
     the priors -- determines it.

  3. INFORMATION DECAY. How much does knowing the country narrow your
     uncertainty relative to knowing only the global mix, at each level?

These characterise the SUPPLY CHAIN's homogenising effect. They are statements
about the trade structure, not empirical measurements of leather.

THE THREE LEVELS
    L1 SLAUGHTER  zabiha parameter of the origin country
    L2 TANNING    P_zabiha of that country's finished-leather pool
    L3 LABEL      after HS 6406 component blending and rules-of-origin leakage

A NOTE ON THE THRESHOLD
    The 2% reference point is dropped from all reporting here, as requested.
    Note that this changes only what is displayed: the model computes the same
    probabilities either way. It is also worth keeping separate that the
    statistical question ("does country predict zabiha share, and how much?")
    and the juridical question ("is this leather tahir?") are different
    questions. Nothing in a regression output answers the second one.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import leather_origin_model as L
import enduse as E
import label_bridge as B

warnings.simplefilter("ignore")


# --------------------------------------------------------------------------
# OLS with diagnostics (statsmodels is not available in this environment)
# --------------------------------------------------------------------------

def ols(X: np.ndarray, y: np.ndarray, names: List[str]) -> Dict:
    """Least squares with SEs, t-stats, R-squared and the overall F-test.
    X must already include an intercept column."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(n - k, 1)
    s2 = float(resid @ resid) / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(XtX_inv) * s2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    adj_r2 = 1.0 - (1 - r2) * (n - 1) / dof if ss_tot > 0 else np.nan
    if k > 1 and ss_tot > 0 and ss_res > 0:
        f = ((ss_tot - ss_res) / (k - 1)) / (ss_res / dof)
        f_p = float(1 - stats.f.cdf(f, k - 1, dof))
    else:
        f, f_p = np.nan, np.nan
    return {"names": names, "beta": beta, "se": se, "t": t,
            "p": 2 * (1 - stats.t.cdf(np.abs(t), dof)),
            "r2": r2, "adj_r2": adj_r2, "f": f, "f_p": f_p, "n": n, "dof": dof}


def eta_squared(values: pd.Series, groups: pd.Series) -> Dict:
    """One-way variance decomposition: what share of total variance in
    `values` lies BETWEEN groups rather than within them?

    Also returns ICC(1), the correlation between two draws from the same
    country -- i.e. how much knowing the country tells you.
    """
    df = pd.DataFrame({"v": values.values, "g": groups.values}).dropna()
    grand = df["v"].mean()
    gm = df.groupby("g")["v"]
    ss_between = float((gm.count() * (gm.mean() - grand) ** 2).sum())
    ss_within = float(((df["v"] - df["g"].map(gm.mean())) ** 2).sum())
    ss_total = ss_between + ss_within
    k, n = df["g"].nunique(), len(df)
    if ss_total <= 0 or k < 2:
        return {"eta2": np.nan, "icc": np.nan, "f": np.nan, "p": np.nan}
    ms_b = ss_between / (k - 1)
    ms_w = ss_within / max(n - k, 1)
    n0 = df.groupby("g").size().mean()
    icc = (ms_b - ms_w) / (ms_b + (n0 - 1) * ms_w) if (ms_b + (n0 - 1) * ms_w) else np.nan
    f = ms_b / ms_w if ms_w > 0 else np.inf
    p = float(1 - stats.f.cdf(f, k - 1, max(n - k, 1))) if np.isfinite(f) else 0.0
    return {"eta2": ss_between / ss_total, "icc": float(np.clip(icc, 0, 1)),
            "f": f, "p": p, "k_groups": k, "n": n}


# --------------------------------------------------------------------------
# BUILD THE THREE-LEVEL PANEL
# --------------------------------------------------------------------------

def build_panel(n_draws: int = 60, seed: int = 0) -> pd.DataFrame:
    """One row per (draw, country) with P_zabiha at all three levels.

    Each draw perturbs BOTH the slaughter parameters and the trade network
    jitter, so between-country variance is not purely an artefact of the
    priors I chose.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for d in range(n_draws):
        tseed = int(rng.integers(1, 10_000))
        C, dom, flows, splits = L.demo_inputs("bovine", seed=tseed)
        End = L.build_endowment(dom, C, splits=splits, transit=L.DEFAULT_TRANSIT)

        # --- perturb slaughter priors at their own confidence levels --------
        priors = {}
        for o, pr in L.DEFAULT_PRIORS.items():
            zcv, jcv = pr.cv
            priors[o] = L.ZabihaPrior(
                _beta(rng, pr.zabiha_share, zcv), _beta(rng, pr.jafari_factor, jcv),
                pr.fallen_stock, pr.muslim_majority, pr.note, pr.confidence)

        yd = {k: float(np.clip(v * rng.lognormal(0, 0.12), 0.2, 0.95))
              for k, v in L.DEFAULT_YIELDS.items()}
        model = L.LeatherOriginModel(C, End, flows, priors=priors)
        res = model.run(yields=yd)

        makers = [c for c in C
                  if res.pool_mass["finished"][c] > L.NEGLIGIBLE_POOL_KG]
        p2 = res.p_zabiha

        # --- L3: component blending then rules-of-origin leakage ------------
        comp = _component_matrix(makers, rng)
        pool_m2 = res.pool_mass["finished"] / 22.0 * E.HIDE_M2
        drivers = pd.DataFrame({"footwear": _footwear_drivers()}).reindex(
            makers).fillna(0.0)
        dom_in = E.allocate_sectors(pool_m2, drivers)["footwear"]
        adj = B.component_adjusted_pools(p2, comp, dom_in)

        partners = comp + flows["finished"].loc[makers, makers]
        leak = {c: float(np.clip(rng.normal(0.18, 0.06), 0, 0.6)) for c in makers}
        Mx = B.build_label_confusion(makers, leak, partners)
        p3 = B.apply_label_confusion(adj["p_effective"], Mx)

        for c in makers:
            pr = priors.get(c) or priors.get(f"{c} (buffalo)") or L.FALLBACK_PRIOR
            rows.append({
                "draw": d, "country": c,
                "L1_slaughter": pr.effective,
                "L2_tanning": p2.get(c, np.nan),
                "L3_label": p3.get(c, np.nan),
                "pool_kg": res.pool_mass["finished"][c],
                "self_origin": res.origin_shares["finished"].get(c, pd.Series()).get(c, np.nan)
                if c in res.origin_shares["finished"].columns else np.nan,
                "muslim_majority": float(pr.muslim_majority),
                "component_share": adj["component_share"].get(c, 0.0),
            })

    return pd.DataFrame(rows).dropna(subset=["L1_slaughter", "L2_tanning", "L3_label"])


def _beta(rng, mu, cv):
    mu = float(np.clip(mu, 1e-4, 1 - 1e-4))
    var = min((cv * mu) ** 2, mu * (1 - mu) * 0.98)
    k = mu * (1 - mu) / var - 1
    return float(rng.beta(max(mu * k, 1e-3), max((1 - mu) * k, 1e-3)))


def _footwear_drivers():
    return pd.Series({"China": 8.5e9, "India": 2.6e9, "Viet Nam": 1.4e9,
                      "Indonesia": 1.2e9, "Turkiye": 0.5e9, "Brazil": 0.9e9,
                      "Italy": 0.18e9, "Thailand": 0.25e9, "Mexico": 0.25e9,
                      "Bangladesh": 0.4e9})


def _component_matrix(makers, rng):
    comp = pd.DataFrame(0.0, index=makers, columns=makers)
    spec = {"Viet Nam": {"China": 3000, "India": 120},
            "Indonesia": {"China": 1100, "Viet Nam": 90},
            "Bangladesh": {"China": 420, "India": 160},
            "Mexico": {"China": 260}, "Thailand": {"China": 300},
            "Italy": {"India": 90, "China": 70, "Turkiye": 110}}
    for a, srcs in spec.items():
        if a in comp.index:
            for s, v in srcs.items():
                if s in comp.columns:
                    comp.loc[a, s] = v * 1e6 * rng.uniform(0.7, 1.3)
    return comp


# --------------------------------------------------------------------------
# ANALYSES
# --------------------------------------------------------------------------

LEVELS = [("L1_slaughter", "L1 slaughter"),
          ("L2_tanning", "L2 tanning pool"),
          ("L3_label", "L3 label")]


def analysis_variance(panel: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col, name in LEVELS:
        e = eta_squared(panel[col], panel["country"])
        out.append({"level": name, "eta2": e["eta2"], "ICC": e["icc"],
                    "F": e["f"], "p": e["p"],
                    "between_sd": panel.groupby("country")[col].mean().std(),
                    "within_sd": panel.groupby("country")[col].std().mean()})
    return pd.DataFrame(out).set_index("level")


def analysis_passthrough(panel: pd.DataFrame) -> pd.DataFrame:
    """Regress each downstream level on the country's OWN slaughter parameter.
    The slope is pass-through of national slaughter character into leather."""
    out = []
    for col, name in LEVELS[1:]:
        d = panel.dropna(subset=[col, "L1_slaughter"])
        X = np.column_stack([np.ones(len(d)), d["L1_slaughter"].values])
        r = ols(X, d[col].values, ["const", "L1_slaughter"])
        out.append({"outcome": name, "slope": r["beta"][1], "se": r["se"][1],
                    "t": r["t"][1], "p": r["p"][1], "R2": r["r2"], "n": r["n"]})
    return pd.DataFrame(out).set_index("outcome")


def analysis_country_fixed_effects(panel: pd.DataFrame) -> pd.DataFrame:
    """Country dummies vs intercept only. Answers directly: does knowing the
    country explain variation at this level, and how much?"""
    out = []
    for col, name in LEVELS:
        d = panel.dropna(subset=[col])
        D = pd.get_dummies(d["country"], drop_first=True).astype(float).values
        X = np.column_stack([np.ones(len(d)), D])
        r = ols(X, d[col].values, ["const"] + [f"c{i}" for i in range(D.shape[1])])
        out.append({"level": name, "R2_country": r["r2"], "adj_R2": r["adj_r2"],
                    "F": r["f"], "p": r["f_p"], "n": r["n"], "k": X.shape[1]})
    return pd.DataFrame(out).set_index("level")


def analysis_mechanism(panel: pd.DataFrame) -> pd.DataFrame:
    """What explains the L1 -> L2 attenuation? Candidate: self-origin share.
    A country that sources its own hides should pass through more of its own
    slaughter character. Tests the interaction directly."""
    d = panel.dropna(subset=["L2_tanning", "L1_slaughter", "self_origin"])
    X = np.column_stack([np.ones(len(d)), d["L1_slaughter"].values,
                         d["self_origin"].values,
                         (d["L1_slaughter"] * d["self_origin"]).values])
    r = ols(X, d["L2_tanning"].values,
            ["const", "L1_slaughter", "self_origin", "L1 x self_origin"])
    return pd.DataFrame({"coef": r["beta"], "se": r["se"], "t": r["t"],
                         "p": r["p"]}, index=r["names"]).assign(R2=r["r2"])


def main():
    print("Building three-level panel...")
    panel = build_panel(n_draws=60)
    print(f"n = {len(panel)} country-draws, "
          f"{panel['country'].nunique()} countries, "
          f"{panel['draw'].nunique()} draws\n")

    print("=" * 84)
    print("1. VARIANCE DECOMPOSITION -- how much does country identity explain?")
    print("=" * 84)
    v = analysis_variance(panel)
    print(v.round(4).to_string())
    print("\nDecay in eta-squared from L1 to L3 is the finding: the supply chain")
    print("homogenises, so country identity carries progressively less signal.")

    print("\n" + "=" * 84)
    print("2. COUNTRY FIXED EFFECTS -- R-squared from country dummies alone")
    print("=" * 84)
    print(analysis_country_fixed_effects(panel).round(4).to_string())

    print("\n" + "=" * 84)
    print("3. PASS-THROUGH -- outcome regressed on the country's OWN slaughter")
    print("=" * 84)
    print(analysis_passthrough(panel).round(4).to_string())
    print("\nSlope = share of national slaughter character surviving into the")
    print("leather. Well below 1 means a country's own practice is largely")
    print("irrelevant to what its tanneries actually hold.")

    print("\n" + "=" * 84)
    print("4. MECHANISM -- does self-sourcing explain the attenuation?")
    print("=" * 84)
    print(analysis_mechanism(panel).round(4).to_string())

    print("\n" + "=" * 84)
    print("5. INFORMATION DECAY")
    print("=" * 84)
    for col, name in LEVELS:
        tot = panel[col].std()
        wit = panel.groupby("country")[col].std().mean()
        print(f"  {name:<18s} sd overall {tot:.3f} -> "
              f"sd within country {wit:.3f}   "
              f"variance reduction {1 - (wit / tot) ** 2:+.1%}")
    print("\nThis is what 'knowing the country' buys you at each level.")
    print("\nThese regressions describe the trade structure, not a sample of")
    print("real leather. And they answer a statistical question, not a")
    print("juridical one -- no coefficient here bears on whether an item is tahir.")


if __name__ == "__main__":
    main()
