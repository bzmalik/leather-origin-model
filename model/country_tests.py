"""
country_tests.py -- per-country significance at L1, L2, L3
==========================================================

For each country and each level, tests whether that country's zabiha-origin
probability differs from the pooled mean of all other countries.

  H0: this country's mean P_zabiha equals the mean of the rest
  test: Welch's t (unequal variances, unequal n)
  effect size: Hedges' g (Cohen's d with small-sample correction)
  correction: Benjamini-Hochberg FDR across all 3 x N tests at once

WHY THE P-VALUES ARE NOT THE POINT
----------------------------------
The "sample" here is Monte Carlo draws, not real leather. n is therefore
something I chose, and p-values scale with it: run 10,000 draws and almost
every country becomes "significant" at every level, because the null of an
exactly-equal mean is false by construction for nearly all of them.

So this document leads with EFFECT SIZE and the direction of the gap, and
treats p as a secondary check that a gap is not Monte Carlo noise. A result
that is significant with |g| < 0.2 is a precision artifact, not a finding.
The genuinely informative column is how the effect size DECAYS from L1 to L3.

A separate note: this is a statistical question about the trade model, not a
juridical one. No column here establishes that any country's leather is or is
not tahir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import regression as R


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                 / (na + nb - 2))
    if sp == 0:
        return np.nan
    d = (a.mean() - b.mean()) / sp
    J = 1 - 3 / (4 * (na + nb) - 9)      # small-sample correction
    return d * J


def bh_fdr(p: np.ndarray, alpha: float = 0.05):
    """Benjamini-Hochberg. Returns (adjusted p, reject flags)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out, out <= alpha


def run(n_draws: int = 60, seed: int = 0, alpha: float = 0.05):
    panel = R.build_panel(n_draws=n_draws, seed=seed)
    levels = [("L1_slaughter", "L1"), ("L2_tanning", "L2"), ("L3_label", "L3")]
    countries = sorted(panel["country"].unique())

    recs = []
    for col, lab in levels:
        for c in countries:
            a = panel.loc[panel["country"] == c, col].dropna().values
            b = panel.loc[panel["country"] != c, col].dropna().values
            if len(a) < 3:
                continue
            t, p = stats.ttest_ind(a, b, equal_var=False)
            recs.append({
                "country": c, "level": lab,
                "mean": a.mean(), "sd": a.std(ddof=1),
                "others_mean": b.mean(),
                "diff": a.mean() - b.mean(),
                "g": hedges_g(a, b),
                "t": t, "p_raw": p, "n": len(a),
            })

    df = pd.DataFrame(recs)
    df["p_adj"], df["sig"] = bh_fdr(df["p_raw"].values, alpha)

    def band(g):
        if pd.isna(g):
            return "n/a"
        a = abs(g)
        return ("negligible" if a < 0.2 else "small" if a < 0.5
                else "medium" if a < 0.8 else "large")
    df["effect"] = df["g"].map(band)
    df["direction"] = np.where(df["diff"] > 0, "above", "below")
    return panel, df


if __name__ == "__main__":
    panel, df = run()
    w = df.pivot(index="country", columns="level", values="g").round(2)
    s = df.pivot(index="country", columns="level", values="sig")
    print(pd.concat([w.add_prefix("g_"), s.add_prefix("sig_")], axis=1).to_string())
    print("\nsignificant at FDR 5%%: %d of %d tests" % (df["sig"].sum(), len(df)))
    print("large effects by level:")
    print(df[df["effect"] == "large"].groupby("level").size().to_string())
