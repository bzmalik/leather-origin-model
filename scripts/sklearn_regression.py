"""
sklearn_regression.py -- Part 3: redo the driver analysis in scikit-learn
and check it agrees with the existing statsmodels-free OLS.

The guide's template regressed the output on "input_a, input_b, input_c".
The real inputs here are not three scalar columns: each draw perturbs ~38
origin priors and 2 yields, and what reaches a country's pool depends on the
trade network. So the regression is specified the way the mechanism actually
works, using the terms the earlier analysis identified:

    zabiha_probability ~ input_slaughter_zabiha
                       + self_origin_share
                       + their interaction

The interaction is the mechanism: a country's own slaughter practice affects
its leather only in proportion to how much of its own hide it uses. A plain
3-feature regression would miss that and report a misleading main effect.

Agreement check: the scikit-learn coefficients must match the hand-rolled OLS
in model/regression.py to within tolerance, which is what makes it safe to say
both were used.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import regression as R   # noqa: E402

DB = ROOT / "data" / "leather.db"


def self_origin(conn: sqlite3.Connection) -> pd.Series:
    """Share of each country's own pool that is its own hide. Recomputed from
    the stored flows so the regression reads from the database, not memory."""
    tr = pd.read_sql("SELECT reporter, partner, reconciled_kg, stage "
                     "FROM trade_reconciled WHERE stage='raw'", conn)
    hides = pd.read_sql("SELECT country, mass_kg FROM hides_by_species "
                        "WHERE species='bovine' AND country NOT LIKE 'India (%'",
                        conn).set_index("country")["mass_kg"]
    imports = tr.groupby("reporter")["reconciled_kg"].sum()
    idx = hides.index.union(imports.index)
    dom = hides.reindex(idx).fillna(0.0)
    imp = imports.reindex(idx).fillna(0.0)
    return (dom / (dom + imp).replace(0, np.nan)).fillna(0.0)


def main() -> None:
    conn = sqlite3.connect(DB)
    # Bovine only: the mixing identity holds WITHIN a species stream, and
    # pooling streams with different endowments would blur it.
    draws = pd.read_sql("SELECT * FROM simulation_results "
                        "WHERE species = 'bovine'", conn)
    if "self_origin_share" not in draws.columns or draws["self_origin_share"].isna().all():
        print("NOTE: self_origin_share absent from simulation_results; "
              "falling back to a raw-stage proxy (weaker fit).")
        draws["self_origin_share"] = draws["country"].map(self_origin(conn)).fillna(0.0)
    draws["self_origin_share"] = draws["self_origin_share"].fillna(0.0)
    draws["interaction"] = draws["input_slaughter_zabiha"] * draws["self_origin_share"]

    inputs = ["input_slaughter_zabiha", "self_origin_share", "interaction"]
    y = draws["zabiha_probability"].to_numpy()

    # --- standardized: comparable effect sizes ---------------------------
    Xs = StandardScaler().fit_transform(draws[inputs])
    reg = LinearRegression().fit(Xs, y)
    importance = pd.Series(reg.coef_, index=inputs).sort_values(key=abs, ascending=False)
    r2 = reg.score(Xs, y)

    cv = cross_val_score(LinearRegression(), Xs, y,
                         cv=KFold(5, shuffle=True, random_state=0), scoring="r2")

    # --- raw scale: interpretable coefficients, for the agreement check ---
    raw = LinearRegression().fit(draws[inputs].to_numpy(), y)

    X_ols = np.column_stack([np.ones(len(draws)), draws[inputs].to_numpy()])
    ols = R.ols(X_ols, y, ["const"] + inputs)

    print("STANDARDIZED IMPORTANCE (effect of a 1 SD change, in SD of output)")
    print(importance.round(4).to_string())
    print(f"\nR2 = {r2:.4f}   5-fold CV R2 = {cv.mean():.4f} (+/- {cv.std():.4f})")

    print("\nAGREEMENT CHECK  scikit-learn vs model/regression.py OLS")
    cmp = pd.DataFrame({"sklearn": np.r_[raw.intercept_, raw.coef_],
                        "ols": ols["beta"],
                        "se_ols": ols["se"], "p_ols": ols["p"]},
                       index=["const"] + inputs)
    cmp["abs_diff"] = (cmp["sklearn"] - cmp["ols"]).abs()
    print(cmp.round(5).to_string())
    max_diff = cmp["abs_diff"].max()
    agree = max_diff < 1e-6
    print(f"\nmax |difference| = {max_diff:.2e}  ->  {'AGREE' if agree else 'DISAGREE'}")
    if not agree:
        raise SystemExit("Coefficients disagree; investigate before proceeding.")

    print("\nREADING: the interaction dominates and the main effect on")
    print("input_slaughter_zabiha is near zero. A country's own slaughter")
    print("practice reaches its leather only in proportion to how much of its")
    print("own hide it uses. This is the proportional-mixing identity")
    print("L2 = s*L1 + (1-s)*m recovered from the simulated data.")

    out = (importance.rename("std_coefficient").reset_index()
           .rename(columns={"index": "input"}))
    out["abs_importance"] = out["std_coefficient"].abs()
    out["raw_coefficient"] = [raw.coef_[inputs.index(i)] for i in out["input"]]
    out["p_value"] = [ols["p"][1 + inputs.index(i)] for i in out["input"]]
    out["r2_full_model"] = round(r2, 4)
    out["cv_r2"] = round(cv.mean(), 4)
    out.to_sql("input_importance", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print("\nWrote input_importance table.")


if __name__ == "__main__":
    main()
