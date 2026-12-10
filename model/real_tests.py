"""
real_tests.py -- per-country significance using the REAL FAO endowment
=======================================================================
Replaces the stylised domestic hide production with FAO/ICT published
figures. Bilateral trade remains structural (gravity-style, anchored to real
production and real tanning capacity) because UN Comtrade is unreachable here.

The Monte Carlo is retained deliberately. It samples PARAMETER uncertainty
(halal-certified slaughter share, Ja'fari conformity, fallen stock), for which
no dataset exists at any level of network access. Real trade data would not
remove it.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats

import leather_origin_model as L
import real_data as RD
from country_tests import hedges_g, bh_fdr

warnings.simplefilter("ignore")

SPLITS = {"India": {"India (buffalo)": 0.62, "India (cattle)": 0.38}}


def countries():
    return sorted(set(RD.BOVINE_PIECES_2015.index)
                  | set(RD.LEATHER_OUTPUT_MSQFT_2015.index))


def gravity_flows(C, dom, out, jitter_rng=None):
    """Bilateral structure anchored to REAL quantities: importers pull in
    proportion to published tanning capacity, exporters push in proportion to
    published hide production. Not Comtrade, and not claimed to be -- but the
    marginals are real rather than invented."""
    pull = (out / out.sum()).clip(lower=1e-4)
    push = (dom / dom.sum()).clip(lower=1e-4)

    def mk(total, p_pull, p_push):
        M = np.outer(p_pull.reindex(C).fillna(1e-4).values,
                     p_push.reindex(C).fillna(1e-4).values)
        np.fill_diagonal(M, 0.0)
        if jitter_rng is not None:
            M = M * jitter_rng.uniform(0.7, 1.3, M.shape)
        M = M * (total / M.sum())
        return pd.DataFrame(M, index=C, columns=C)

    return {"raw": mk(2.0e9, pull, push),
            "semi": mk(1.5e9, pull, 0.6 * pull + 0.4 * push),
            "finished": mk(0.8e9, pull, pull)}


def build_real_panel(n_draws=60, seed=0, flows=None, species="bovine"):
    rng = np.random.default_rng(seed)
    C = countries()
    dom = RD.domestic_hide_mass(species).reindex(C).fillna(0.0)
    out = RD.LEATHER_OUTPUT_MSQFT_2015.reindex(C).fillna(5.0)
    rows = []

    for d in range(n_draws):
        # When a real Comtrade panel is supplied, the trade network is
        # MEASURED: hold it fixed across draws and vary only the slaughter
        # priors and yields, which are the genuinely uncertain quantities.
        # Jittering measured flows would manufacture uncertainty that the
        # data does not have. Without real flows, fall back to the gravity
        # structure, which IS uncertain and so is re-jittered each draw.
        draw_flows = flows if flows is not None else gravity_flows(
            C, dom, out, jitter_rng=rng)
        priors = {}
        for o, pr in L.DEFAULT_PRIORS.items():
            zcv, jcv = pr.cv
            priors[o] = L.ZabihaPrior(_b(rng, pr.zabiha_share, zcv),
                                      _b(rng, pr.jafari_factor, jcv),
                                      pr.fallen_stock, pr.muslim_majority,
                                      pr.note, pr.confidence)
        # The buffalo/cattle split applies to bovine only.
        E = L.build_endowment(dom, C,
                              splits=SPLITS if species == "bovine" else None,
                              transit=L.DEFAULT_TRANSIT)
        yd = {k: float(np.clip(v * rng.lognormal(0, 0.12), 0.2, 0.95))
              for k, v in L.DEFAULT_YIELDS.items()}
        res = L.LeatherOriginModel(C, E, draw_flows, priors=priors).run(yields=yd)

        fin = res.origin_shares["finished"]
        for c in C:
            if res.pool_mass["finished"][c] <= L.NEGLIGIBLE_POOL_KG:
                continue
            pr = priors.get(c) or priors.get(f"{c} (buffalo)") or L.FALLBACK_PRIOR
            # Self-origin share straight from the solver's finished-stage
            # origin matrix. A proxy computed from raw-stage imports looks
            # similar but is not the same quantity, and using it collapses
            # the regression R2 from ~0.97 to ~0.62.
            # India has no column of its own: it was split into
            # "India (buffalo)" and "India (cattle)" sub-origins, so its
            # self-origin share is the SUM of those columns. Reading
            # fin.loc[c, c] alone returns NaN for it and silently drops the
            # world's largest hide producer from the regression.
            subs = [o for o in fin.columns
                    if o == c or o.startswith(f"{c} (")]
            own = float(fin.loc[c, subs].sum()) if subs else np.nan
            rows.append({"draw": d, "country": c,
                         "L1_slaughter": pr.effective,
                         "L2_tanning": res.p_zabiha.get(c, np.nan),
                         "self_origin_share": own,
                         "pool_kg": res.pool_mass["finished"][c]})

    return pd.DataFrame(rows).dropna(subset=["L1_slaughter", "L2_tanning"])


def _b(rng, mu, cv):
    mu = float(np.clip(mu, 1e-4, 1 - 1e-4))
    var = min((cv * mu) ** 2, mu * (1 - mu) * 0.98)
    k = mu * (1 - mu) / var - 1
    return float(rng.beta(max(mu * k, 1e-3), max((1 - mu) * k, 1e-3)))


def tests(panel, levels=("L1_slaughter", "L2_tanning"), alpha=0.05):
    recs = []
    for col in levels:
        lab = col.split("_")[0]
        for c in sorted(panel["country"].unique()):
            a = panel.loc[panel["country"] == c, col].dropna().values
            b = panel.loc[panel["country"] != c, col].dropna().values
            if len(a) < 3:
                continue
            t, p = stats.ttest_ind(a, b, equal_var=False)
            recs.append({"country": c, "level": lab, "mean": a.mean(),
                         "others_mean": b.mean(), "diff": a.mean() - b.mean(),
                         "g": hedges_g(a, b), "t": t, "p_raw": p, "n": len(a)})
    df = pd.DataFrame(recs)
    df["p_adj"], df["sig"] = bh_fdr(df["p_raw"].values, alpha)
    df["effect"] = df["g"].abs().map(
        lambda a: "negligible" if a < .2 else "small" if a < .5
        else "medium" if a < .8 else "large")
    return df


def validate(flows=None):
    C = countries()
    dom = RD.domestic_hide_mass("bovine").reindex(C).fillna(0.0)
    out = RD.LEATHER_OUTPUT_MSQFT_2015.reindex(C).fillna(5.0)
    E = L.build_endowment(dom, C, splits=SPLITS, transit=L.DEFAULT_TRANSIT)
    res = L.LeatherOriginModel(
        C, E, flows if flows is not None else gravity_flows(C, dom, out)).run()
    v = RD.validation_frame(res.pool_mass["finished"])
    rho, prho = stats.spearmanr(v["predicted_Msqft"], v["actual_Msqft"])
    r = np.corrcoef(np.log(v["predicted_Msqft"]), np.log(v["actual_Msqft"]))[0, 1]
    return v, {"spearman": rho, "spearman_p": prho, "log_pearson": r,
               "median_ratio": v["ratio"].median(),
               "ratio_cv": v["ratio"].std() / v["ratio"].mean(), "n": len(v)}


if __name__ == "__main__":
    v, stat = validate()
    print("VALIDATION (model output vs FAO published leather production)")
    print({k: round(x, 4) for k, x in stat.items()})
    panel = build_real_panel(60)
    df = tests(panel)
    df.to_csv("real_country_tests.csv", index=False)
    v.to_csv("real_validation.csv")
    panel.to_csv("real_panel.csv", index=False)
    piv = df.pivot(index="country", columns="level", values="g").round(2)
    print("\n", piv.to_string())
    print("\nsig: %d/%d" % (df["sig"].sum(), len(df)))
