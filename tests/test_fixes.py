"""Tests for the v2 fixes. Run: python test_fixes.py"""
import warnings
import numpy as np
import pandas as pd
import leather_origin_model as L

C = ["Brazil", "Italy", "China", "India", "Netherlands"]


def comtrade_frame(rows, flow="M"):
    """Rows: (reporter, partner, cmd, netWgt, value)."""
    return pd.DataFrame([
        {"reporterDesc": r, "reporterCode": hash(r) % 900,
         "partnerDesc": p, "partnerCode": 0 if p == "World" else hash(p) % 900,
         "cmdCode": c, "netWgt": w, "primaryValue": v, "flowCode": flow}
        for r, p, c, w, v in rows])


def test_weight_imputation():
    df = comtrade_frame([
        ("Italy", "Brazil", "4104", 1000.0, 5000.0),
        ("Italy", "India",  "4104",  500.0, 2400.0),
        ("Italy", "China",  "4104", np.nan, 2500.0),   # m2-only reporter
        ("China", "Brazil", "4104", np.nan, 10000.0),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = L.impute_net_weight(df)
    assert out["netWgt"].notna().all(), "imputation left gaps"
    # Italy's own median unit value is ~4.9/kg -> 2500/4.9 ~ 510
    assert 450 < out.loc[2, "netWgt"] < 560, out.loc[2, "netWgt"]
    assert out["_imputed_weight"].sum() == 2
    print("PASS  weight imputation recovers m2-only reporters")


def test_mirror_reconciliation():
    imp = comtrade_frame([("Italy", "Brazil", "4104", 1000.0, 5000.0)])
    exp = comtrade_frame([("Brazil", "Italy", "4104", 4000.0, 20000.0)], flow="X")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M, disc = L.reconcile_mirror(imp, exp, C)
    assert abs(M.loc["Italy", "Brazil"] - 2000.0) < 1e-6, M.loc["Italy", "Brazil"]
    assert abs(disc.loc["Italy", "Brazil"] - np.log(4.0)) < 1e-9
    # one-legged flow passes through untouched
    M2, _ = L.reconcile_mirror(imp, None, C)
    assert abs(M2.loc["Italy", "Brazil"] - 1000.0) < 1e-6
    print("PASS  mirror blend = geometric mean, one-legged flows preserved")


def test_balancing_conserves_direction():
    M = pd.DataFrame(0.0, index=C, columns=C)
    M.loc["Italy", "Brazil"] = 900.0        # Brazil ships 900...
    M.loc["China", "Brazil"] = 900.0        # ...and another 900
    endow = pd.Series({"Brazil": 500.0, "Italy": 0.0, "China": 0.0,
                       "India": 0.0, "Netherlands": 0.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Mb, scale, moved = L.balance_flows(M, endow)
    assert Mb.sum(axis=0)["Brazil"] <= 500.0 + 1e-6, "cap violated"
    assert moved > 0.6, moved
    # proportionality preserved between the two destinations
    assert abs(Mb.loc["Italy", "Brazil"] - Mb.loc["China", "Brazil"]) < 1e-9
    assert Mb.to_numpy().min() >= 0
    print("PASS  balancing caps exports at supply, preserves destination mix")


def test_balancing_fixed_point_is_circular():
    """Scaling d's exports shrinks c's pool, which must tighten c's own cap."""
    M = pd.DataFrame(0.0, index=C, columns=C)
    M.loc["Italy", "Brazil"] = 1000.0
    M.loc["China", "Italy"] = 900.0     # Italy re-exports what it got
    endow = pd.Series({"Brazil": 200.0, "Italy": 0.0, "China": 0.0,
                       "India": 0.0, "Netherlands": 0.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Mb, _, _ = L.balance_flows(M, endow)
    italy_pool = Mb.sum(axis=1)["Italy"]
    assert Mb.sum(axis=0)["Italy"] <= italy_pool + 1e-6, "cascade not propagated"
    assert Mb.sum(axis=0)["Brazil"] <= 200.0 + 1e-6
    print("PASS  balancing propagates the cascade to a fixed point")


def test_transit_zero_endowment():
    dom = pd.Series({c: 100.0 for c in C})
    E = L.build_endowment(dom, C, transit=["Netherlands"],
                          apply_chain_entry=False)
    assert E.loc["Netherlands"].sum() == 0.0
    assert E.loc["Brazil", "Brazil"] == 100.0
    # transit must stay zero even with chain entry on
    E2 = L.build_endowment(dom, C, transit=["Netherlands"])
    assert E2.loc["Netherlands"].sum() == 0.0
    print("PASS  transit countries carry zero endowment")


def test_chain_entry_biases_toward_high_recovery_origins():
    """~40% of hides never reach a tannery, and recovery is systematically
    higher in the Americas/EU/Oceania than in Africa and South Asia. Ignoring
    it overweights low-recovery origins and overstates P_zabiha."""
    dom = pd.Series({c: 100.0 for c in C})
    raw = L.build_endowment(dom, C, apply_chain_entry=False)
    adj = L.build_endowment(dom, C, apply_chain_entry=True)
    assert adj.to_numpy().sum() < raw.to_numpy().sum()
    # Brazil recovers ~90%, India ~70% -> India must shrink relatively more
    br = adj.loc["Brazil"].sum() / raw.loc["Brazil"].sum()
    ind = adj.loc["India"].sum() / raw.loc["India"].sum()
    assert br > ind, (br, ind)
    # explicit override wins
    ov = L.build_endowment(dom, C, chain_entry={"Brazil": 0.5})
    assert abs(ov.loc["Brazil"].sum() - 50.0) < 1e-9
    print("PASS  chain entry shrinks low-recovery origins more than high")


def test_suborigin_split_and_conservation():
    dom = pd.Series({c: 100.0 for c in C})
    E = L.build_endowment(dom, C, apply_chain_entry=False,
                          splits={"India": {"India (buffalo)": 0.6,
                                            "India (cattle)": 0.4}})
    assert "India (buffalo)" in E.columns and "India" not in E.columns
    assert abs(E.loc["India", "India (buffalo)"] - 60.0) < 1e-9
    assert abs(E.to_numpy().sum() - 500.0) < 1e-9, "mass not conserved by split"
    print("PASS  sub-origin split conserves mass, replaces the aggregate column")


def test_solver_rows_sum_to_one_and_handles_cycles():
    n = 3
    M = np.array([[0., 50., 0.],
                  [30., 0., 0.],     # a genuine 2-cycle
                  [0., 0., 0.]])
    B = np.array([[100., 0.], [0., 80.], [0., 0.]])
    PI = L.solve_stage(M, B)
    assert np.allclose(PI[:2].sum(axis=1), 1.0), PI
    # country 0 must show some of origin 1 despite no direct endowment of it
    assert PI[0, 1] > 0.0
    # country 2 has no supply at all -> zero row, not NaN
    assert np.allclose(PI[2], 0.0) and np.isfinite(PI).all()
    print("PASS  solver normalises rows, resolves cycles, no NaN on empty pools")


def test_negligible_pool_suppressed():
    Cc, dom, flows, splits = L.demo_inputs("bovine")
    E = L.build_endowment(dom, Cc, splits=splits, transit=L.DEFAULT_TRANSIT)
    m = L.LeatherOriginModel(Cc, E, flows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = L.sensitivity(m, n_draws=40)
    neg = s[s["negligible"]]
    assert len(neg) > 0 and neg["P_zabiha_p50"].isna().all()
    txt = L.as_interval(s)
    assert (txt[s["negligible"]] == "negligible pool").all()
    print("PASS  negligible pools report no interval")


def test_confidence_narrows_intervals():
    Cc, dom, flows, splits = L.demo_inputs("bovine")
    E = L.build_endowment(dom, Cc, splits=splits, transit=L.DEFAULT_TRANSIT)
    m = L.LeatherOriginModel(Cc, E, flows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned = L.sensitivity(m, n_draws=120, seed=3)
        flat = L.sensitivity(m, n_draws=120, seed=3, cv_override=(0.35, 0.30))
    wt = (tuned["P_zabiha_p95"] - tuned["P_zabiha_p05"]).dropna()
    wf = (flat["P_zabiha_p95"] - flat["P_zabiha_p05"]).dropna()
    assert wt.mean() < wf.mean(), (wt.mean(), wf.mean())
    print(f"PASS  confidence-tiered CVs narrow mean band "
          f"{wf.mean():.2f} -> {wt.mean():.2f}")


def test_consumer_exposure_weights():
    p = pd.Series({"China": 0.10, "Italy": 0.30, "India": np.nan})
    W = pd.DataFrame({"China": [80.0], "Italy": [20.0], "India": [50.0]},
                     index=["USA"])
    out = L.consumer_market_exposure(W, p)
    # India dropped (no pool), remainder renormalised: .8*.1 + .2*.3 = .14
    assert abs(out.loc["USA", "P_zabiha_shelf"] - 0.14) < 1e-9
    assert out.loc["USA", "top_maker"] == "China"
    print("PASS  consumer routing renormalises after dropping poolless makers")


# ---------------------------------------------------------------------------
# End-use routing (enduse.py)
# ---------------------------------------------------------------------------
import enduse as E


def test_hide_equivalent_makes_channels_commensurable():
    """A market taking few leather-heavy SUVs must outweigh one taking many
    cloth compacts -- the whole point of weighting by m2 not units."""
    p = pd.Series({"Germany": 0.40, "China": 0.10})
    units = pd.DataFrame({"Germany": [10.0], "China": [90.0]}, index=["USA"])
    out = E.route_embedded_vehicles(units, p)
    # unit-weighted would give .1*.4+.9*.1 = .13; m2 weighting is uniform per
    # vehicle here, so it must equal that -- confirms no double counting
    assert abs(out.loc["USA", "auto_P_zabiha"] - 0.13) < 1e-9
    co = E.DEFAULT_COEFFICIENTS["automotive"]
    assert abs(out.loc["USA", "auto_m2"] - 100.0 * co.m2_per_unit_effective) < 1e-6
    print("PASS  vehicle routing converts units to hide-equivalent m2")


def test_sector_allocation_reconciles_and_flags():
    pool = pd.Series({"A": 1e6, "B": 1e9})
    drivers = pd.DataFrame({"automotive": [1e6, 10.0],
                            "footwear": [0.0, 0.0]}, index=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alloc = E.allocate_sectors(pool, drivers)
    assert alloc.loc["A", "coverage"] > 1.0, "over-demand not detected"
    assert abs(alloc.loc["A", "automotive"] - 1e6) < 1.0, "not scaled to pool"
    assert alloc.loc["A", "unallocated"] < 1.0
    assert alloc.loc["B", "unallocated"] > 0.9e9, "residual not reported"
    print("PASS  sector allocation scales over-demand, reports the residual")


def test_najis_risk_needs_both_terms():
    ch = {"auto": pd.DataFrame({"auto_m2": [100.0],
                                "auto_P_zabiha": [0.25],
                                "auto_top_source": ["China"]}, index=["USA"])}
    out = E.combined_exposure(ch)
    g = E.DEFAULT_COEFFICIENTS["automotive"].genuine_share
    assert abs(out.loc["USA", "P_genuine_all"] - g) < 1e-9
    assert abs(out.loc["USA", "P_najis_risk"] - g * 0.75) < 1e-9
    # risk must fall when genuineness is less certain, holding origin fixed
    assert out.loc["USA", "P_najis_risk"] < 1.0 - 0.25
    print("PASS  P_najis_risk = P(genuine) x P(not zabiha), both terms required")


def test_channels_combine_by_mass_not_count():
    p = pd.Series({"China": 0.10, "Italy": 0.50})
    big = pd.DataFrame({"China": [1000.0], "Italy": [0.0]}, index=["USA"])
    small = pd.DataFrame({"China": [0.0], "Italy": [1.0]}, index=["USA"])
    ch = {"footwear": E.route_goods(big, p, "footwear", 14.0),
          "leathergoods": E.route_goods(small, p, "leathergoods", 28.0)}
    out = E.combined_exposure(ch)
    # dominated by the large footwear channel, so close to China's 0.10
    assert out.loc["USA", "P_zabiha_all"] < 0.15, out.loc["USA", "P_zabiha_all"]
    assert out.loc["USA", "dominant_channel"] == "footwear"
    print("PASS  channels combine by hide-equivalent mass, not by channel count")


def test_poolless_makers_dropped_not_zeroed():
    p = pd.Series({"China": 0.10, "Ghost": np.nan})
    W = pd.DataFrame({"China": [50.0], "Ghost": [50.0]}, index=["USA"])
    out = E.route_goods(W, p, "footwear", 14.0)
    # must be China's 0.10, not 0.05 from treating Ghost as zero
    assert abs(out.loc["USA", "footwear_P_zabiha"] - 0.10) < 1e-9
    print("PASS  makers without a pool are dropped, not silently scored zero")


# ---------------------------------------------------------------------------
# Label -> pool bridge (label_bridge.py)
# ---------------------------------------------------------------------------
import label_bridge as B


def test_component_correction_pulls_toward_cutter():
    """A shoe labelled Vietnam built from Chinese uppers must inherit China's
    origin mix in proportion to the component share."""
    p = pd.Series({"Viet Nam": 0.40, "China": 0.10})
    comp = pd.DataFrame({"China": [600.0], "Viet Nam": [0.0]}, index=["Viet Nam"])
    # 600 USD / 6 = 100 uppers * 0.16 = 16 m2 of components
    dom = pd.Series({"Viet Nam": 16.0})   # equal -> component share 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = B.component_adjusted_pools(p, comp, dom)
    assert abs(out.loc["Viet Nam", "component_share"] - 0.5) < 1e-9
    assert abs(out.loc["Viet Nam", "p_effective"] - 0.25) < 1e-9   # midpoint
    assert out.loc["Viet Nam", "top_component_source"] == "China"
    print("PASS  HS 6406 correction blends assembler pool with cutter pool")


def test_component_share_zero_is_identity():
    p = pd.Series({"Viet Nam": 0.40, "China": 0.10})
    comp = pd.DataFrame({"China": [0.0], "Viet Nam": [0.0]}, index=["Viet Nam"])
    dom = pd.Series({"Viet Nam": 100.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = B.component_adjusted_pools(p, comp, dom)
    assert abs(out.loc["Viet Nam", "p_effective"] - 0.40) < 1e-9
    print("PASS  zero component imports leave the pool untouched")


def test_label_confusion_rows_are_distributions():
    countries = ["Italy", "China", "India"]
    partners = pd.DataFrame({"Italy": [0.0, 0.0, 0.0], "China": [60.0, 0.0, 0.0],
                             "India": [40.0, 0.0, 0.0]}, index=countries)
    M = B.build_label_confusion(countries, {"Italy": 0.25}, partners)
    assert np.allclose(M.sum(axis=1), 1.0)
    assert abs(M.loc["Italy", "Italy"] - 0.75) < 1e-9
    # leaked share follows Italy's OWN import structure, 60/40
    assert abs(M.loc["Italy", "China"] - 0.25 * 0.6) < 1e-9
    assert abs(M.loc["China", "China"] - 1.0) < 1e-9   # untouched labels
    print("PASS  leakage follows the label country's real import partners")


def test_label_leakage_scales_with_rate():
    """The null I first read off a small table was wrong: leakage does move
    the answer, roughly linearly in the rate."""
    countries = ["Italy", "China"]
    partners = pd.DataFrame({"Italy": [0.0, 0.0], "China": [100.0, 0.0]},
                            index=countries)
    p = pd.Series({"Italy": 0.50, "China": 0.10})
    shifts = []
    for rate in (0.1, 0.5, 0.9):
        M = B.build_label_confusion(countries, {"Italy": rate}, partners)
        shifts.append(abs(B.apply_label_confusion(p, M)["Italy"] - 0.50))
    assert shifts[0] < shifts[1] < shifts[2], shifts
    assert abs(shifts[2] - 0.9 * 0.4) < 1e-9      # exactly linear
    print("PASS  label leakage scales linearly with the assumed rate")


def test_tolling_flags_flowthrough_not_producers():
    pool = pd.Series({"Italy": 100.0, "Brazil": 100.0})
    imports = pd.Series({"Italy": 90.0, "Brazil": 2.0})
    exports = pd.Series({"Italy": 85.0, "Brazil": 60.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = B.tolling_index(pool, imports, exports)
    assert bool(t.loc["Italy", "flagged"]), "two-way processor not flagged"
    assert not bool(t.loc["Brazil", "flagged"]), "one-way exporter wrongly flagged"
    print("PASS  tolling index flags two-way processors, not net exporters")


def test_unmeasured_leakage_widens_only_where_no_heading():
    p = pd.Series({"Viet Nam": 0.30})
    fw = B.widen_for_unmeasured(p, "footwear")
    lg = B.widen_for_unmeasured(p, "leathergoods")
    assert fw.loc["Viet Nam", "p_lo"] == fw.loc["Viet Nam", "p_hi"], \
        "footwear is measured via HS 6406, must not be widened"
    assert lg.loc["Viet Nam", "p_hi"] > lg.loc["Viet Nam", "p_lo"], \
        "leathergoods has no component heading, must carry a band"
    assert lg["p_lo"].iloc[0] >= 0.0 and lg["p_hi"].iloc[0] <= 1.0
    print("PASS  unmeasured leakage widens sectors lacking a component heading")


# ---------------------------------------------------------------------------
# Regression layer (regression.py)
# ---------------------------------------------------------------------------
import regression as R


def test_ols_matches_closed_form():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 2.5 + 1.3 * x + rng.normal(scale=0.1, size=200)
    r = R.ols(np.column_stack([np.ones(200), x]), y, ["const", "x"])
    assert abs(r["beta"][1] - 1.3) < 0.03 and abs(r["beta"][0] - 2.5) < 0.03
    assert r["r2"] > 0.99 and r["p"][1] < 1e-6
    print("PASS  OLS recovers known coefficients, SEs and R-squared")


def test_eta_squared_bounds():
    # perfectly separated groups -> eta2 = 1
    v = pd.Series([1.0, 1.0, 5.0, 5.0]); g = pd.Series(["a", "a", "b", "b"])
    assert abs(R.eta_squared(v, g)["eta2"] - 1.0) < 1e-9
    # identical groups -> eta2 = 0
    v2 = pd.Series([1.0, 5.0, 1.0, 5.0])
    assert R.eta_squared(v2, g)["eta2"] < 1e-9
    print("PASS  eta-squared spans 0 to 1 correctly")


def test_regression_recovers_the_mixing_equation():
    """The key claim: proportional mixing implies
        L2 = s*L1 + (1-s)*m
    for self-origin share s and imported mix m. Regressing L2 on
    [L1, s, L1 x s] must therefore recover interaction ~1, L1 main effect ~0,
    and const ~= -(s coefficient) ~= m. If it does not, the solver and the
    stated math have diverged."""
    rng = np.random.default_rng(4)
    n, m = 4000, 0.23
    s = rng.uniform(0, 1, n)
    L1 = rng.uniform(0, 1, n)
    L2 = s * L1 + (1 - s) * m
    X = np.column_stack([np.ones(n), L1, s, L1 * s])
    r = R.ols(X, L2, ["const", "L1", "s", "L1xs"])
    assert abs(r["beta"][3] - 1.0) < 0.02, r["beta"]      # interaction
    assert abs(r["beta"][1]) < 0.02, r["beta"]            # no main effect
    assert abs(r["beta"][0] - m) < 0.02, r["beta"]        # const = imported mix
    assert abs(r["beta"][2] + m) < 0.02, r["beta"]        # s coef = -m
    assert r["r2"] > 0.999
    print("PASS  regression design recovers the proportional-mixing equation")


def test_variance_share_decays_down_the_chain():
    """Country identity must explain strictly less at each successive level --
    that is the homogenisation claim, and it should not need many draws."""
    panel = R.build_panel(n_draws=8, seed=1)
    v = R.analysis_variance(panel)
    e = v["eta2"].values
    assert e[0] > e[1] > e[2], e
    pt = R.analysis_passthrough(panel)
    assert pt.loc["L3 label", "slope"] < pt.loc["L2 tanning pool", "slope"] < 1.0
    print(f"PASS  country explains less at each level "
          f"({e[0]:.2f} -> {e[1]:.2f} -> {e[2]:.2f})")


if __name__ == "__main__":
    for f in [test_weight_imputation, test_mirror_reconciliation,
              test_balancing_conserves_direction,
              test_balancing_fixed_point_is_circular,
              test_transit_zero_endowment,
              test_chain_entry_biases_toward_high_recovery_origins,
              test_suborigin_split_and_conservation,
              test_solver_rows_sum_to_one_and_handles_cycles,
              test_negligible_pool_suppressed, test_confidence_narrows_intervals,
              test_consumer_exposure_weights,
              test_hide_equivalent_makes_channels_commensurable,
              test_sector_allocation_reconciles_and_flags,
              test_najis_risk_needs_both_terms,
              test_channels_combine_by_mass_not_count,
              test_poolless_makers_dropped_not_zeroed,
              test_component_correction_pulls_toward_cutter,
              test_component_share_zero_is_identity,
              test_label_confusion_rows_are_distributions,
              test_label_leakage_scales_with_rate,
              test_tolling_flags_flowthrough_not_producers,
              test_unmeasured_leakage_widens_only_where_no_heading,
              test_ols_matches_closed_form, test_eta_squared_bounds,
              test_regression_recovers_the_mixing_equation,
              test_variance_share_decays_down_the_chain]:
        f()
    print("\nAll checks passed.")


