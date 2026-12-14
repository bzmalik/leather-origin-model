"""
Part 4 -- data quality tests. These test the DATA, not the code.

Run: pytest tests/ -v
Requires data/leather.db, built by scripts/load_db.py.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
DB = ROOT / "data" / "leather.db"

RAW_TABLES = ["raw_fao_hides", "raw_comtrade_trade"]
REF_TABLES = ["ref_hs_codes", "ref_species", "ref_countries",
              "ref_zabiha_assumptions", "ref_enduse"]


@pytest.fixture(scope="module")
def conn():
    if not DB.exists():
        pytest.skip("data/leather.db missing - run scripts/load_db.py first")
    c = sqlite3.connect(DB)
    yield c
    c.close()


def q(conn, sql):
    return pd.read_sql(sql, conn)


# --- raw layer ------------------------------------------------------------

@pytest.mark.parametrize("table", RAW_TABLES)
def test_raw_table_not_empty(conn, table):
    assert q(conn, f"SELECT COUNT(*) n FROM {table}")["n"][0] > 0


@pytest.mark.parametrize("table", RAW_TABLES)
def test_raw_table_has_loaded_at(conn, table):
    bad = q(conn, f"SELECT COUNT(*) n FROM {table} "
                  f"WHERE loaded_at IS NULL OR TRIM(loaded_at)=''")["n"][0]
    assert bad == 0, f"{bad} rows in {table} have no load timestamp"


@pytest.mark.parametrize("table", RAW_TABLES)
def test_every_raw_row_declares_provenance(conn, table):
    """Nothing is citable without knowing whether it is real or a placeholder."""
    bad = q(conn, f"SELECT COUNT(*) n FROM {table} "
                  f"WHERE provenance IS NULL OR TRIM(provenance)=''")["n"][0]
    assert bad == 0


def test_no_duplicate_trade_rows(conn):
    d = q(conn, "SELECT reporter, partner, hs_code, year, species, COUNT(*) n "
                "FROM raw_comtrade_trade GROUP BY 1,2,3,4,5 HAVING n > 1")
    assert len(d) == 0, f"{len(d)} duplicated trade keys"


def test_no_self_trade(conn):
    d = q(conn, "SELECT COUNT(*) n FROM raw_comtrade_trade WHERE reporter = partner")
    assert d["n"][0] == 0, "a country cannot import from itself"


def test_trade_masses_positive(conn):
    d = q(conn, "SELECT COUNT(*) n FROM raw_comtrade_trade WHERE net_weight_kg <= 0")
    assert d["n"][0] == 0


# --- reference integrity --------------------------------------------------

def test_every_trade_code_is_mapped(conn):
    d = q(conn, "SELECT DISTINCT t.hs_code FROM trade_reconciled t "
                "LEFT JOIN ref_hs_codes r ON t.hs_code = r.hs_code "
                "WHERE r.hs_code IS NULL")
    assert len(d) == 0, f"unmapped HS codes: {list(d['hs_code'])}"


def test_every_result_country_is_known(conn):
    d = q(conn, "SELECT DISTINCT s.country FROM simulation_results s "
                "LEFT JOIN ref_countries c ON s.country = c.country "
                "WHERE c.country IS NULL")
    assert len(d) == 0, f"unknown countries: {list(d['country'])}"


def test_every_species_is_mapped(conn):
    d = q(conn, "SELECT DISTINCT h.species FROM hides_by_species h "
                "LEFT JOIN ref_species r ON h.species = r.species "
                "WHERE r.species IS NULL")
    assert len(d) == 0


def test_reference_tables_populated(conn):
    for t in REF_TABLES:
        assert q(conn, f"SELECT COUNT(*) n FROM {t}")["n"][0] > 0, f"{t} is empty"


def test_hs_codes_unique(conn):
    d = q(conn, "SELECT hs_code, COUNT(*) n FROM ref_hs_codes GROUP BY 1 HAVING n>1")
    assert len(d) == 0


# --- catalog completeness -------------------------------------------------

def test_catalog_covers_every_field(conn):
    """If someone adds a column without documenting it, this fails."""
    tables = q(conn, "SELECT name FROM sqlite_master WHERE type='table' "
                     "AND name != 'data_catalog'")["name"]
    cat = q(conn, "SELECT table_name, field FROM data_catalog")
    have = set(zip(cat["table_name"], cat["field"]))
    missing = [(t, c.name) for t in tables
               for c in q(conn, f"PRAGMA table_info({t})").itertuples()
               if (t, c.name) not in have]
    assert not missing, f"undocumented fields: {missing}"


def test_catalog_descriptions_non_empty(conn):
    d = q(conn, "SELECT table_name, field FROM data_catalog "
                "WHERE description IS NULL OR TRIM(description) = ''")
    assert len(d) == 0, f"{len(d)} fields have no description"


def test_catalog_has_owner(conn):
    d = q(conn, "SELECT COUNT(*) n FROM data_catalog "
                "WHERE owner IS NULL OR TRIM(owner) = ''")
    assert d["n"][0] == 0


# --- results validity -----------------------------------------------------

def test_probabilities_in_range(conn):
    d = q(conn, "SELECT COUNT(*) n FROM simulation_results "
                "WHERE zabiha_probability < 0 OR zabiha_probability > 1 "
                "OR input_slaughter_zabiha < 0 OR input_slaughter_zabiha > 1")
    assert d["n"][0] == 0


def test_self_origin_share_in_range(conn):
    d = q(conn, "SELECT COUNT(*) n FROM simulation_results "
                "WHERE self_origin_share < 0 OR self_origin_share > 1")
    assert d["n"][0] == 0


def test_pools_positive(conn):
    d = q(conn, "SELECT COUNT(*) n FROM simulation_results WHERE pool_kg <= 0")
    assert d["n"][0] == 0


def test_priors_are_proper_probabilities(conn):
    d = q(conn, "SELECT COUNT(*) n FROM ref_zabiha_assumptions WHERE "
                "zabiha_share NOT BETWEEN 0 AND 1 OR "
                "jafari_factor NOT BETWEEN 0 AND 1 OR "
                "fallen_stock NOT BETWEEN 0 AND 1")
    assert d["n"][0] == 0


def test_effective_zabiha_matches_its_components(conn):
    d = q(conn, "SELECT origin, zabiha_share, jafari_factor, fallen_stock, "
                "effective_zabiha FROM ref_zabiha_assumptions")
    expect = (1 - d["fallen_stock"]) * d["zabiha_share"] * d["jafari_factor"]
    assert np.allclose(d["effective_zabiha"], expect, atol=1e-4)


def test_loaded_species_streams_are_valid(conn):
    """Whichever streams are loaded must be recognised ones and non-empty.
    Scope is deliberately bovine-only by default (see README), so this does
    not require all three -- it requires that what IS there is sound."""
    d = q(conn, "SELECT species, COUNT(*) n FROM raw_comtrade_trade GROUP BY 1")
    assert len(d) > 0, "no trade data loaded at all"
    assert set(d["species"]) <= {"bovine", "ovine", "other"}, set(d["species"])
    assert (d["n"] > 0).all()
    assert "bovine" in set(d["species"]), "bovine is the core stream"


def test_no_placeholder_rows_when_real_data_exists(conn):
    """Guards the thing that would most embarrass a reader of this database:
    real and modelled flows sitting side by side without it being obvious."""
    # Match the label PREFIX, not a substring anywhere in the string.
    # SQLite's LIKE is case-insensitive for ASCII, and the placeholder label
    # reads "...gravity allocation on real FAO margins...", so '%REAL%' matched
    # every placeholder row as well. On a database with real data that was
    # invisible (no placeholder rows exist to miscount), but on a fresh clone
    # it reported 4,446 real and 4,446 placeholder rows and failed.
    real = q(conn, "SELECT COUNT(*) n FROM raw_comtrade_trade "
                   "WHERE provenance LIKE 'REAL -%'")["n"][0]
    fake = q(conn, "SELECT COUNT(*) n FROM raw_comtrade_trade "
                   "WHERE provenance LIKE 'STRUCTURAL PLACEHOLDER%'")["n"][0]
    if real > 0:
        assert fake == 0, (
            f"{fake} placeholder rows mixed in with {real} real ones. "
            "Either pull the missing streams or narrow SPECIES_LIST.")


def test_species_streams_use_distinct_hs_codes(conn):
    """A stream reusing another's HS code would mean the same hides counted
    twice. 4101 must appear under bovine only, 4102 under ovine only."""
    d = q(conn, "SELECT DISTINCT species, hs_code FROM raw_comtrade_trade")
    for code, sp in [("4101", "bovine"), ("4102", "ovine"), ("4103", "other")]:
        owners = set(d[d["hs_code"] == code]["species"])
        assert owners <= {sp}, f"HS {code} appears under {owners}, expected {sp}"


def test_panel_imbalance_is_small(conn):
    """The panel is mildly unbalanced by design: a few borderline countries
    fall under the negligible-pool floor in some draws, so they are dropped
    rather than reported on a pool that barely exists. What must not happen
    is wholesale churn, which would mean the floor is mis-set."""
    d = q(conn, "SELECT draw, species, COUNT(DISTINCT country) n "
                "FROM simulation_results GROUP BY draw, species")
    spread = (d["n"].max() - d["n"].min()) / d["n"].max()
    assert spread < 0.15, f"panel membership varies by {spread:.0%} across draws"


def test_core_countries_present_in_every_draw(conn):
    """The large producers must never drop out."""
    n_draws = q(conn, "SELECT COUNT(DISTINCT draw) n FROM simulation_results "
                      "WHERE species='bovine'")["n"][0]
    d = q(conn, "SELECT country, COUNT(DISTINCT draw) n FROM simulation_results "
                "WHERE species='bovine' GROUP BY country")
    core = ["China", "India", "Brazil", "USA", "Italy", "Pakistan", "Turkiye"]
    short = d[d["country"].isin(core) & (d["n"] < n_draws)]
    assert len(short) == 0, f"core countries missing from some draws: {short.to_dict()}"


def test_self_origin_present_for_split_origins(conn):
    """India is split into buffalo and cattle sub-origins and so has no
    column of its own in the origin matrix. Its self-origin share must be the
    sum of those columns, not NaN."""
    d = q(conn, "SELECT country, self_origin_share FROM simulation_results "
                "WHERE self_origin_share IS NULL")
    assert len(d) == 0, f"null self-origin for: {sorted(set(d['country']))}"


def test_enough_draws_for_an_interval(conn):
    n = q(conn, "SELECT COUNT(DISTINCT draw) n FROM simulation_results")["n"][0]
    assert n >= 30, f"only {n} draws; a 90% interval needs more"


# --- cross-checks ---------------------------------------------------------

def test_sklearn_agrees_with_ols(conn):
    """Part 3's agreement check, as a test rather than a printout."""
    import regression as R
    from sklearn.linear_model import LinearRegression
    d = q(conn, "SELECT * FROM simulation_results WHERE species='bovine'")
    d["interaction"] = d["input_slaughter_zabiha"] * d["self_origin_share"]
    cols = ["input_slaughter_zabiha", "self_origin_share", "interaction"]
    X, y = d[cols].to_numpy(), d["zabiha_probability"].to_numpy()
    sk = LinearRegression().fit(X, y)
    ols = R.ols(np.column_stack([np.ones(len(d)), X]), y, ["const"] + cols)
    assert np.allclose(np.r_[sk.intercept_, sk.coef_], ols["beta"], atol=1e-8)


def test_mixing_identity_recovered(conn):
    """The interaction term should sit near 1 and the main effect near 0.
    If this breaks, the solver has drifted from proportional mixing."""
    import regression as R
    d = q(conn, "SELECT * FROM simulation_results WHERE species='bovine'")
    d["interaction"] = d["input_slaughter_zabiha"] * d["self_origin_share"]
    cols = ["input_slaughter_zabiha", "self_origin_share", "interaction"]
    r = R.ols(np.column_stack([np.ones(len(d)), d[cols].to_numpy()]),
              d["zabiha_probability"].to_numpy(), ["const"] + cols)
    assert 0.8 < r["beta"][3] < 1.2, f"interaction = {r['beta'][3]:.3f}, expected ~1"
    assert abs(r["beta"][1]) < 0.1, f"main effect = {r['beta'][1]:.3f}, expected ~0"


def test_validation_actuals_are_not_model_inputs(conn):
    """actual_Msqft must come from FAO, never from the model. Guards against
    someone accidentally making the validation circular."""
    import real_data as RD
    d = q(conn, "SELECT country, actual_Msqft FROM validation")
    for _, r in d.iterrows():
        assert np.isclose(r["actual_Msqft"],
                          RD.LEATHER_OUTPUT_MSQFT_2015[r["country"]])


def test_validation_rank_correlation_holds(conn):
    """Threshold is 0.60, not the 0.85 this test first carried.

    The 0.85 was calibrated against the GRAVITY structure, which scored 0.957
    -- but that score was partly circular: gravity_flows weights importers by
    FAO published leather output, the very series validate() then compares
    against. The structure had the answer built into it.

    With a real UN Comtrade panel the trade network is independent of FAO
    leather output, so the comparison is genuinely out-of-sample for the first
    time, and it scores ~0.70. That is the honest number and it is what this
    threshold now guards."""
    from scipy import stats
    d = q(conn, "SELECT predicted_Msqft, actual_Msqft FROM validation")
    rho, p = stats.spearmanr(d["predicted_Msqft"], d["actual_Msqft"])
    assert rho > 0.60 and p < 0.01, f"validation degraded: rho={rho:.3f}, p={p:.4g}"


def test_gravity_fallback_is_flagged_as_circular(conn):
    """Guard against quietly re-reporting the inflated figure: if the trade
    rows are the gravity placeholder, the validation is NOT out-of-sample."""
    # Only the BOVINE stream matters here: validate() runs on bovine flows and
    # compares against FAO leather output. Placeholder ovine/other streams do
    # not make the bovine validation circular.
    prov = q(conn, "SELECT DISTINCT provenance FROM raw_comtrade_trade "
                   "WHERE species = 'bovine'")["provenance"]
    circular = any("PLACEHOLDER" in p for p in prov)
    from scipy import stats
    d = q(conn, "SELECT predicted_Msqft, actual_Msqft FROM validation")
    rho = stats.spearmanr(d["predicted_Msqft"], d["actual_Msqft"])[0]
    if circular:
        assert rho > 0.85, "placeholder run should score high -- by construction"
    else:
        assert rho > 0.60


def test_fao_mass_matches_pieces_times_weight(conn):
    d = q(conn, "SELECT pieces_millions, kg_per_piece, mass_kg FROM raw_fao_hides")
    assert np.allclose(d["mass_kg"], d["pieces_millions"] * 1e6 * d["kg_per_piece"])


def test_india_split_conserves_mass(conn):
    d = q(conn, "SELECT country, mass_kg FROM hides_by_species "
                "WHERE species='bovine' AND country LIKE 'India%'").set_index("country")
    parts = d.loc[["India (buffalo)", "India (cattle)"], "mass_kg"].sum()
    assert np.isclose(parts, d.loc["India", "mass_kg"], rtol=1e-6)


def test_asymmetry_share_is_a_fraction(conn):
    d = q(conn, "SELECT COUNT(*) n FROM trade_reconciled "
                "WHERE asymmetry_share < 0 OR asymmetry_share > 1")
    assert d["n"][0] == 0


def test_no_column_claims_to_be_a_mirror_leg(conn):
    """The old importer_value/exporter_value pair implied this table held both
    declarations of each flow. It never did -- the mirror blend happens in
    fetch_comtrade.py and only one number survives. Those names made query 1
    read as a mirror check that was really measuring one-way trade."""
    cols = {c.name for c in q(conn, "PRAGMA table_info(trade_reconciled)").itertuples()}
    assert "exporter_value" not in cols and "gap_share" not in cols, (
        "misleading legacy column names are back")
    assert {"flow_kg", "reverse_flow_kg", "asymmetry_share"} <= cols


def test_exports_match_the_database(conn):
    """exports/ once went stale while the database moved on, so a dashboard
    built from it would have shown placeholder-era numbers. This fails if the
    CSVs drift from the tables again."""
    import pandas as _pd
    exports = ROOT / "exports"
    if not exports.exists():
        pytest.skip("exports/ not generated yet")
    for name in ["simulation_results", "input_importance", "validation"]:
        f = exports / f"{name}.csv"
        if not f.exists():
            pytest.fail(f"exports/{name}.csv missing - run scripts/export_tableau.py")
        csv = _pd.read_csv(f)
        db = q(conn, f"SELECT * FROM {name}")
        assert len(csv) == len(db), (
            f"exports/{name}.csv has {len(csv)} rows, database has {len(db)}. "
            "Stale export - run scripts/export_tableau.py")
    imp_csv = _pd.read_csv(exports / "input_importance.csv").set_index("input")
    imp_db = q(conn, "SELECT * FROM input_importance").set_index("input")
    for term in imp_db.index:
        assert abs(imp_csv.loc[term, "std_coefficient"]
                   - imp_db.loc[term, "std_coefficient"]) < 1e-6, (
            f"exports/input_importance.csv disagrees with the database on "
            f"'{term}' - stale export")
