"""
build_catalog.py -- data catalog, glossary and lineage -> docs/data-catalog.xlsx

The guide suggested emitting a blank draft CSV and filling the descriptions by
hand. The descriptions are written here instead, in DESCRIPTIONS below, so the
catalog is reproducible: rerun after a schema change and the documentation
regenerates rather than drifting. Any field with no entry comes out blank and
is reported, which is what the completeness test in tests/ checks.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "leather.db"
OWNER = "Bilal Malik"

FAO = "FAO / ICT, via International Council of Tanners statistics page"
GRAV = ("Gravity allocation: importers weighted by FAO published tanning "
        "capacity, exporters by FAO published hide production")
MC = "Monte Carlo draw over slaughter priors and processing yields"

# (description, source, transformation, quality_check)
DESCRIPTIONS = {
    ("raw_fao_hides", "country"): ("Producing country as named by FAO/ICT", FAO, "none - as published", "ref_countries join"),
    ("raw_fao_hides", "pieces_millions"): ("Hides or skins produced, millions of pieces, 2015", FAO, "none - as published", "non-negative"),
    ("raw_fao_hides", "species"): ("bovine, ovine or goat", FAO, "assigned from the source table the row came from", "ref_species join"),
    ("raw_fao_hides", "year"): ("Reference year of the FAO figure", FAO, "constant 2015", "none"),
    ("raw_fao_hides", "kg_per_piece"): ("Mean green hide/skin weight used to convert pieces to mass", "ref_species assumption", "lookup from ref_species", "between 1 and 30"),
    ("raw_fao_hides", "mass_kg"): ("Raw hide production in kg", "derived", "pieces_millions * 1e6 * kg_per_piece", "non-negative"),
    ("raw_fao_hides", "source"): ("Citation string for the published figure", FAO, "constant", "non-empty"),
    ("raw_fao_hides", "provenance"): ("Whether the row is real published data or a model placeholder", "pipeline", "constant per load", "non-empty"),
    ("raw_fao_hides", "loaded_at"): ("UTC timestamp of the load that wrote this row", "pipeline", "datetime.now(timezone.utc)", "non-empty"),

    ("raw_comtrade_trade", "reporter"): ("Importing country", GRAV, "none", "ref_countries join"),
    ("raw_comtrade_trade", "partner"): ("Exporting (partner) country", GRAV, "none", "ref_countries join"),
    ("raw_comtrade_trade", "net_weight_kg"): ("Bilateral flow mass in kg", GRAV, "matrix cell converted to tidy rows; zero cells dropped", "positive"),
    ("raw_comtrade_trade", "species"): ("Species stream: bovine, ovine or other. HS separates these at the heading level.", "pipeline", "assigned per stream", "in (bovine, ovine, other)"),
    ("trade_reconciled", "species"): ("Species stream, carried from raw", "pipeline", "carried from raw", "in (bovine, ovine, other)"),
    ("simulation_results", "species"): ("Species stream this row's pool belongs to", "pipeline", "assigned per stream", "in (bovine, ovine, other)"),
    ("raw_comtrade_trade", "stage"): ("Chain stage: raw, semi or finished", "pipeline", "assigned per matrix", "in ref_hs_codes.stage"),
    ("raw_comtrade_trade", "hs_code"): ("HS 4-digit heading for this stage", "pipeline", "raw=4101, semi=4104, finished=4107", "every code maps to ref_hs_codes"),
    ("raw_comtrade_trade", "year"): ("Reference year", "pipeline", "constant 2015 to match the FAO endowment", "none"),
    ("raw_comtrade_trade", "provenance"): ("REAL Comtrade pull, or STRUCTURAL PLACEHOLDER. Read this before citing any flow.", "pipeline", "set by whether data/comtrade_flow_*.csv exists", "non-empty"),
    ("raw_comtrade_trade", "loaded_at"): ("UTC timestamp of the load", "pipeline", "datetime.now(timezone.utc)", "non-empty"),

    ("trade_reconciled", "reporter"): ("Importing country", GRAV, "none", "ref_countries join"),
    ("trade_reconciled", "partner"): ("Exporting country", GRAV, "none", "ref_countries join"),
    ("trade_reconciled", "flow_kg"): ("Bilateral flow mass in kg, already mirror-reconciled upstream by model/fetch_comtrade.py", "UN Comtrade (both legs, geometric mean)", "blended before load", "positive"),
    ("trade_reconciled", "reverse_flow_kg"): ("Mass flowing the OPPOSITE way on this route (partner imports from reporter). A different trade flow, not the other declaration of this one.", "UN Comtrade", "transpose of the flow matrix", "non-negative"),
    ("trade_reconciled", "asymmetry_share"): ("How one-way this route is: 1.0 = trade in one direction only, 0.0 = balanced both ways. NOT a mirror discrepancy.", "derived", "|flow - reverse| / larger of the two", "between 0 and 1"),
    ("trade_reconciled", "reconciled_kg"): ("The flow mass the model uses, equal to flow_kg", "derived", "carried from flow_kg; the mirror blend happened in fetch_comtrade.py", "positive"),
    ("trade_reconciled", "stage"): ("Chain stage", "pipeline", "carried from raw", "in ref_hs_codes.stage"),
    ("trade_reconciled", "hs_code"): ("HS heading", "pipeline", "carried from raw", "maps to ref_hs_codes"),
    ("trade_reconciled", "year"): ("Reference year", "pipeline", "carried from raw", "none"),
    ("trade_reconciled", "provenance"): ("Real or placeholder, carried from raw", "pipeline", "carried from raw", "non-empty"),
    ("trade_reconciled", "loaded_at"): ("UTC timestamp of the load", "pipeline", "carried from raw", "non-empty"),

    ("hides_by_species", "country"): ("Producing country, or an India sub-origin", FAO, "India bovine split into buffalo and cattle rows", "non-empty"),
    ("hides_by_species", "species"): ("bovine, ovine or goat", FAO, "carried from raw", "in ref_species"),
    ("hides_by_species", "year"): ("Reference year", FAO, "carried from raw", "none"),
    ("hides_by_species", "pieces_millions"): ("Pieces produced, millions", FAO, "India rows multiplied by the 62/38 buffalo/cattle head share", "non-negative"),
    ("hides_by_species", "mass_kg"): ("Hide mass in kg", "derived", "pieces * 1e6 * kg_per_piece, India rows split", "non-negative"),
    ("hides_by_species", "provenance"): ("Real FAO figure, or derived India split", "pipeline", "set per row", "non-empty"),
    ("hides_by_species", "loaded_at"): ("UTC timestamp of the load", "pipeline", "carried from raw", "non-empty"),

    ("simulation_results", "draw"): ("Monte Carlo draw index, 0-59", MC, "loop counter", "non-negative"),
    ("simulation_results", "country"): ("Country whose pool this row describes", "pipeline", "none", "ref_countries join"),
    ("simulation_results", "input_slaughter_zabiha"): ("L1: effective zabiha share at slaughter in this country for this draw", MC, "(1 - fallen_stock) * zabiha_share * jafari_factor, each drawn from a Beta at its confidence tier", "between 0 and 1"),
    ("simulation_results", "zabiha_probability"): ("L2: zabiha share of this country's finished-leather pool after trade mixing", MC, "Leontief origin shares weighted by each origin's effective zabiha rate", "between 0 and 1"),
    ("simulation_results", "self_origin_share"): ("Share of this country's finished pool that is its own hide. For split origins such as India it is the SUM of the sub-origin columns.", MC, "diagonal of the finished-stage origin matrix, summing sub-origins", "between 0 and 1, never null"),
    ("simulation_results", "pool_kg"): ("Finished-leather pool mass for this country in this draw, kg", MC, "model output", "positive"),
    ("simulation_results", "loaded_at"): ("UTC timestamp of the load", "pipeline", "datetime.now(timezone.utc)", "non-empty"),

    ("model_inputs", "parameter"): ("Origin the prior applies to; India is split into buffalo and cattle", "analyst estimate", "none", "non-empty"),
    ("model_inputs", "zabiha_share"): ("Assumed share of national slaughter throughput in plants running halal slaughter", "analyst estimate, not a published measurement", "none", "between 0 and 1"),
    ("model_inputs", "jafari_factor"): ("Assumed share of that halal slaughter meeting Ja'fari conditions", "analyst estimate", "none", "between 0 and 1"),
    ("model_inputs", "fallen_stock"): ("Assumed share of hides from animals that died un-slaughtered (mayta)", "analyst estimate", "none", "between 0 and 1"),
    ("model_inputs", "muslim_majority"): ("1 if the origin is a Muslim-majority jurisdiction", "reference", "none", "0 or 1"),
    ("model_inputs", "confidence"): ("high, medium or low - drives the Monte Carlo spread for this parameter", "analyst judgement", "none", "in (high, medium, low)"),
    ("model_inputs", "effective"): ("(1 - fallen_stock) * zabiha_share * jafari_factor", "derived", "product of the three above", "between 0 and 1"),
    ("model_inputs", "note"): ("Stated basis for the estimate", "analyst", "none", "none"),
    ("model_inputs", "loaded_at"): ("UTC timestamp of the load", "pipeline", "datetime.now(timezone.utc)", "non-empty"),

    ("validation", "country"): ("Country compared against published leather output", FAO, "none", "ref_countries join"),
    ("validation", "predicted_Msqft"): ("Model's predicted finished-leather pool, million sq ft", "model output", "pool_kg * 45/20 / 1e6", "positive"),
    ("validation", "actual_Msqft"): ("FAO published leather output, million sq ft, 2015. NEVER an input to the model.", FAO, "none - as published", "positive"),
    ("validation", "ratio"): ("predicted / actual", "derived", "division", "positive"),
    ("validation", "log_err"): ("Natural log of the ratio", "derived", "log(ratio)", "finite"),
    ("validation", "loaded_at"): ("UTC timestamp of the load", "pipeline", "datetime.now(timezone.utc)", "non-empty"),

    ("input_importance", "input"): ("Regression term: a model input or an interaction between two", "scripts/sklearn_regression.py", "none", "non-empty"),
    ("input_importance", "std_coefficient"): ("Standardized coefficient: effect on the output of a 1 SD change in this input, in SD of the output", "scikit-learn LinearRegression on standardized features", "StandardScaler then OLS", "finite"),
    ("input_importance", "abs_importance"): ("Absolute value of the standardized coefficient, for ranking", "derived", "abs()", "non-negative"),
    ("input_importance", "raw_coefficient"): ("Coefficient on the untransformed scale, interpretable in probability units", "scikit-learn LinearRegression on raw features", "none", "finite"),
    ("input_importance", "p_value"): ("Two-sided p-value from the independent OLS implementation", "model/regression.py", "t-test on the coefficient", "between 0 and 1"),
    ("input_importance", "r2_full_model"): ("R-squared of the full three-term model", "derived", "sklearn .score()", "between 0 and 1"),
    ("input_importance", "cv_r2"): ("Mean 5-fold cross-validated R-squared, guarding against overfit", "derived", "cross_val_score, KFold(5, shuffled)", "between 0 and 1"),

    ("ref_hs_codes", "hs_code"): ("HS heading, 4 or 6 digit", "WCO Harmonized System", "none", "unique"),
    ("ref_hs_codes", "description"): ("Plain-language meaning of the heading", "WCO Harmonized System", "none", "non-empty"),
    ("ref_hs_codes", "stage"): ("raw, semi, finished, component, downstream or excluded", "analyst mapping", "none", "non-empty"),
    ("ref_hs_codes", "species"): ("Species the heading covers", "analyst mapping", "none", "non-empty"),
    ("ref_hs_codes", "in_mass_balance"): ("1 if the heading enters the hide mass balance", "analyst mapping", "downstream and excluded headings are 0", "0 or 1"),
    ("ref_hs_codes", "note"): ("Known limitation of the heading", "analyst", "none", "none"),

    ("ref_species", "species"): ("Species key used across the model", "analyst mapping", "none", "unique"),
    ("ref_species", "faostat_item"): ("Matching FAOSTAT item name and code", "FAOSTAT", "none", "non-empty"),
    ("ref_species", "kg_per_piece"): ("Mean green weight per piece", "FAO compendium ratio", "none", "positive"),
    ("ref_species", "share_of_world_leather"): ("Species share of world leather output", FAO, "none", "between 0 and 1"),
    ("ref_species", "assumption"): ("Basis for the per-piece weight", "analyst", "none", "non-empty"),

    ("ref_zabiha_assumptions", "origin"): ("Origin the assumption applies to", "analyst estimate", "none", "unique"),
    ("ref_zabiha_assumptions", "zabiha_share"): ("Halal-certified slaughter throughput share", "analyst estimate", "none", "between 0 and 1"),
    ("ref_zabiha_assumptions", "jafari_factor"): ("Share meeting Ja'fari conditions", "analyst estimate", "none", "between 0 and 1"),
    ("ref_zabiha_assumptions", "fallen_stock"): ("Share dying un-slaughtered", "analyst estimate", "none", "between 0 and 1"),
    ("ref_zabiha_assumptions", "effective_zabiha"): ("Product of the three, rounded", "derived", "product", "between 0 and 1"),
    ("ref_zabiha_assumptions", "muslim_majority"): ("1 if Muslim-majority jurisdiction", "reference", "none", "0 or 1"),
    ("ref_zabiha_assumptions", "confidence"): ("Confidence tier driving Monte Carlo spread", "analyst judgement", "none", "in (high, medium, low)"),
    ("ref_zabiha_assumptions", "basis"): ("Stated reason for the estimate", "analyst", "none", "non-empty"),

    ("ref_countries", "country"): ("Country name used throughout this database", "analyst mapping", "none", "unique"),
    ("ref_countries", "in_fao_hides"): ("Whether FAO publishes hide production for it", FAO, "membership test", "0 or 1"),
    ("ref_countries", "in_fao_leather_output"): ("Whether FAO publishes leather output for it", FAO, "membership test", "0 or 1"),
    ("ref_countries", "is_transit"): ("Entrepot: endowment forced to zero so flows resolve to true origins", "analyst mapping", "membership test", "0 or 1"),
    ("ref_countries", "chain_entry_rate"): ("Share of hides reaching a tannery rather than landfill", "industry reporting", "lookup with 0.60 global fallback", "between 0 and 1"),
    ("ref_countries", "has_zabiha_prior"): ("Whether a specific prior exists, as opposed to the fallback", "pipeline", "membership test", "0 or 1"),
    ("ref_countries", "name_note"): ("How FAO and Comtrade differ in naming this country", "analyst", "none", "none"),

    ("ref_enduse", "sector"): ("End-use sector", "UKLF/ICT 2015", "none", "unique"),
    ("ref_enduse", "share_of_leather"): ("Sector share of world leather consumption", "UKLF/ICT 2015", "none", "between 0 and 1"),
    ("ref_enduse", "m2_per_unit"): ("Hide-equivalent square metres per leather-bearing unit", "analyst estimate", "none", "positive"),
    ("ref_enduse", "penetration"): ("Share of units carrying any leather", "analyst estimate", "none", "between 0 and 1"),
    ("ref_enduse", "genuine_share"): ("Share of leather-bearing units whose leather is genuine, not synthetic", "analyst estimate", "none", "between 0 and 1"),
    ("ref_enduse", "source"): ("Provenance of the row", "analyst", "none", "non-empty"),
}

GLOSSARY = [
    ("Zabiha", "Slaughter performed according to Islamic requirements. In this model the fiqh reference is the rulings of Sayyid Sistani."),
    ("Najis / Tahir", "Ritually impure / ritually pure. Leather from an animal not slaughtered Islamically is najis; it is treated as tahir where the probability of zabiha origin is not so weak that sensible people would disregard it."),
    ("Mayta", "An animal that died without valid slaughter. Fallen stock is mayta by definition, regardless of slaughter method, which is why the fallen_stock parameter exists separately."),
    ("Ja'fari factor", "Share of halal-certified slaughter plausibly meeting Ja'fari (Twelver Shi'a) conditions: Muslim slaughterer, tasmiya, qibla orientation, severance of the four vessels, animal alive at the cut."),
    ("Mirror reconciliation", "Blending the two declarations of one bilateral flow. Importer and exporter legs routinely disagree by 10-30%; the geometric mean is used because the discrepancy is multiplicative."),
    ("Species disaggregation", "Splitting the hide pool by animal. HS cannot separate buffalo from cattle (4101 and 4104 both read 'bovine including buffalo'), so the split is done on the supply side from FAO head counts."),
    ("Zabiha share", "Share of a country's slaughter THROUGHPUT occurring in plants running halal slaughter - not the share of meat sold as halal. Hides are an unsegregated byproduct, so plant certification is the correct unit."),
    ("HS Chapter 41", "Harmonized System chapter covering raw hides, skins and leather. Headings 4101-4115. The three chain stages are raw, tanned/crust, and finished."),
    ("Monte Carlo draw", "One sampled scenario. Each draw redraws every slaughter parameter from a Beta at its confidence tier and perturbs processing yields, then reruns the whole model."),
    ("Leontief inverse", "(I - A)^-1, which resolves re-export cycles. Its Neumann series is literally 'mass that went abroad and came back k times', which single-hop attribution gets wrong."),
    ("Chain entry rate", "Share of hides produced that reach a tannery rather than landfill. Roughly 40% of world hides are never tanned, and recovery is systematically higher in the Americas and Europe than in Africa and South Asia."),
    ("L1 / L2 / L3", "The three levels: L1 slaughter country, L2 tanning country (whose pool the model computes), L3 label country (what the product says)."),
    ("Proportional mixing", "Once hides are in the soaking drum a tannery cannot distinguish origins, and exports draw from the same pool as domestic use. The core behavioural assumption."),
    ("Provenance", "Column on every raw table stating whether the row is real published data or a structural placeholder. Read before citing any figure."),
]

LINEAGE = [
    ("raw_fao_hides", "(external) FAO / ICT published statistics", "raw", "Loaded as published; pieces converted to mass via ref_species"),
    ("raw_comtrade_trade", "(external) UN Comtrade, OR gravity allocation on FAO margins", "raw", "Check the provenance column - placeholder unless a real pull has been run"),
    ("ref_hs_codes", "WCO Harmonized System", "reference", "Hand-maintained"),
    ("ref_species", "FAOSTAT item list + FAO compendium", "reference", "Hand-maintained"),
    ("ref_countries", "Analyst mapping across FAO and Comtrade naming", "reference", "Hand-maintained"),
    ("ref_zabiha_assumptions", "Analyst estimates", "reference", "Hand-maintained; the dominant driver of results"),
    ("ref_enduse", "UKLF/ICT 2015 + analyst coefficients", "reference", "Hand-maintained"),
    ("trade_reconciled", "raw_comtrade_trade", "cleaned", "Mirror reconciliation; gap_share and reconciled_kg computed"),
    ("hides_by_species", "raw_fao_hides + ref_species", "cleaned", "India bovine split into buffalo and cattle sub-origins"),
    ("simulation_results", "trade_reconciled + hides_by_species + ref_zabiha_assumptions", "results", "60 Monte Carlo draws through the Leontief origin solver"),
    ("model_inputs", "ref_zabiha_assumptions", "results", "Snapshot of the priors each run used"),
    ("validation", "simulation_results + FAO published leather output", "results", "Out-of-sample check: actual_Msqft is never a model input"),
    ("input_importance", "simulation_results", "results", "scikit-learn standardized coefficients (scripts/sklearn_regression.py)"),
    ("data_catalog", "all tables", "metadata", "Regenerated by scripts/build_catalog.py"),
]


def main() -> None:
    conn = sqlite3.connect(DB)
    tables = pd.read_sql(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT IN ('data_catalog') ORDER BY name", conn)["name"]

    rows = []
    for t in tables:
        for col in pd.read_sql(f"PRAGMA table_info({t})", conn).itertuples():
            d, s, tr, q = DESCRIPTIONS.get((t, col.name), ("", "", "", ""))
            rows.append({"table_name": t, "field": col.name,
                         "data_type": col.type or "TEXT", "description": d,
                         "source": s, "transformation": tr,
                         "quality_check": q, "owner": OWNER})
    catalog = pd.DataFrame(rows)

    missing = catalog[catalog["description"] == ""]
    (ROOT / "docs").mkdir(exist_ok=True)
    catalog.to_csv(ROOT / "docs" / "data_catalog_draft.csv", index=False)

    with pd.ExcelWriter(ROOT / "docs" / "data-catalog.xlsx", engine="openpyxl") as xl:
        catalog.to_excel(xl, sheet_name="Catalog", index=False)
        pd.DataFrame(GLOSSARY, columns=["Term", "Definition"]).to_excel(
            xl, sheet_name="Glossary", index=False)
        pd.DataFrame(LINEAGE, columns=["Table", "Built from", "Layer", "Notes"]).to_excel(
            xl, sheet_name="Lineage", index=False)
        for sheet, widths in [("Catalog", [22, 24, 10, 60, 40, 50, 30, 14]),
                              ("Glossary", [24, 110]),
                              ("Lineage", [24, 46, 12, 70])]:
            ws = xl.sheets[sheet]
            for i, w in enumerate(widths):
                ws.column_dimensions[chr(65 + i)].width = w
            ws.freeze_panes = "A2"

    catalog.to_sql("data_catalog", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    print(f"docs/data-catalog.xlsx  -> {len(catalog)} fields across {len(tables)} tables")
    print(f"  Glossary: {len(GLOSSARY)} terms   Lineage: {len(LINEAGE)} tables")
    if len(missing):
        print(f"  UNDOCUMENTED ({len(missing)}): "
              f"{list(missing['table_name'] + '.' + missing['field'])}")
    else:
        print("  Every field documented.")


if __name__ == "__main__":
    main()
