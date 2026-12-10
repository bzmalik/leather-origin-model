"""
load_db.py -- build data/leather.db in raw / reference / cleaned / results layers.

Adapted from the build guide to the functions this model actually has.
The guide assumed fetch_comtrade() and fetch_faostat() already return data.
They do not yet: FAOSTAT and Comtrade are both refused by this environment's
egress proxy. So this loader is wired to what is real today and leaves a
single switch for when the real pull is available.

  raw_fao_hides        REAL. FAO/ICT published hide and skin production.
  raw_comtrade_trade   STRUCTURAL PLACEHOLDER unless a real pull is present.
                       Every row carries a provenance column saying which.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

import leather_origin_model as L          # noqa: E402
import real_data as RD                    # noqa: E402
import real_tests as RT                   # noqa: E402

DB = ROOT / "data" / "leather.db"
LOADED_AT = datetime.now(timezone.utc).isoformat()

# If a real Comtrade pull exists (produced by model/fetch_comtrade.py),
# the loader uses it and stamps provenance accordingly.
STAGES = ("raw", "semi", "finished")
# "other" (HS 4103/4106/4113) is goat PLUS reptile and swine, while the FAO
# endowment for it is goat only. The mismatch is recorded in provenance
# rather than silently ignored.
# Bovine only: it is ~65% of world leather and the only stream with a real
# Comtrade pull behind it. Loading ovine/other would put gravity placeholders
# in the database next to real data. To add them later, pull their HS codes
# with model/fetch_comtrade.py (SPECIES there) and widen this tuple to
# ("bovine", "ovine", "other") -- the loader already handles all three.
SPECIES_LIST = ("bovine",)
SPECIES_ENDOWMENT = {"bovine": "bovine", "ovine": "ovine", "other": "goat"}


def comtrade_files(species):
    """Species-specific filenames, falling back to the original bovine names."""
    f = {st: ROOT / f"data/comtrade_flow_{species}_{st}.csv" for st in STAGES}
    if species == "bovine" and not all(p.exists() for p in f.values()):
        f = {st: ROOT / f"data/comtrade_flow_{st}.csv" for st in STAGES}
    return f


def have_real(species):
    return all(p.exists() for p in comtrade_files(species).values())


COMTRADE_FILES = comtrade_files("bovine")
HAVE_REAL_TRADE = have_real("bovine")


def long_form(M: pd.DataFrame, stage: str, hs: str, provenance: str,
              species: str = "bovine") -> pd.DataFrame:
    """Matrix -> tidy rows, which is the shape a database wants."""
    d = M.stack().rename("net_weight_kg").reset_index()
    d.columns = ["reporter", "partner", "net_weight_kg"]
    d = d[d["net_weight_kg"] > 0].copy()
    d["stage"] = stage
    d["species"] = species
    d["hs_code"] = hs
    d["year"] = 2015
    d["provenance"] = provenance
    d["loaded_at"] = LOADED_AT
    return d


def main() -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    countries = RT.countries()

    # ---------- RAW: FAO hide production (real) --------------------------
    # Prefer the FAOSTAT API pull when model/fetch_faostat.py has been run;
    # fall back to the hand-transcribed FAO/ICT tables in real_data.py.
    faostat_csv = ROOT / "data" / "faostat_slaughter.csv"
    USE_FAOSTAT_API = faostat_csv.exists()
    raw_live = pd.concat([
        pd.DataFrame({"country": s.index, "pieces_millions": s.values,
                      "species": sp, "year": 2015})
        for sp, s in [("bovine", RD.BOVINE_PIECES_2015),
                      ("ovine", RD.OVINE_PIECES_2015),
                      ("goat", RD.GOAT_PIECES_2015)]
    ], ignore_index=True)
    raw_live["kg_per_piece"] = raw_live["species"].map(RD.KG_PER_PIECE)
    raw_live["mass_kg"] = raw_live["pieces_millions"] * 1e6 * raw_live["kg_per_piece"]
    if USE_FAOSTAT_API:
        fao = pd.read_csv(faostat_csv)
        api = (fao.groupby(["country", "species"], as_index=False)
                  .agg(head=("head", "sum"), mass_kg=("mass_kg", "sum")))
        api["year"] = int(fao["year"].iloc[0])
        api["pieces_millions"] = api["head"] / 1e6
        api["kg_per_piece"] = api["mass_kg"] / api["head"].replace(0, np.nan)
        api["source"] = "FAOSTAT API, domain QCL, element 5320 (slaughtered head)"
        api["provenance"] = "REAL - FAOSTAT API"
        raw_live = api[["country", "pieces_millions", "species", "year",
                        "kg_per_piece", "mass_kg", "source", "provenance"]]
    else:
        raw_live["source"] = RD.SOURCE
        raw_live["provenance"] = ("REAL - FAO/ICT published statistics "
                                  "(hand-transcribed; run model/fetch_faostat.py "
                                  "to use the FAOSTAT API instead)")
    raw_live["loaded_at"] = LOADED_AT
    raw_live.to_sql("raw_fao_hides", conn, if_exists="replace", index=False)

    # ---------- RAW: trade, one stream per species -----------------------
    HS_OF = {
        "bovine": {"raw": "4101", "semi": "4104", "finished": "4107"},
        "ovine":  {"raw": "4102", "semi": "4105", "finished": "4112"},
        # 4113 stands for the finished "other" group (4113/4114/4115), which
        # the fetch pulls together. It must be a single code that exists in
        # ref_hs_codes, or the reference-integrity test fails.
        "other":  {"raw": "4103", "semi": "4106", "finished": "4113"},
    }
    all_raw, all_rec, flows_by_species, prov_by_species = [], [], {}, {}

    for species in SPECIES_LIST:
        endow_sp = SPECIES_ENDOWMENT[species]
        if have_real(species):
            prov = f"REAL - UN Comtrade API, HS Chapter 41 ({species})"
            flows = {st: pd.read_csv(p, index_col=0)
                       .reindex(index=countries, columns=countries).fillna(0.0)
                     for st, p in comtrade_files(species).items()}
        else:
            prov = (f"STRUCTURAL PLACEHOLDER ({species}) - gravity allocation on "
                    f"real FAO margins; NOT UN Comtrade. Run model/fetch_comtrade.py.")
            dom_sp = RD.domestic_hide_mass(endow_sp).reindex(countries).fillna(0.0)
            out_sp = RD.LEATHER_OUTPUT_MSQFT_2015.reindex(countries).fillna(5.0)
            flows = RT.gravity_flows(countries, dom_sp, out_sp)
        if species == "other":
            prov += (" | SCOPE NOTE: HS 4103/4106/4113 covers goat, reptile and "
                     "swine, while the FAO endowment is goat only.")
        flows_by_species[species] = flows
        prov_by_species[species] = prov

        for st, M in flows.items():
            all_raw.append(long_form(M, st, HS_OF[species][st], prov, species))
            # NOTE ON WHAT THIS COLUMN IS.
            # True mirror reconciliation (importer leg vs exporter leg of the
            # SAME flow) happens upstream in model/fetch_comtrade.py, which
            # blends the two legs by geometric mean. By the time the matrix
            # reaches here there is only one number per pair, so the legs
            # cannot be recovered.
            # M.T gives the flow in the OPPOSITE direction (what the partner
            # imports from the reporter) -- a different trade flow, not the
            # other declaration of this one. Calling it "exporter_value" made
            # query 1 read as a mirror check when it was really measuring
            # bilateral asymmetry, and showed gap_share = 1.00 for every large
            # one-way flow, which looked alarming and meant nothing.
            rec = long_form(M, st, HS_OF[species][st], prov, species).rename(
                columns={"net_weight_kg": "flow_kg"})
            reverse = M.T.stack()
            rec["reverse_flow_kg"] = [float(reverse.get((r, p), 0.0))
                                      for r, p in zip(rec["reporter"], rec["partner"])]
            all_rec.append(rec)

    raw_trade = pd.concat(all_raw, ignore_index=True)
    raw_trade.to_sql("raw_comtrade_trade", conn, if_exists="replace", index=False)

    trade_reconciled = pd.concat(all_rec, ignore_index=True)
    mx = trade_reconciled[["flow_kg", "reverse_flow_kg"]].max(axis=1)
    # 1.0 = entirely one-way trade; 0.0 = perfectly balanced both ways.
    trade_reconciled["asymmetry_share"] = (
        (trade_reconciled["flow_kg"]
         - trade_reconciled["reverse_flow_kg"]).abs() / mx.replace(0, np.nan)
    ).fillna(0.0).round(4)
    # Already mirror-reconciled upstream; carried through under a clear name.
    trade_reconciled["reconciled_kg"] = trade_reconciled["flow_kg"]
    trade_reconciled.to_sql("trade_reconciled", conn, if_exists="replace", index=False)

    flows = flows_by_species["bovine"]
    prov = prov_by_species["bovine"]

    hides = raw_live[["country", "species", "year", "pieces_millions",
                      "mass_kg", "provenance", "loaded_at"]].copy()
    split = {"India (buffalo)": 0.62, "India (cattle)": 0.38}
    ind = hides[(hides.country == "India") & (hides.species == "bovine")]
    if len(ind):
        extra = []
        for sub, share in split.items():
            r = ind.iloc[0].copy()
            r["country"] = sub
            r["pieces_millions"] *= share
            r["mass_kg"] *= share
            r["provenance"] = "DERIVED - FAO bovine split by cattle/buffalo head share"
            extra.append(r)
        hides = pd.concat([hides, pd.DataFrame(extra)], ignore_index=True)
    hides.to_sql("hides_by_species", conn, if_exists="replace", index=False)

    # ---------- RESULTS ---------------------------------------------------
    # Pass the SAME flows the raw tables were built from. Previously this
    # called build_real_panel() with no argument, which silently rebuilt the
    # gravity structure internally -- so the results tables stayed on
    # placeholder flows even after a real Comtrade pull had loaded.
    panels = []
    for species in SPECIES_LIST:
        pan = RT.build_real_panel(n_draws=60, seed=0,
                                  flows=flows_by_species[species],
                                  species=SPECIES_ENDOWMENT[species])
        pan["species"] = species
        panels.append(pan)
    panel = pd.concat(panels, ignore_index=True)
    panel = panel.rename(columns={"L1_slaughter": "input_slaughter_zabiha",
                                  "L2_tanning": "zabiha_probability"})
    panel["loaded_at"] = LOADED_AT
    panel.to_sql("simulation_results", conn, if_exists="replace", index=False)

    model_inputs = pd.DataFrame([
        {"parameter": o, "zabiha_share": pr.zabiha_share,
         "jafari_factor": pr.jafari_factor, "fallen_stock": pr.fallen_stock,
         "muslim_majority": int(pr.muslim_majority),
         "confidence": pr.confidence, "effective": pr.effective,
         "note": pr.note, "loaded_at": LOADED_AT}
        for o, pr in L.DEFAULT_PRIORS.items()])
    model_inputs.to_sql("model_inputs", conn, if_exists="replace", index=False)

    val, stats_ = RT.validate(flows=flows)
    val.reset_index().rename(columns={"index": "country"}).assign(
        loaded_at=LOADED_AT).to_sql("validation", conn,
                                    if_exists="replace", index=False)

    conn.commit()
    n = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)
    print(f"Wrote {DB}")
    for t in n["name"]:
        c = pd.read_sql(f"SELECT COUNT(*) c FROM {t}", conn)["c"][0]
        print(f"  {t:<24s} {c:>6,} rows")
    print(f"\nTrade provenance: {prov}")
    print(f"Validation vs FAO leather output: Spearman "
          f"{stats_['spearman']:.3f}, n={stats_['n']}")
    conn.close()


if __name__ == "__main__":
    main()
