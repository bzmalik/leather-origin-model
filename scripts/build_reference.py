"""
build_reference.py -- ref_hs_codes, ref_species, ref_countries.

The point of these tables is that the code-to-meaning mapping is written down
once, in data, instead of being buried in a dict somewhere in the model.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

import leather_origin_model as L   # noqa: E402
import real_data as RD             # noqa: E402
import enduse as E                 # noqa: E402
import real_tests as RT            # noqa: E402

HS = [
    ("4101", "Raw hides and skins of bovine (incl. buffalo) or equine animals", "raw", "bovine", 1),
    ("4102", "Raw skins of sheep or lambs", "raw", "ovine", 1),
    ("4103", "Other raw hides and skins (goat, reptile, swine)", "raw", "other", 1),
    ("4104", "Tanned or crust hides of bovine or equine animals", "semi", "bovine", 1),
    ("4105", "Tanned or crust skins of sheep or lambs", "semi", "ovine", 1),
    ("4106", "Tanned or crust hides of other animals", "semi", "other", 1),
    ("4107", "Leather further prepared after tanning, bovine or equine", "finished", "bovine", 1),
    ("4112", "Leather further prepared after tanning, sheep or lamb", "finished", "ovine", 1),
    ("4113", "Leather further prepared after tanning, other animals", "finished", "other", 1),
    ("4114", "Chamois, patent and metallised leather", "finished", "other", 1),
    ("4115", "Composition leather; parings and leather dust", "finished", "other", 1),
    ("4202", "Trunks, cases, handbags, wallets", "downstream", "mixed", 0),
    ("4203", "Apparel and clothing accessories of leather", "downstream", "mixed", 0),
    ("6403", "Footwear with leather uppers", "downstream", "mixed", 0),
    ("6406", "Parts of footwear, incl. uppers (component correction)", "component", "mixed", 0),
    ("940120", "Seats of a kind used for motor vehicles", "downstream", "mixed", 0),
    ("940161", "Other seats, wooden frame, upholstered", "downstream", "mixed", 0),
    ("940171", "Other seats, metal frame, upholstered", "downstream", "mixed", 0),
    ("940169", "Other seats, wooden frame, not upholstered (control group)", "downstream", "mixed", 0),
    ("940179", "Other seats, metal frame, not upholstered (control group)", "downstream", "mixed", 0),
    ("8708", "Parts and accessories of motor vehicles (EXCLUDED)", "excluded", "n/a", 0),
]

NOTES = {
    "4101": "Cannot separate buffalo from cattle. Species split is done on the supply side from FAO head counts, not from HS.",
    "4104": "Same buffalo/cattle limitation as 4101.",
    "6406": "Only component heading that exists for any leather sector. No counterpart for 4202 or 4203.",
    "8708": "Excluded: no seat or upholstery subheading. 8708.29/8708.99 are catch-alls dominated by metal and plastic.",
    "940169": "Not upholstered, so carries no leather. Used as a control group.",
    "940179": "Not upholstered, so carries no leather. Used as a control group.",
}


def main() -> None:
    conn = sqlite3.connect(ROOT / "data" / "leather.db")

    ref_hs = pd.DataFrame(HS, columns=["hs_code", "description", "stage",
                                       "species", "in_mass_balance"])
    ref_hs["note"] = ref_hs["hs_code"].map(NOTES).fillna("")
    ref_hs.to_sql("ref_hs_codes", conn, if_exists="replace", index=False)

    ref_species = pd.DataFrame([
        {"species": "bovine", "faostat_item": "Cattle hides, fresh (item 919)",
         "kg_per_piece": RD.KG_PER_PIECE["bovine"],
         "share_of_world_leather": RD.SPECIES_SHARE["bovine"],
         "assumption": "20 kg/piece wet-salted, anchored to the FAO compendium's own global tonnage/piece ratio"},
        {"species": "ovine", "faostat_item": "Sheep skins, fresh (item 995)",
         "kg_per_piece": RD.KG_PER_PIECE["ovine"],
         "share_of_world_leather": RD.SPECIES_SHARE["ovine"],
         "assumption": "4 kg/piece"},
        {"species": "goat", "faostat_item": "Goat skins, fresh (item 1025)",
         "kg_per_piece": RD.KG_PER_PIECE["goat"],
         "share_of_world_leather": RD.SPECIES_SHARE["goat"],
         "assumption": "2 kg/piece"},
    ])
    ref_species.to_sql("ref_species", conn, if_exists="replace", index=False)

    # Zabiha assumptions get their own reference table: they are the single
    # largest driver of the result, so they must be inspectable as data.
    ref_zabiha = pd.DataFrame([
        {"origin": o, "zabiha_share": pr.zabiha_share,
         "jafari_factor": pr.jafari_factor, "fallen_stock": pr.fallen_stock,
         "effective_zabiha": round(pr.effective, 4),
         "muslim_majority": int(pr.muslim_majority),
         "confidence": pr.confidence,
         "basis": pr.note or "estimate, not a published measurement"}
        for o, pr in sorted(L.DEFAULT_PRIORS.items())])
    ref_zabiha.to_sql("ref_zabiha_assumptions", conn, if_exists="replace", index=False)

    countries = RT.countries()
    ref_countries = pd.DataFrame({
        "country": countries,
        "in_fao_hides": [c in RD.BOVINE_PIECES_2015.index for c in countries],
        "in_fao_leather_output": [c in RD.LEATHER_OUTPUT_MSQFT_2015.index for c in countries],
        "is_transit": [c in L.DEFAULT_TRANSIT for c in countries],
        "chain_entry_rate": [L.DEFAULT_CHAIN_ENTRY.get(c, L.DEFAULT_CHAIN_ENTRY_FALLBACK)
                             for c in countries],
        "has_zabiha_prior": [c in L.DEFAULT_PRIORS for c in countries],
    })
    ref_countries["name_note"] = ref_countries["country"].map({
        "Korea, Rep.": "FAO/ICT write 'Korea'; Comtrade writes 'Rep. of Korea'",
        "Turkiye": "FAO/ICT write 'Turkey'; Comtrade writes 'Turkiye'",
        "Russia": "Comtrade writes 'Russian Federation'",
        "UK": "Comtrade writes 'United Kingdom'",
        "USA": "Comtrade writes 'USA'",
        "Viet Nam": "Sometimes written 'Vietnam'",
    }).fillna("")
    ref_countries.to_sql("ref_countries", conn, if_exists="replace", index=False)

    ref_enduse = pd.DataFrame([
        {"sector": s, "share_of_leather": sh,
         "m2_per_unit": E.DEFAULT_COEFFICIENTS[s].m2_per_unit if s in E.DEFAULT_COEFFICIENTS else None,
         "penetration": E.DEFAULT_COEFFICIENTS[s].penetration if s in E.DEFAULT_COEFFICIENTS else None,
         "genuine_share": E.DEFAULT_COEFFICIENTS[s].genuine_share if s in E.DEFAULT_COEFFICIENTS else None,
         "source": "UKLF/ICT 2015 for shares; coefficients are model assumptions"}
        for s, sh in RD.END_USE_SHARES.items()])
    ref_enduse.to_sql("ref_enduse", conn, if_exists="replace", index=False)

    for t in ["ref_hs_codes", "ref_species", "ref_zabiha_assumptions",
              "ref_countries", "ref_enduse"]:
        n = pd.read_sql(f"SELECT COUNT(*) c FROM {t}", conn)["c"][0]
        print(f"  {t:<26s} {n:>4} rows")
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
