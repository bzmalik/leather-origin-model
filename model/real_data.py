"""
real_data.py -- real FAO / ICT figures replacing the stylised inputs
====================================================================

SOURCE
  International Council of Tanners, "Statistics & Sources of Information",
  tables sourced to FAO and ICT estimates.
  https://leather-council.org/information/statistics-sources-of-information/

WHAT IS NOW REAL
  - Bovine hide production by country (million pieces, 2015)
  - Sheep/lamb and goat skin production by country (million pieces, 2015)
  - Finished leather output by country (million sq ft, 2015)  <-- VALIDATION
  - End-use sector shares and species shares of global leather

WHAT IS STILL NOT REAL
  - BILATERAL TRADE MATRICES. UN Comtrade is unreachable from this
    environment (egress proxy returns host_not_allowed for comtradeapi.un.org,
    and the keyless preview tier caps at 500 records per call with one period
    per call, far short of a bilateral panel). fetch_comtrade.py in this
    directory is ready to run wherever network access exists.

A POINT WORTH SEPARATING
  "Real data instead of Monte Carlo" treats the two as alternatives, but they
  answer different problems. The Monte Carlo is over PARAMETER uncertainty --
  what share of Brazilian cattle slaughter is halal-certified, how much of it
  meets Ja'fari conditions. No dataset anywhere supplies those numbers; they
  are estimates under genuine uncertainty. Perfect Comtrade data would fix the
  trade matrices and leave that uncertainty exactly where it is. So the right
  target is real trade data AND a Monte Carlo over the priors, not one instead
  of the other.

  What real data does buy, and what this module now enables, is an
  OUT-OF-SAMPLE VALIDATION that was impossible before: FAO publishes actual
  finished-leather output by country, so the model's predicted pool can be
  checked against a number it never saw.
"""

from __future__ import annotations
import pandas as pd
import numpy as np

SOURCE = ("FAO / ICT, via International Council of Tanners, "
          "Statistics & Sources of Information (2015 columns)")

# --- Bovine hides and skins, million pieces, 2015 (FAO) -------------------
BOVINE_PIECES_2015 = pd.Series({
    "India": 48.7, "China": 47.6, "Brazil": 40.7, "USA": 32.8,
    "Pakistan": 14.4, "Argentina": 11.5, "Mexico": 8.8, "Australia": 8.8,
    "Sudan": 8.4, "Russia": 8.4, "France": 4.8, "Uzbekistan": 4.8,
    "New Zealand": 4.2, "Colombia": 4.2, "Germany": 3.6, "Italy": 3.6,
    "Bangladesh": 3.4, "Ethiopia": 3.4, "Nigeria": 3.3, "Kenya": 3.2,
    "Tanzania": 3.2, "South Africa": 3.1, "Canada": 3.0, "Turkiye": 3.0,
    "Egypt": 2.9, "Indonesia": 2.7, "Thailand": 2.7, "Kazakhstan": 2.6,
    "Ukraine": 2.6, "UK": 2.5,
})
BOVINE_WORLD_2015 = 366.9      # million pieces, incl. rest of world

# --- Sheep and lamb skins, million pieces, 2015 (FAO) --------------------
OVINE_PIECES_2015 = pd.Series({
    "China": 124.3, "India": 38.5, "Australia": 30.9, "Sudan": 25.9,
    "New Zealand": 21.3, "Turkiye": 16.9, "Nigeria": 16.8, "UK": 15.0,
    "Algeria": 11.7, "Spain": 10.7, "Morocco": 10.6, "Russia": 9.9,
    "Turkmenistan": 9.2, "Ethiopia": 8.9, "South Africa": 8.6,
    "Greece": 7.8, "Kazakhstan": 7.6, "Afghanistan": 7.4, "Uzbekistan": 6.5,
    "Romania": 6.2, "France": 6.0, "Azerbaijan": 5.9, "Brazil": 5.4,
    "Pakistan": 5.1, "Indonesia": 5.0, "Italy": 5.0, "Mongolia": 4.8,
    "Iran": 4.5, "Argentina": 4.4, "Syria": 3.0,
})
OVINE_WORLD_2015 = 543.5

# --- Goat skins, million pieces, 2015 (FAO) -------------------------------
GOAT_PIECES_2015 = pd.Series({
    "China": 139.0, "India": 92.5, "Bangladesh": 39.5, "Nigeria": 23.5,
    "Pakistan": 20.3, "Sudan": 9.7, "Iran": 9.1, "Ethiopia": 8.3,
    "Indonesia": 7.0, "Nepal": 5.3, "Greece": 4.8, "Burkina Faso": 4.5,
    "Afghanistan": 3.7, "Myanmar": 3.5, "Mongolia": 3.5, "Malawi": 3.4,
    "Kenya": 3.2, "Philippines": 3.3, "Somalia": 3.3, "Turkiye": 2.9,
    "Egypt": 2.8, "Brazil": 2.6, "Tanzania": 2.6, "UAE": 2.6,
    "Mexico": 2.5, "Yemen": 2.5, "Morocco": 2.4, "Cameroon": 2.2,
    "Niger": 2.1, "Colombia": 2.0,
})
GOAT_WORLD_2015 = 499.1

# --- VALIDATION TARGET: finished leather output, million sq ft, 2015 -----
# The model never sees this. Its predicted finished pool is checked against it.
LEATHER_OUTPUT_MSQFT_2015 = pd.Series({
    "China": 5962, "Brazil": 2260, "Russia": 1652, "India": 1516,
    "Italy": 1503, "Korea, Rep.": 1144, "Argentina": 804, "USA": 719,
    "Mexico": 642, "Turkiye": 529, "Spain": 410, "Pakistan": 354,
    "Thailand": 331, "Iran": 312, "Indonesia": 271, "Bangladesh": 225,
    "Germany": 218, "Colombia": 195, "Saudi Arabia": 193, "Australia": 174,
    "Kenya": 172, "France": 170, "Nigeria": 161, "Sudan": 159,
    "Austria": 157, "New Zealand": 152, "Poland": 135, "Uruguay": 128,
    "Japan": 121, "Paraguay": 120,
})
LEATHER_WORLD_MSQFT_2015 = 23976

# --- Mean green hide / skin weights, kg per piece -------------------------
# FAO reports pieces; the model needs mass. Bovine anchored to the FAO
# compendium's own global figure: ~6.1 Mt wet-salted from ~304 M pieces in
# the 1990s baseline, i.e. roughly 20 kg per piece wet-salted.
KG_PER_PIECE = {"bovine": 20.0, "ovine": 4.0, "goat": 2.0}

# --- Real end-use shares (UKLF / ICT, 2015) ------------------------------
END_USE_SHARES = {"footwear": 0.50, "furniture": 0.17, "automotive": 0.13,
                  "leathergoods": 0.13, "apparel": 0.07}

# --- Real species shares of world leather --------------------------------
SPECIES_SHARE = {"bovine": 0.65, "ovine": 0.12, "goat": 0.11, "pig": 0.11}

# --- Real trade volume, 2014 (FAO), for sanity checks --------------------
WORLD_HIDE_SKIN_TRADE_KT_2014 = 2951        # thousand tonnes
WORLD_LEATHER_TRADE_MSQFT_2014 = 11278


def domestic_hide_mass(species: str = "bovine") -> pd.Series:
    """Real domestic raw hide production, kg/yr, from FAO piece counts."""
    src = {"bovine": BOVINE_PIECES_2015, "ovine": OVINE_PIECES_2015,
           "goat": GOAT_PIECES_2015}[species]
    return src * 1e6 * KG_PER_PIECE[species]


def validation_frame(predicted_pool_kg: pd.Series,
                     species: str = "bovine") -> pd.DataFrame:
    """Compare the model's predicted finished pool against FAO's published
    leather output -- a quantity the model never ingests.

    Converts the predicted pool from kg of hide to million square feet using
    ~4.2 m2 (45 sq ft) of finished leather per hide at ~20 kg per hide.
    """
    sqft_per_kg = 45.0 / 20.0
    pred = (predicted_pool_kg * sqft_per_kg / 1e6).rename("predicted_Msqft")
    actual = LEATHER_OUTPUT_MSQFT_2015.rename("actual_Msqft")
    df = pd.concat([pred, actual], axis=1).dropna()
    df["ratio"] = df["predicted_Msqft"] / df["actual_Msqft"]
    df["log_err"] = np.log(df["ratio"])
    return df.sort_values("actual_Msqft", ascending=False)


if __name__ == "__main__":
    print(SOURCE)
    print("\nBovine hide mass, top 10 (Mt/yr):")
    print((domestic_hide_mass("bovine") / 1e9).round(2).head(10).to_string())
    print(f"\nCoverage: top-30 bovine = "
          f"{BOVINE_PIECES_2015.sum() / BOVINE_WORLD_2015:.0%} of world pieces")
    print(f"Leather output top-30 = "
          f"{LEATHER_OUTPUT_MSQFT_2015.sum() / LEATHER_WORLD_MSQFT_2015:.0%} of world")
