"""
fetch_comtrade.py -- pull the real bilateral panel and rerun everything
=======================================================================
This is the one piece that could not be run here: comtradeapi.un.org is
refused by this environment's egress proxy (host_not_allowed). Run this
anywhere with normal internet access.

SETUP
  pip install comtradeapicall pandas numpy scipy reportlab
  Register (free) at https://comtrade.un.org  ->  Login (top right)  ->  sign up
  ->  verify email  ->  "My Comtrade" menu  ->  My API Portal
  (https://comtrade.un.org/en/api-portal)  ->  generate key.
  export COMTRADE_KEY="your-key"
  python fetch_comtrade.py

WHY THE KEYLESS PREVIEW TIER IS NOT ENOUGH
  The public /public/v1/preview/ path needs no key but caps at 500 records
  per request AND accepts exactly one period per request. A bilateral panel
  across ~35 reporters x 3 stages x 3 years is far beyond that.

  The free registered tier (Basic Individual) lifts this to 100,000 records
  per call and 500 calls per day -- comfortably enough for this panel, which
  needs 9 calls at roughly 1-3k records each. 250,000 records per call is the
  PAID Premium limit, not the free one; MAX_RECORDS below is set to the free
  tier's figure so the script works with a Basic Individual key.

WHAT THIS REPLACES
  Only the trade matrices. The FAO endowment in real_data.py is already real,
  and the slaughter priors stay as they are -- no dataset publishes them, and
  the Monte Carlo over them remains necessary regardless of trade-data quality.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

import leather_origin_model as L
import real_data as RD

MAX_RECORDS = 100_000    # free Basic Individual ceiling; Premium allows 250k
MAX_CALLS_PER_DAY = 500  # free tier; this script uses 9

# All three species streams. HS separates species cleanly at the heading
# level, which is why the model runs one stream per species.
SPECIES_HS = {
    "bovine": {"raw": "4101", "semi": "4104", "finished": "4107"},
    "ovine":  {"raw": "4102", "semi": "4105", "finished": "4112"},
    "other":  {"raw": "4103", "semi": "4106", "finished": "4113,4114,4115"},
}
# Bovine only by default; scripts/load_db.py loads the same scope. Add
# "ovine" and "other" here and widen SPECIES_LIST there to cover all three.
SPECIES = ["bovine"]
STAGE_HS = SPECIES_HS["bovine"]          # kept for backward compatibility
YEARS = [2021, 2022, 2023]

# UN M49 codes for the reporters we model.
M49 = {
    "China": 156, "India": 699, "Brazil": 76, "USA": 842, "Italy": 380,
    "Pakistan": 586, "Viet Nam": 704, "Bangladesh": 50, "Turkiye": 792,
    "Mexico": 484, "Argentina": 32, "Australia": 36, "Indonesia": 360,
    "Nigeria": 566, "Thailand": 764, "Spain": 724, "Korea, Rep.": 410,
    "Russia": 643, "Netherlands": 528, "Germany": 276, "France": 250,
    "Poland": 616, "UK": 826, "Japan": 392, "Canada": 124,
    "New Zealand": 554, "South Africa": 710, "Ethiopia": 231, "Egypt": 818,
    "Iran": 364, "Saudi Arabia": 682, "Sudan": 729, "Morocco": 504,
    "Uruguay": 858, "Paraguay": 600, "Colombia": 170, "Kenya": 404,
    "Belgium": 56,
}
INV = {v: k for k, v in M49.items()}


def fetch(key, hs, year, flow="M"):
    import comtradeapicall
    df = comtradeapicall.getFinalData(
        key, typeCode="C", freqCode="A", clCode="HS", period=str(year),
        reporterCode=",".join(str(c) for c in M49.values()),
        cmdCode=hs, flowCode=flow, partnerCode=None, partner2Code=None,
        customsCode=None, motCode=None, maxRecords=MAX_RECORDS,
        format_output="JSON", breakdownMode="classic", includeDesc=True)
    if df is None or len(df) == 0:
        raise RuntimeError(f"empty response for HS {hs} {year} {flow}")
    return df


def to_matrix(df, countries):
    d = df[(df["partnerCode"] != 0) & df["partnerCode"].isin(INV)].copy()
    d = d[d["reporterCode"].isin(INV)]
    d["rep"] = d["reporterCode"].map(INV)
    d["par"] = d["partnerCode"].map(INV)
    if "netWgt" not in d or d["netWgt"].isna().all():
        raise RuntimeError("no netWgt; cannot mass-balance")
    d = L.impute_net_weight(d.rename(columns={"cifvalue": "primaryValue"})
                            if "primaryValue" not in d else d)
    M = (d.groupby(["rep", "par"])["netWgt"].sum().unstack(fill_value=0.0)
         .reindex(index=countries, columns=countries, fill_value=0.0))
    arr = M.to_numpy(float, copy=True); np.fill_diagonal(arr, 0.0)
    return pd.DataFrame(arr, index=countries, columns=countries)


def main():
    key = os.environ.get("COMTRADE_KEY")
    if not key:
        sys.exit("Set COMTRADE_KEY. Free key: register at https://comtrade.un.org, "
                 "then My Comtrade -> My API Portal "
                 "(https://comtrade.un.org/en/api-portal) and generate one.")

    countries = sorted(M49)
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    budget = len(SPECIES) * 3 * len(YEARS) * 2
    print(f"{len(SPECIES)} species x 3 stages x {len(YEARS)} years "
          f"(<= {budget} calls; free tier allows {MAX_CALLS_PER_DAY}/day)\n")

    written = []
    for species in SPECIES:
        print(f"--- {species} ---")
        flows = {}
        for stage, hs in SPECIES_HS[species].items():
            mats = []
            for yr in YEARS:
                print(f"  fetching HS {hs} {yr} ...")
                try:
                    imp = fetch(key, hs, yr, "M")
                except Exception as e:
                    print(f"    import leg failed ({e})")
                    continue
                try:
                    exp = fetch(key, hs, yr, "X")
                except Exception as e:
                    print(f"    export leg unavailable ({e}); import leg only")
                    exp = None
                Mi = to_matrix(imp, countries)
                if exp is not None:
                    Mx = to_matrix(exp, countries).T
                    both = (Mi > 0) & (Mx > 0)
                    Mi = Mi.where(~both, np.sqrt(Mi.where(both, 1) * Mx.where(both, 1)))
                    Mi = Mi.where(Mi > 0, Mx)
                mats.append(Mi)
                time.sleep(1.0)
            if not mats:
                print(f"  {stage}: no data returned - skipping {species}")
                flows = {}
                break
            flows[stage] = sum(mats) / len(mats)
            print(f"  {stage}: {flows[stage].to_numpy().sum() / 1e9:.3f} Mt/yr")

        if not flows:
            print(f"  {species}: nothing written\n")
            continue
        for stage, M in flows.items():
            M.to_csv(data_dir / f"comtrade_flow_{species}_{stage}.csv")
            if species == "bovine":
                # Also keep the original filenames so an older loader that
                # only knows about bovine still finds its data.
                M.to_csv(data_dir / f"comtrade_flow_{stage}.csv")
        written.append(species)
        print(f"  wrote comtrade_flow_{species}_*.csv\n")

    if not written:
        sys.exit("No species produced data. Check the key and try one species.")
    print(f"Done: {', '.join(written)} -> {data_dir}")
    print("Next: bash scripts/run_all.sh")


if __name__ == "__main__":
    main()
