"""
fetch_faostat.py -- pull livestock slaughter numbers from the FAOSTAT API.

WHY THIS EXISTS
    The hide endowment in model/real_data.py was transcribed by hand from
    FAO/ICT published tables. That is real FAO data, but it is not the FAOSTAT
    API, and a CV bullet naming the API should be backed by code that calls it.
    This script calls it.

WHAT IT PULLS
    Domain QCL (Crops and Livestock Products), element 5320
    "Producing or Slaughtered Animals", in head, for:
        866  Cattle        976  Sheep
        946  Buffalo      1016  Goats
    Head counts are converted to hide mass with the per-piece weights in
    ref_species. FAOSTAT is the better source for this than the ICT tables
    because it is machine-readable, versioned and covers every country.

A BONUS WORTH HAVING
    The India buffalo/cattle split is currently a hardcoded 62/38. Cattle and
    buffalo are separate FAOSTAT items, so this script derives that split from
    actual slaughter numbers instead, and prints what it found.

NETWORK
    FAOSTAT is not reachable from the Claude-connected sandbox (the egress
    allowlist refuses it), so run this in your own Terminal:
        python model/fetch_faostat.py
    No key or account is needed. FAOSTAT is open.

OUTPUT
    data/faostat_slaughter.csv  -- country, species, head, mass_kg, year
    scripts/load_db.py uses it automatically when present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

try:
    import requests
except ImportError:
    sys.exit("pip install requests")

BASE = "https://fenixservices.fao.org/faostat/api/v1/en/data/QCL"

# FAOSTAT has TWO code systems and mixing them silently returns zero rows.
# The "display" codes you see on the website (5320, 5510, 5312) are not the
# "filter" codes the API query expects (2320, 2510, 2312). The first version
# of this script used 5320 and got nothing back. Both are tried, filter first.
ELEMENT_CODES = ["2320", "5320"]      # Producing or slaughtered animals (head)

ITEMS = {"866": "cattle", "946": "buffalo", "976": "sheep", "1016": "goats"}

# Head -> green hide mass. Buffalo hides are heavier than cattle hides.
KG_PER_HEAD = {"cattle": 20.0, "buffalo": 25.0, "sheep": 4.0, "goats": 2.0}

# Which model species each FAOSTAT item feeds.
TO_MODEL_SPECIES = {"cattle": "bovine", "buffalo": "bovine",
                    "sheep": "ovine", "goats": "goat"}

YEARS = "2015"        # match the ICT tables already in real_data.py
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "faostat_slaughter.csv"


def fetch(item_code: str, verbose: bool = False) -> pd.DataFrame:
    """Omitting `area` returns every country. `limit=-1` lifts the row cap."""
    last = None
    for element in ELEMENT_CODES:
        params = {
            "item": item_code, "element": element, "year": YEARS,
            "show_codes": "true", "show_unit": "true", "show_flags": "false",
            "null_values": "false", "output_type": "objects", "limit": "-1",
        }
        try:
            r = requests.get(BASE, params=params, timeout=90)
        except Exception as e:
            last = f"connection failed: {e}"
            continue
        if verbose:
            print(f"    element {element}: HTTP {r.status_code}, "
                  f"{len(r.content)} bytes")
        if r.status_code != 200:
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            continue
        try:
            payload = r.json()
        except Exception as e:
            last = f"response was not JSON ({e}): {r.text[:200]}"
            continue
        rows = payload.get("data", [])
        if rows:
            if verbose:
                print(f"    element {element}: {len(rows)} rows")
            return pd.DataFrame(rows)
        last = f"element {element} returned 0 rows"
    raise RuntimeError(last or "no response")


VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv


def probe() -> None:
    """Minimal connectivity test: one known-good query from the FAO docs."""
    print("Probing FAOSTAT with a documented example query "
          "(China, wheat, area harvested, 2020)...")
    try:
        r = requests.get(BASE, params={"area": "5", "item": "15",
                                       "element": "5312", "year": "2020",
                                       "output_type": "objects"}, timeout=60)
        print(f"  HTTP {r.status_code}, {len(r.content)} bytes")
        n = len(r.json().get("data", [])) if r.status_code == 200 else 0
        print(f"  rows: {n}")
        if n:
            print("  -> FAOSTAT is reachable and returning data.")
        elif r.status_code in (520, 521, 522, 523, 524):
            print(f"  -> HTTP {r.status_code} is a Cloudflare error: FAO's own")
            print("     server is down or unreachable. Nothing to fix on your")
            print("     side. Wait and run this again later.")
        elif r.status_code in (429,):
            print("  -> rate limited. Wait a few minutes and retry.")
        elif 500 <= r.status_code < 600:
            print(f"  -> HTTP {r.status_code}: FAO server error. Retry later.")
        elif r.status_code == 200:
            print("  -> reachable but returned no rows; the API may have changed.")
        else:
            print(f"  -> unexpected HTTP {r.status_code}. Retry later.")
    except Exception as e:
        print(f"  FAILED: {e}")
        print("  -> cannot reach FAOSTAT from this machine.")


def main() -> None:
    if "--probe" in sys.argv:
        probe()
        return
    frames = []
    for code, name in ITEMS.items():
        print(f"  fetching FAOSTAT QCL item {code} ({name}) ...")
        try:
            df = fetch(code, verbose=VERBOSE)
        except Exception as e:
            print(f"    FAILED: {e}")
            continue
        area_col = next((c for c in ("Area", "area") if c in df.columns), None)
        val_col = next((c for c in ("Value", "value") if c in df.columns), None)
        if not area_col or not val_col:
            print(f"    unexpected columns: {list(df.columns)[:8]}")
            continue
        d = df[[area_col, val_col]].copy()
        d.columns = ["country", "head"]
        d["head"] = pd.to_numeric(d["head"], errors="coerce")
        d = d.dropna(subset=["head"])
        d = d[~d["country"].str.contains(
            "World|Africa|Americas|Asia|Europe|Oceania|Union|income|net food",
            case=False, na=False)]
        d["faostat_item"] = name
        d["species"] = TO_MODEL_SPECIES[name]
        d["mass_kg"] = d["head"] * KG_PER_HEAD[name]
        d["year"] = int(YEARS)
        frames.append(d)
        print(f"    {len(d)} countries, {d['head'].sum() / 1e6:.1f}M head")

    if not frames:
        print("\nNo FAOSTAT data retrieved.")
        print("Run with --probe to test whether FAOSTAT is reachable at all,")
        print("or with -v to see the HTTP status and row count per request.")
        sys.exit(1)

    out = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(out)} rows)")

    # India buffalo/cattle split, derived rather than assumed.
    ind = out[(out["country"].str.strip() == "India")
              & (out["faostat_item"].isin(["cattle", "buffalo"]))]
    if len(ind) == 2:
        m = ind.set_index("faostat_item")["mass_kg"]
        buf = m["buffalo"] / (m["buffalo"] + m["cattle"])
        print(f"\nIndia bovine split from FAOSTAT slaughter numbers:")
        print(f"  buffalo {buf:.0%} / cattle {1 - buf:.0%}")
        print(f"  (the model currently assumes 62% / 38% -- update SPLITS in")
        print(f"   scripts/load_db.py and model/real_tests.py if these differ)")

    # Cross-check against the hand-transcribed ICT tables.
    try:
        sys.path.insert(0, str(ROOT / "model"))
        import real_data as RD
        bov = (out[out["species"] == "bovine"]
               .groupby("country")["mass_kg"].sum() / 1e9)
        ict = RD.domestic_hide_mass("bovine") / 1e9
        common = [c for c in ict.index if c in bov.index]
        if len(common) >= 5:
            comp = pd.DataFrame({"faostat_Mt": bov.reindex(common).round(2),
                                 "ict_Mt": ict.reindex(common).round(2)})
            comp["ratio"] = (comp["faostat_Mt"] / comp["ict_Mt"]).round(2)
            print("\nCross-check, FAOSTAT API vs the hand-transcribed ICT table:")
            print(comp.head(12).to_string())
            print(f"\n  median ratio {comp['ratio'].median():.2f} "
                  f"(1.00 = the two sources agree)")
            print("  Large disagreements are worth investigating before "
                  "switching the endowment over.")
    except Exception as e:
        print(f"(cross-check skipped: {e})")

    print("\nNext: bash scripts/run_all.sh")


if __name__ == "__main__":
    main()
