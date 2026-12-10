"""Pinpoint why model/fetch_comtrade.py produced no data. Run:
       python scripts/diagnose_fetch.py
Reports the first thing that is wrong and stops. Never prints your key."""
import os, sys, socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ok = lambda m: print(f"  [OK]   {m}")
bad = lambda m: (print(f"  [FAIL] {m}"), sys.exit(1))

print("\n1. Python environment")
print(f"       {sys.executable}")
if ".venv" not in sys.executable:
    print("  [WARN] Not the venv. Run: source .venv/bin/activate")
else:
    ok("running inside .venv")

print("\n2. comtradeapicall installed?")
try:
    import comtradeapicall
    ok("comtradeapicall importable")
except ImportError:
    bad("not installed. Run: pip install comtradeapicall")

print("\n3. COMTRADE_KEY set in THIS shell?")
key = os.environ.get("COMTRADE_KEY", "")
if not key:
    bad("COMTRADE_KEY is empty.\n"
        "         It does not survive closing Terminal or a new tab.\n"
        "         Run:  read -rs COMTRADE_KEY && export COMTRADE_KEY")
if len(key) < 20:
    bad(f"key is only {len(key)} characters - looks truncated or a stray paste")
ok(f"set, {len(key)} characters, starts '{key[:4]}...'")

print("\n4. Can this machine reach comtradeapi.un.org?")
try:
    socket.create_connection(("comtradeapi.un.org", 443), timeout=15).close()
    ok("TCP 443 reachable")
except Exception as e:
    bad(f"cannot reach it: {e}\n"
        "         If this is the Claude-connected sandbox, that is expected -\n"
        "         run in your own Terminal.app instead.")

print("\n5. Does the key work? (one small live call)")
try:
    df = comtradeapicall.getFinalData(
        key, typeCode="C", freqCode="A", clCode="HS", period="2022",
        reporterCode="842", cmdCode="4101", flowCode="M",
        partnerCode=None, partner2Code=None, customsCode=None, motCode=None,
        maxRecords=500, format_output="JSON", breakdownMode="classic",
        includeDesc=True)
except Exception as e:
    bad(f"API call raised: {type(e).__name__}: {e}")

if df is None:
    bad("API returned None - usually an invalid or not-yet-active key.\n"
        "         A new key can take up to a business day to activate.")
if len(df) == 0:
    bad("API returned 0 rows. Key works but the query matched nothing.")
ok(f"{len(df)} rows returned for USA imports of HS 4101, 2022")
print(f"       columns: {list(df.columns)[:8]} ...")
have_wgt = "netWgt" in df.columns and df["netWgt"].notna().any()
print(f"       netWgt present: {have_wgt}")

print("\nEverything checks out. Now run:")
print("    python model/fetch_comtrade.py")
print("    bash scripts/run_all.sh\n")
