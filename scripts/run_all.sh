#!/usr/bin/env bash
# Full pipeline, in dependency order.
# build_catalog MUST run last: it documents whatever tables exist, so any
# script that creates a table has to run before it. (The catalog completeness
# test fails loudly if this order is broken, which is how it was found.)
set -euo pipefail
cd "$(dirname "$0")/.."
echo "1/7 loading raw + cleaned + results ..." && python3 scripts/load_db.py
echo "2/7 reference tables ..."                && python3 scripts/build_reference.py
echo "3/7 regression -> input_importance ..."  && python3 scripts/sklearn_regression.py
echo "4/7 data catalog (must be last) ..."     && python3 scripts/build_catalog.py
echo "5/7 CSV exports ..."                    && python3 scripts/export_tableau.py
echo "6/7 Excel results workbook ..."         && python3 scripts/build_excel_results.py
echo "7/7 tests ..."                           && python3 -m pytest tests/ -q -p no:warnings
echo && echo "Pipeline complete." && echo "  CSVs:  exports/" && ls exports/ && echo "  Excel: docs/leather-results.xlsx"
