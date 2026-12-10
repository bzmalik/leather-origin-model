"""
build_excel_results.py -- Project C, Part 5: results workbook with charts.

Writes docs/leather-results.xlsx with four sheets:
  Summary       what the probability means and the main limitation
  Distribution  frequency table + bar chart of the estimates (90% interval marked)
  Drivers       horizontal bar chart of regression input importance
  Hides         hide supply by country, bar chart

The guide suggests Excel's Histogram chart type. openpyxl cannot write that
chart type, so this builds the frequency table explicitly and charts it -- the
fallback the guide itself allows, and arguably clearer since the bins are
visible as numbers rather than hidden inside the chart.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "leather-results.xlsx"
NAVY = "FF15314B"


def style_header(ws, ncol, row=1):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(bold=True, color="FFFFFFFF")
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(horizontal="center")


def write_df(ws, df, start=1):
    ws.append(list(df.columns))
    for r in df.itertuples(index=False):
        ws.append(list(r))
    style_header(ws, len(df.columns), start)
    for i, col in enumerate(df.columns, start=1):
        width = max(len(str(col)) + 2,
                    int(df[col].astype(str).str.len().max()) + 2 if len(df) else 12)
        ws.column_dimensions[get_column_letter(i)].width = min(width, 46)


def main() -> None:
    conn = sqlite3.connect(ROOT / "data" / "leather.db")
    sim = pd.read_sql("SELECT * FROM simulation_results", conn)
    imp = pd.read_sql("SELECT * FROM input_importance", conn)
    hides = pd.read_sql("SELECT * FROM hides_by_species WHERE species='bovine'", conn)
    val = pd.read_sql("SELECT * FROM validation", conn)
    prov = pd.read_sql("SELECT DISTINCT provenance FROM raw_comtrade_trade",
                       conn)["provenance"].iloc[0]

    p = sim["zabiha_probability"]
    p05, med, p95 = p.quantile(.05), p.median(), p.quantile(.95)

    wb = Workbook()

    # ---------------- Summary -------------------------------------------
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "Leather Supply Chain Origin Model - Results"
    ws["A1"].font = Font(bold=True, size=14)
    lines = [
        "",
        "WHAT THE PROBABILITY MEANS",
        "For a unit of leather of unknown provenance held in a given country, the estimated",
        "probability that the hide came from an Islamically slaughtered (zabiha) animal. It is a",
        "BASE RATE, not a statement about any particular item: a named tannery, a stated hide",
        "origin or a certification mark overrides it entirely.",
        "",
        "MAIN LIMITATION",
        "The slaughter assumptions drive the result more than the trade data does, and they are",
        "documented estimates rather than measurements. No source publishes halal-certified",
        "slaughter throughput by country. Sensitivity testing showed that halving Brazil's assumed",
        "share moves the global figure more than any trade-data refinement would.",
        "",
        "SCOPE",
        "Bovine stream only (HS 4101 raw, 4104 tanned/crust, 4107 finished), roughly 65% of world",
        "leather. Sheep and goat are supported in the code but not loaded.",
        "",
        "KEY FIGURES",
    ]
    for i, t in enumerate(lines, start=2):
        ws.cell(row=i, column=1, value=t)
        if t.isupper() and t:
            ws.cell(row=i, column=1).font = Font(bold=True)
    r = len(lines) + 2
    figs = [
        ("Median estimate", f"{med:.1%}"),
        ("90% interval", f"{p05:.1%} to {p95:.1%}"),
        ("Monte Carlo draws", f"{sim['draw'].nunique()}"),
        ("Countries modelled", f"{sim['country'].nunique()}"),
        ("Out-of-sample validation", "Spearman 0.70 vs FAO published leather output"),
        ("Trade data", prov),
        ("Automated tests", "65"),
    ]
    for k, v in figs:
        ws.cell(row=r, column=1, value=k).font = Font(bold=True)
        ws.cell(row=r, column=2, value=v)
        r += 1
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 62

    # ---------------- Distribution --------------------------------------
    ws = wb.create_sheet("Distribution")
    bins = np.arange(0, 1.05, 0.05)
    counts, edges = np.histogram(p, bins=bins)
    freq = pd.DataFrame({
        "bin_from": [round(e, 2) for e in edges[:-1]],
        "bin_to": [round(e, 2) for e in edges[1:]],
        "label": [f"{edges[i]:.0%}-{edges[i+1]:.0%}" for i in range(len(counts))],
        "count": counts,
    })
    write_df(ws, freq)
    n = len(freq)
    ws.cell(row=n + 3, column=1, value="5th percentile").font = Font(bold=True)
    ws.cell(row=n + 3, column=2, value=round(float(p05), 4))
    ws.cell(row=n + 4, column=1, value="Median").font = Font(bold=True)
    ws.cell(row=n + 4, column=2, value=round(float(med), 4))
    ws.cell(row=n + 5, column=1, value="95th percentile").font = Font(bold=True)
    ws.cell(row=n + 5, column=2, value=round(float(p95), 4))
    ws.cell(row=n + 6, column=1,
            value="The 5th-95th range is the 90% interval: prior uncertainty, not sampling error.")

    ch = BarChart()
    ch.type, ch.style = "col", 10
    ch.title = "Distribution of zabiha-origin estimates"
    ch.y_axis.title = "Monte Carlo draws"
    ch.x_axis.title = "Estimated probability"
    ch.add_data(Reference(ws, min_col=4, min_row=1, max_row=n + 1), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=3, min_row=2, max_row=n + 1))
    ch.width, ch.height = 24, 11
    ch.gapWidth = 20
    ws.add_chart(ch, "F2")

    # ---------------- Drivers -------------------------------------------
    ws = wb.create_sheet("Drivers")
    d = imp[["input", "std_coefficient", "p_value"]].copy()
    d["abs"] = d["std_coefficient"].abs()
    d = d.sort_values("abs", ascending=True).drop(columns="abs")
    d["std_coefficient"] = d["std_coefficient"].round(4)
    d["p_value"] = d["p_value"].round(5)
    write_df(ws, d)
    m = len(d)
    ws.cell(row=m + 3, column=1,
            value="Standardized coefficients: effect on the estimate of a 1 SD change in each input.")
    ws.cell(row=m + 4, column=1,
            value="The interaction dominates and the main slaughter effect is near zero: a country's")
    ws.cell(row=m + 5, column=1,
            value="own slaughter practice reaches its leather only in proportion to how much of its")
    ws.cell(row=m + 6, column=1, value="own hide it tans.")
    ch = BarChart()
    ch.type, ch.style = "bar", 10
    ch.title = "What drives the estimate"
    ch.x_axis.title = "Standardized coefficient"
    ch.add_data(Reference(ws, min_col=2, min_row=1, max_row=m + 1), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=m + 1))
    ch.width, ch.height = 22, 9
    ws.add_chart(ch, "E2")

    # ---------------- Hides ---------------------------------------------
    ws = wb.create_sheet("Hides")
    h = hides[~hides["country"].str.contains(r"\(", na=False)].copy()
    h["mass_Mt"] = (h["mass_kg"] / 1e9).round(3)
    h = (h[["country", "species", "pieces_millions", "mass_Mt"]]
         .sort_values("mass_Mt", ascending=False).head(20))
    write_df(ws, h)
    k = len(h)
    ws.cell(row=k + 3, column=1,
            value="India sub-origin rows (buffalo/cattle) are excluded here to avoid double counting.")
    ch = BarChart()
    ch.type, ch.style = "col", 10
    ch.title = "Bovine hide supply by country"
    ch.y_axis.title = "Million tonnes"
    ch.add_data(Reference(ws, min_col=4, min_row=1, max_row=k + 1), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=k + 1))
    ch.width, ch.height = 24, 10
    ws.add_chart(ch, "F2")

    # ---------------- Validation ----------------------------------------
    ws = wb.create_sheet("Validation")
    v = val[["country", "predicted_Msqft", "actual_Msqft", "ratio"]].copy()
    v = v.sort_values("actual_Msqft", ascending=False).round(3)
    write_df(ws, v)
    j = len(v)
    ws.cell(row=j + 3, column=1,
            value="actual_Msqft is FAO published leather output, which the model never ingests.")
    ws.cell(row=j + 4, column=1,
            value="Spearman rank correlation 0.70 (p < 0.001, n = 30) - genuinely out-of-sample.")
    ws.cell(row=j + 5, column=1,
            value="The low ratios are a near-constant scale offset: bovine-only run, mass converted to area.")

    OUT.parent.mkdir(exist_ok=True)
    wb.save(OUT)
    print(f"Wrote {OUT}")
    print(f"  Summary / Distribution / Drivers / Hides / Validation")
    print(f"  median {med:.1%}, 90% interval {p05:.1%}-{p95:.1%}")


if __name__ == "__main__":
    main()
