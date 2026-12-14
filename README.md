# Leather Supply Chain Model

Estimates the probability that a given unit of leather originated from an
Islamically slaughtered (zabiha) animal, by tracing hides from slaughter
through tanning to the product label.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/run_all.sh          # everything, in dependency order
```

Or step by step. **Order matters:** `build_catalog.py` documents whatever
tables exist, so it must run after every script that creates one.

```bash
python scripts/load_db.py            # build data/leather.db
python scripts/build_reference.py    # reference tables
python scripts/sklearn_regression.py # driver analysis -> input_importance
python scripts/export_tableau.py     # exports/*.csv
python scripts/build_excel_results.py# docs/leather-results.xlsx
python scripts/build_catalog.py      # docs/data-catalog.xlsx  (LAST)
pytest tests/ -q                     # 65 tests
```

## Scope

**Bovine stream only** — HS 4101 (raw) -> 4104 (tanned/crust) -> 4107 (finished),
which is roughly 65% of world leather. Sheep (4102/4105/4112) and goat-and-other
(4103/4106/4113) are fully supported in the code but not loaded: add them to
`SPECIES` in `model/fetch_comtrade.py` and `SPECIES_LIST` in
`scripts/load_db.py`, then re-run the fetch.

Note if you do: HS 4103/4106/4113 covers goat **plus reptile and swine**, while
the FAO endowment for it is goat only. That stream is weaker than the other two.

## Data

Four layers, so any result traces back to its source.

| Layer | Tables | Contents |
|---|---|---|
| Raw | `raw_fao_hides`, `raw_comtrade_trade` | As published, with source and load timestamp |
| Reference | `ref_hs_codes`, `ref_species`, `ref_countries`, `ref_zabiha_assumptions`, `ref_enduse` | Lookups that give codes their meaning |
| Cleaned | `trade_reconciled`, `hides_by_species` | Mirror reconciliation and species split |
| Results | `simulation_results`, `model_inputs`, `input_importance`, `validation` | Every Monte Carlo draw and the inputs behind it |

Field-level documentation: [`docs/data-catalog.xlsx`](docs/data-catalog.xlsx) —
96 fields across 13 tables, plus a glossary and a lineage sheet.

### Provenance

Every raw row carries a `provenance` column. **Read it before citing any figure.**

- `raw_fao_hides` is **real**: FAO / ICT published hide and skin production.
- `raw_comtrade_trade` is a **structural placeholder** until a real pull is run:
  a gravity allocation whose margins are real (importers weighted by published
  tanning capacity, exporters by published hide production) but whose
  cell-level flows are modelled, not observed.

**The committed flow files are a real Comtrade pull.** `data/comtrade_flow_*.csv`
hold 1,593 bilateral flows (2.42 Mt, HS 4101/4104/4107, bovine), mirror-reconciled
by geometric mean and averaged over three years. They are what produces the
Spearman 0.701 validation below. Source: UN Comtrade.

If those files are ever missing, the loader silently falls back to the gravity
placeholder and the validation reports **0.957 instead of 0.701** — the circular
figure documented below. Check the `provenance` column before quoting any number:

```bash
sqlite3 data/leather.db "SELECT DISTINCT provenance FROM raw_comtrade_trade;"
```

To pull fresh data yourself: get a free subscription key from
[comtradeplus.un.org](https://comtradeplus.un.org), then

```bash
export COMTRADE_KEY="your-key"
python model/fetch_comtrade.py       # writes data/comtrade_flow_*.csv
python scripts/load_db.py            # detects them and re-stamps provenance
```

## Validation

The model predicts each country's finished-leather pool from hide production
and trade structure. FAO separately publishes actual leather output, which the
model never ingests.

| Trade source | Spearman | Genuinely out-of-sample? |
|---|---|---|
| Real UN Comtrade panel | **0.701** (p < 0.001, n = 30) | **Yes** |
| Gravity placeholder | 0.957 | **No — partly circular** |

**Read the second row carefully.** `gravity_flows()` weights importers by FAO
published leather output — the same series `validate()` then scores against.
The structure had the answer built into it, so 0.957 overstates the model.
Running a real Comtrade pull breaks that dependency: the trade network then
comes from customs declarations, independent of FAO leather output, and the
comparison is a true out-of-sample test for the first time. It scores 0.701.

So the honest reading is that replacing modelled flows with real ones made the
headline number look *worse* and the evidence *better*. A lower number from a
valid test beats a higher one from an invalid test.

The median predicted/actual ratio is a near-constant scale offset, not a
structural error: this run covers the bovine stream only (~65% of world
leather) and applies a cumulative mass yield while FAO measures area. Rankings
and shares are unaffected.

## Method

Hides move through three tradeable stages (raw → tanned/crust → finished).
These cannot be summed — the same hide appears at each — so they are chained,
with a mass yield between them. Within a stage, proportional mixing applies:
once hides are in the drum a tannery cannot tell origins apart. Re-export
cycles are resolved with a Leontief inverse `(I − A)⁻¹`, whose Neumann series
is literally "mass that went abroad and came back k times".

Three levels are distinguished: **L1** slaughter country, **L2** tanning
country, **L3** label country.

## What drives the result

Not the trade data. The slaughter priors dominate, and the regression shows why:

| Term | Standardized coef | p |
|---|---|---|
| `input_slaughter_zabiha` × `self_origin_share` | **0.111** | < 0.001 |
| `self_origin_share` | −0.063 | < 0.001 |
| `input_slaughter_zabiha` | −0.001 | 0.60 (null) |

R² = 0.808, 5-fold CV R² = 0.807. The main effect is null and the interaction
carries everything: **a country's own slaughter practice reaches its leather
only in proportion to how much of its own hide it uses.** That is the
proportional-mixing identity `L2 = s·L1 + (1−s)·m` recovered from the data,
which doubles as a correctness check on the solver.

## Attribution

Trade data: **Source: UN Comtrade.** Hide and leather production: FAO, via the
International Council of Tanners.

## Limitations

- Bilateral flows are modelled until a Comtrade pull is run (see Provenance).
- The zabiha priors are documented estimates, not measurements. No dataset
  publishes halal-certified slaughter throughput by country. They move the
  answer more than any trade-data refinement would.
- HS cannot separate buffalo from cattle, so India is split on the supply side
  from FAO head counts. The country-level figure is the wrong unit for India.
- HS 8708 (vehicle parts) is excluded: no seat or upholstery subheading exists.
- **This is a statistical model, not a religious ruling.** It produces base
  rates for an item of unknown provenance. Any specific knowledge — a named
  tannery, a stated hide origin, a certification mark — overrides it, and
  whether a given probability suffices is a question for a qualified religious
  authority.
