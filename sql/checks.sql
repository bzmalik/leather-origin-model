-- Data quality checks for leather.db
-- Run in DB Browser for SQLite (Execute SQL tab), or:
--   sqlite3 data/leather.db < sql/checks.sql
-- Queries 2, 3, 5, 6 and 7 should return NO ROWS. Anything they return is a defect.

-- 1. Most one-sided trade routes (asymmetry, NOT a mirror check).
--    Mirror reconciliation -- importer leg vs exporter leg of the same flow --
--    happens upstream in model/fetch_comtrade.py, which blends the two legs by
--    geometric mean before the data ever reaches this database. What this query
--    shows is how one-way each route is: hides flow USA -> China at scale with
--    almost nothing coming back, which is the real structure of the trade.
SELECT reporter AS importer, partner AS exporter, hs_code, year,
       ROUND(flow_kg / 1000.0, 0)         AS flow_tonnes,
       ROUND(reverse_flow_kg / 1000.0, 0) AS reverse_tonnes,
       asymmetry_share
FROM trade_reconciled
ORDER BY flow_kg DESC
LIMIT 20;

-- 2. Any trade code with no entry in the reference table? (expect none)
SELECT DISTINCT t.hs_code
FROM trade_reconciled t
LEFT JOIN ref_hs_codes r ON t.hs_code = r.hs_code
WHERE r.hs_code IS NULL;

-- 3. Any duplicate trade rows? (expect none)
SELECT reporter, partner, hs_code, year, COUNT(*) AS n
FROM raw_comtrade_trade
GROUP BY reporter, partner, hs_code, year
HAVING n > 1;

-- 4. Hide supply by species, top 15 producers
SELECT country, species,
       ROUND(pieces_millions, 1) AS pieces_m,
       ROUND(mass_kg / 1e9, 2)   AS mass_Mt
FROM hides_by_species
WHERE species = 'bovine'
ORDER BY mass_kg DESC
LIMIT 15;

-- 5. Any probability outside [0, 1]? (expect none)
SELECT draw, country, zabiha_probability, input_slaughter_zabiha
FROM simulation_results
WHERE zabiha_probability < 0 OR zabiha_probability > 1
   OR input_slaughter_zabiha < 0 OR input_slaughter_zabiha > 1;

-- 6. Any country in the results with no zabiha prior and no fallback flag?
SELECT DISTINCT s.country
FROM simulation_results s
LEFT JOIN ref_countries c ON s.country = c.country
WHERE c.country IS NULL;

-- 7. Any undocumented field? (expect none)
SELECT table_name, field
FROM data_catalog
WHERE description IS NULL OR TRIM(description) = '';

-- 8. Model vs FAO published leather output -- the out-of-sample check
SELECT country,
       ROUND(predicted_Msqft, 1) AS predicted_Msqft,
       ROUND(actual_Msqft, 1)    AS actual_Msqft,
       ROUND(ratio, 3)           AS ratio
FROM validation
ORDER BY actual_Msqft DESC
LIMIT 15;

-- 9. Provenance audit: is any trade row still a placeholder?
SELECT provenance, COUNT(*) AS rows_affected,
       ROUND(SUM(net_weight_kg) / 1e9, 2) AS total_Mt
FROM raw_comtrade_trade
GROUP BY provenance;

-- 10. Zabiha assumptions ranked, with their confidence tier
SELECT origin, effective_zabiha, confidence, muslim_majority
FROM ref_zabiha_assumptions
ORDER BY effective_zabiha DESC
LIMIT 20;
