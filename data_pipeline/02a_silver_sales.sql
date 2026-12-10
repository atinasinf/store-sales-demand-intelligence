-- DE-04: Silver Layer — Sales & Continuous Calendar Grid
-- Owner: TV1 | Reviewer: TV3 (QA-03)
-- Idempotent: safe to re-run repeatedly via CREATE OR REPLACE TABLE.

CREATE SCHEMA IF NOT EXISTS silver;

-- =============================================================================
-- silver.sales_clean
-- Grain: unique (date, store_nbr, family)
-- Rules:
--   - Build a continuous daily calendar from MIN(bronze.train.date) to MAX(bronze.train.date)
--     so missing closure days (e.g., 25/12 in 2013-2016) are filled before shift/lag features.
--   - Mark filled closure days with is_missing_day = TRUE, sales = 0.0, onpromotion = 0.
--   - Enforce sales >= 0.0 and preserve all zero-inflated sales rows (NEVER drop sales = 0).
--   - Match date (DATE) and store_nbr (INTEGER) types with DE-05 silver tables.
-- =============================================================================
CREATE OR REPLACE TABLE silver.sales_clean AS
WITH bounds AS (
    SELECT
        MIN(CAST(date AS DATE)) AS min_d,
        MAX(CAST(date AS DATE)) AS max_d
    FROM bronze.train
),
date_grid AS (
    SELECT CAST(gs AS DATE) AS date
    FROM bounds, generate_series(min_d, max_d, INTERVAL 1 DAY) AS t(gs)
),
pairs AS (
    SELECT DISTINCT
        CAST(store_nbr AS INTEGER) AS store_nbr,
        TRIM(CAST(family AS VARCHAR)) AS family
    FROM bronze.train
),
full_grid AS (
    SELECT
        d.date,
        p.store_nbr,
        p.family
    FROM date_grid d
    CROSS JOIN pairs p
)
SELECT
    g.date,
    g.store_nbr,
    g.family,
    GREATEST(COALESCE(CAST(t.sales AS DOUBLE), 0.0), 0.0) AS sales,
    COALESCE(CAST(t.onpromotion AS INTEGER), 0) AS onpromotion,
    CASE WHEN t.date IS NULL THEN TRUE ELSE FALSE END AS is_missing_day
FROM full_grid g
LEFT JOIN bronze.train t
  ON g.date = CAST(t.date AS DATE)
 AND g.store_nbr = CAST(t.store_nbr AS INTEGER)
 AND g.family = TRIM(CAST(t.family AS VARCHAR))
ORDER BY g.date, g.store_nbr, g.family;
