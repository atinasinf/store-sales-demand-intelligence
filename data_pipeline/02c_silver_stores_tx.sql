-- DE-06: Silver Layer — Stores & Transactions
-- Owner: TV3 | Reviewer: TV2
-- Idempotent: safe to re-run repeatedly via CREATE OR REPLACE TABLE.

CREATE SCHEMA IF NOT EXISTS silver;

-- =============================================================================
-- 1. silver.stores_clean
-- Grain: unique (store_nbr) — 54 stores
-- Rules:
--   - Normalize text fields (city, state, store_type) with TRIM().
--   - Rename `type` -> `store_type` and `cluster` -> `orig_cluster_kaggle`
--     so Kaggle's static cluster is never confused with per-fold `ml_cluster_id` (DS-03).
--   - Match store_nbr (INTEGER) type with silver.sales_clean (DE-04) & DE-05 tables.
-- =============================================================================
CREATE OR REPLACE TABLE silver.stores_clean AS
SELECT
    CAST(store_nbr AS INTEGER) AS store_nbr,
    TRIM(CAST(city AS VARCHAR)) AS city,
    TRIM(CAST(state AS VARCHAR)) AS state,
    TRIM(CAST(type AS VARCHAR)) AS store_type,
    CAST(cluster AS INTEGER) AS orig_cluster_kaggle
FROM bronze.stores
ORDER BY store_nbr;

-- =============================================================================
-- 2. silver.transactions_clean
-- Grain: unique (date, store_nbr)
-- Rules:
--   - Enforce transactions >= 0 and non-null.
--   - IMPORTANT: transactions.csv ends at 2017-08-15 (end of train.csv) and does
--     NOT exist for test.csv (2017-08-16..2017-08-31).
--   - Only used for EDA/DA (aggregated at store-day grain, NEVER summed across
--     33 product families). FORBIDDEN as a day-d feature in GĐ3 ML models.
-- =============================================================================
CREATE OR REPLACE TABLE silver.transactions_clean AS
SELECT
    CAST(date AS DATE) AS date,
    CAST(store_nbr AS INTEGER) AS store_nbr,
    CAST(transactions AS INTEGER) AS transactions
FROM bronze.transactions
WHERE transactions IS NOT NULL
  AND CAST(transactions AS INTEGER) >= 0
ORDER BY date, store_nbr;
