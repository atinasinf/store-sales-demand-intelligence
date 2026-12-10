-- DE-07: Gold Layer — Star Schema (1 Fact + 5 Dimensions)
-- Owner: TV1 | Reviewer: TV2 (QA-02)
-- Idempotent: safe to re-run repeatedly via CREATE OR REPLACE TABLE.

CREATE SCHEMA IF NOT EXISTS gold;

-- =============================================================================
-- 1. gold.dim_date
-- Grain: unique (date_key) — continuous calendar MIN(train.date)..MAX(test.date)
-- =============================================================================
CREATE OR REPLACE TABLE gold.dim_date AS
SELECT
    date AS date_key,
    CAST(EXTRACT(YEAR FROM date) AS INTEGER) AS year,
    CAST(EXTRACT(QUARTER FROM date) AS INTEGER) AS quarter,
    CAST(EXTRACT(MONTH FROM date) AS INTEGER) AS month,
    CAST(EXTRACT(DAY FROM date) AS INTEGER) AS day,
    CAST(EXTRACT(ISODOW FROM date) AS INTEGER) AS day_of_week, -- 1=Mon .. 7=Sun
    CASE WHEN EXTRACT(ISODOW FROM date) IN (6, 7) THEN 1 ELSE 0 END AS is_weekend,
    CAST(EXTRACT(WEEK FROM date) AS INTEGER) AS week_of_year,
    CAST(EXTRACT(DOY FROM date) AS INTEGER) AS day_of_year,
    CASE
        WHEN EXTRACT(DAY FROM date) = 15 OR date = LAST_DAY(date) THEN 1
        ELSE 0
    END AS is_payday_cycle
FROM silver.oil_clean
ORDER BY date;

-- =============================================================================
-- 2. gold.dim_store
-- Grain: unique (store_nbr) — 54 stores
-- =============================================================================
CREATE OR REPLACE TABLE gold.dim_store AS
SELECT
    store_nbr,
    city,
    state,
    store_type,
    orig_cluster_kaggle
FROM silver.stores_clean
ORDER BY store_nbr;

-- =============================================================================
-- 3. gold.dim_product_family
-- Grain: unique (family_id) & unique (family_name) — 33 product families
-- Note: `is_core_family` is populated downstream in DA-02 from config/core_families.json.
-- =============================================================================
CREATE OR REPLACE TABLE gold.dim_product_family AS
SELECT
    CAST(ROW_NUMBER() OVER (ORDER BY family) AS INTEGER) AS family_id,
    family AS family_name
FROM (
    SELECT DISTINCT family
    FROM silver.sales_clean
) f
ORDER BY family_id;

-- =============================================================================
-- 4. gold.dim_holiday_store_daily
-- Grain: unique (date_key, store_nbr)
-- =============================================================================
CREATE OR REPLACE TABLE gold.dim_holiday_store_daily AS
SELECT
    date AS date_key,
    store_nbr,
    is_holiday_off,
    is_national_holiday,
    is_regional_holiday,
    is_local_holiday,
    is_work_day,
    is_event,
    holiday_event_count
FROM silver.holidays_store_daily
ORDER BY date, store_nbr;

-- =============================================================================
-- 5. gold.dim_oil_daily
-- Grain: unique (date_key) — forward-filled WTI oil price (NO bfill)
-- =============================================================================
CREATE OR REPLACE TABLE gold.dim_oil_daily AS
SELECT
    date AS date_key,
    dcoilwtico_raw,
    dcoilwtico_ffill
FROM silver.oil_clean
ORDER BY date;

-- =============================================================================
-- 6. gold.fact_sales_daily
-- Grain: unique (date_key, store_nbr, family_id)
-- Note: `transactions_day` is at (date_key, store_nbr) grain; NEVER sum across
--       33 product families and FORBIDDEN as a day-d feature in GĐ3 ML models.
-- =============================================================================
CREATE OR REPLACE TABLE gold.fact_sales_daily AS
SELECT
    s.date AS date_key,
    s.store_nbr,
    f.family_id,
    s.family,
    s.sales,
    s.onpromotion,
    t.transactions AS transactions_day,
    s.is_missing_day
FROM silver.sales_clean s
JOIN gold.dim_product_family f
  ON s.family = f.family_name
LEFT JOIN silver.transactions_clean t
  ON s.date = t.date
 AND s.store_nbr = t.store_nbr
ORDER BY s.date, s.store_nbr, f.family_id;
