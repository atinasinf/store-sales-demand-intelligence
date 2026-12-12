-- DA-05: Gold Data Marts for Streamlit Dashboard (Pages 1 & 2)
-- Owner: TV2 | Reviewer: TV1
-- Idempotent: safe to re-run repeatedly via CREATE OR REPLACE TABLE.
-- Conventions aligned with DA-02:
--   - Zero-sales rates exclude calendar-fill rows (is_missing_day = FALSE).
--   - Top 10 Core Families locked from config/core_families.json (2016-06-29..2017-06-28).
--   - Holiday flags kept strictly independent: is_holiday_off, is_work_day, is_event.
--   - transactions_day is at (date_key, store_nbr) grain: aggregate with MAX() per store-day,
--     NEVER SUM() across 33 product families.

CREATE SCHEMA IF NOT EXISTS gold;

-- =============================================================================
-- 1. gold.mart_kpi_daily
-- Grain: unique (date_key, store_nbr, family) — 1:1 with gold.fact_sales_daily.
-- Serves Page 1 (KPI cards, time series, weekday seasonality, payday effect)
-- and detailed arbitrary date-range filtering on Page 2.
-- =============================================================================
CREATE OR REPLACE TABLE gold.mart_kpi_daily AS
SELECT
    f.date_key,
    d.year,
    d.quarter,
    d.month,
    d.day_of_week,
    d.is_weekend,
    d.is_payday_cycle,
    f.store_nbr,
    st.city,
    st.state,
    st.store_type,
    st.orig_cluster_kaggle,
    f.family_id,
    pf.family_name AS family,
    CASE
        WHEN pf.family_name IN (
            'GROCERY I', 'BEVERAGES', 'PRODUCE', 'CLEANING', 'DAIRY',
            'BREAD/BAKERY', 'POULTRY', 'MEATS', 'PERSONAL CARE', 'DELI'
        ) THEN 1
        ELSE 0
    END AS is_core_family,
    f.sales,
    f.onpromotion,
    CASE WHEN f.onpromotion > 0 THEN 1 ELSE 0 END AS is_promo,
    f.transactions_day,
    f.is_missing_day,
    o.dcoilwtico_ffill,
    COALESCE(h.is_holiday_off, 0) AS is_holiday_off,
    COALESCE(h.is_national_holiday, 0) AS is_national_holiday,
    COALESCE(h.is_regional_holiday, 0) AS is_regional_holiday,
    COALESCE(h.is_local_holiday, 0) AS is_local_holiday,
    COALESCE(h.is_work_day, 0) AS is_work_day,
    COALESCE(h.is_event, 0) AS is_event,
    COALESCE(h.holiday_event_count, 0) AS holiday_event_count
FROM gold.fact_sales_daily f
JOIN gold.dim_date d
  ON f.date_key = d.date_key
JOIN gold.dim_store st
  ON f.store_nbr = st.store_nbr
JOIN gold.dim_product_family pf
  ON f.family_id = pf.family_id
JOIN gold.dim_oil_daily o
  ON f.date_key = o.date_key
LEFT JOIN gold.dim_holiday_store_daily h
  ON f.date_key = h.date_key
 AND f.store_nbr = h.store_nbr
ORDER BY f.date_key, f.store_nbr, f.family_id;

-- =============================================================================
-- 2. gold.mart_store_profile
-- Grain: unique (store_nbr) — 54 stores.
-- Two-stage aggregation:
--   Stage 1 (store_day): SUM(sales) & MAX(transactions_day) per (date_key, store_nbr)
--                        on valid observed days (is_missing_day = FALSE).
--   Stage 2 (store_nbr): total/avg/CV sales, store-day & family-level zero-sales %,
--                        and avg daily transactions without 33x double-counting.
-- =============================================================================
CREATE OR REPLACE TABLE gold.mart_store_profile AS
WITH store_day AS (
    SELECT
        f.date_key,
        f.store_nbr,
        SUM(f.sales) AS daily_sales,
        MAX(f.transactions_day) AS daily_transactions,
        COUNT(*) FILTER (WHERE f.sales = 0) AS zero_family_obs_day,
        COUNT(*) AS valid_family_obs_day
    FROM gold.fact_sales_daily f
    WHERE NOT f.is_missing_day
    GROUP BY f.date_key, f.store_nbr
)
SELECT
    sd.store_nbr,
    st.city,
    st.state,
    st.store_type,
    st.orig_cluster_kaggle,
    SUM(sd.daily_sales) AS total_sales,
    AVG(sd.daily_sales) AS avg_daily_sales,
    STDDEV_SAMP(sd.daily_sales) / NULLIF(AVG(sd.daily_sales), 0) AS cv_sales,
    COUNT(*) FILTER (WHERE sd.daily_sales = 0) AS zero_store_days,
    COUNT(*) AS valid_store_days,
    100.0 * COUNT(*) FILTER (WHERE sd.daily_sales = 0) / NULLIF(COUNT(*), 0) AS zero_store_day_pct,
    SUM(sd.zero_family_obs_day) AS zero_family_obs,
    SUM(sd.valid_family_obs_day) AS valid_family_obs,
    100.0 * SUM(sd.zero_family_obs_day) / NULLIF(SUM(sd.valid_family_obs_day), 0) AS zero_sales_family_pct,
    AVG(sd.daily_transactions) AS avg_daily_transactions,
    SUM(sd.daily_transactions) AS total_transactions
FROM store_day sd
JOIN gold.dim_store st
  ON sd.store_nbr = st.store_nbr
GROUP BY sd.store_nbr, st.city, st.state, st.store_type, st.orig_cluster_kaggle
ORDER BY sd.store_nbr;

-- =============================================================================
-- 3. gold.mart_promo_impact
-- Grain: (year, month, store_nbr, family, is_promo, is_holiday_off, is_work_day, is_event)
--        computed on valid observed rows (is_missing_day = FALSE).
-- Stores additive total_sales, obs_count, and zero_obs_count so Dashboard Page 2
-- can filter by store / city / state / store_type / year / month / family / holiday
-- and recompute exact weighted mean sales, promo lift (%), and zero-sales (%)
-- safely (handling zero/missing control groups via NULLIF).
-- =============================================================================
CREATE OR REPLACE TABLE gold.mart_promo_impact AS
SELECT
    d.year,
    d.month,
    f.store_nbr,
    st.city,
    st.state,
    st.store_type,
    pf.family_name AS family,
    CASE
        WHEN pf.family_name IN (
            'GROCERY I', 'BEVERAGES', 'PRODUCE', 'CLEANING', 'DAIRY',
            'BREAD/BAKERY', 'POULTRY', 'MEATS', 'PERSONAL CARE', 'DELI'
        ) THEN 1
        ELSE 0
    END AS is_core_family,
    CASE WHEN f.onpromotion > 0 THEN 1 ELSE 0 END AS is_promo,
    COALESCE(h.is_holiday_off, 0) AS is_holiday_off,
    COALESCE(h.is_work_day, 0) AS is_work_day,
    COALESCE(h.is_event, 0) AS is_event,
    SUM(f.sales) AS total_sales,
    COUNT(*) AS obs_count,
    COUNT(*) FILTER (WHERE f.sales = 0) AS zero_obs_count,
    SUM(f.sales) / NULLIF(COUNT(*), 0) AS avg_sales,
    100.0 * COUNT(*) FILTER (WHERE f.sales = 0) / NULLIF(COUNT(*), 0) AS zero_sales_pct
FROM gold.fact_sales_daily f
JOIN gold.dim_date d
  ON f.date_key = d.date_key
JOIN gold.dim_store st
  ON f.store_nbr = st.store_nbr
JOIN gold.dim_product_family pf
  ON f.family_id = pf.family_id
LEFT JOIN gold.dim_holiday_store_daily h
  ON f.date_key = h.date_key
 AND f.store_nbr = h.store_nbr
WHERE NOT f.is_missing_day
GROUP BY
    d.year,
    d.month,
    f.store_nbr,
    st.city,
    st.state,
    st.store_type,
    pf.family_name,
    is_core_family,
    is_promo,
    COALESCE(h.is_holiday_off, 0),
    COALESCE(h.is_work_day, 0),
    COALESCE(h.is_event, 0)
ORDER BY d.year, d.month, f.store_nbr, pf.family_name, is_promo;
