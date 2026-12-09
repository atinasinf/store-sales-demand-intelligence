-- DE-05: Silver Layer — Oil (forward-fill only) & Store-Level Daily Holidays
-- Owner: TV2 | Reviewer: TV1 (QA-04, QA-05)
-- Idempotent: safe to re-run repeatedly via CREATE OR REPLACE TABLE.

CREATE SCHEMA IF NOT EXISTS silver;

-- =============================================================================
-- 1. silver.oil_clean
-- Continuous calendar grid from MIN(train.date) to MAX(test.date).
-- Forward-fill (ffill) strictly uses past/current valid values (NO bfill).
-- Only the leading NULL at the very start of the series (2013-01-01) falls
-- back to the earliest available valid price (2013-01-02 = 93.14).
-- =============================================================================
CREATE OR REPLACE TABLE silver.oil_clean AS
WITH date_span AS (
    SELECT CAST(gs AS DATE) AS date
    FROM (SELECT MIN(CAST(date AS DATE)) AS d1 FROM bronze.train),
         (SELECT MAX(CAST(date AS DATE)) AS d2 FROM bronze.test),
         generate_series(d1, d2, INTERVAL 1 DAY) AS t(gs)
),
joined AS (
    SELECT
        d.date,
        CAST(o.dcoilwtico AS DOUBLE) AS dcoilwtico_raw
    FROM date_span d
    LEFT JOIN bronze.oil o
      ON d.date = CAST(o.date AS DATE)
),
ffilled AS (
    SELECT
        date,
        dcoilwtico_raw,
        LAST_VALUE(dcoilwtico_raw IGNORE NULLS) OVER (
            ORDER BY date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS dcoilwtico_ffill_step
    FROM joined
)
SELECT
    date,
    dcoilwtico_raw,
    COALESCE(
        dcoilwtico_ffill_step,
        (SELECT dcoilwtico_raw FROM joined WHERE dcoilwtico_raw IS NOT NULL ORDER BY date LIMIT 1)
    ) AS dcoilwtico_ffill
FROM ffilled
ORDER BY date;

-- =============================================================================
-- 2. silver.holidays_store_daily
-- Rules:
--   - Exclude rows with transferred = TRUE (original holiday moved elsewhere).
--   - Keep type = 'Transfer' (actual observed day off), 'Work Day', 'Event',
--     'Holiday', 'Bridge', 'Additional'.
--   - Map National (all 54 stores), Regional (locale_name = stores.state),
--     Local (locale_name = stores.city).
--   - Aggregate to exact grain (date, store_nbr) with 3 independent flags:
--     is_holiday_off, is_work_day, is_event.
-- =============================================================================
CREATE OR REPLACE TABLE silver.holidays_store_daily AS
WITH active_holidays AS (
    SELECT
        CAST(date AS DATE) AS date,
        TRIM(CAST(type AS VARCHAR)) AS type,
        TRIM(CAST(locale AS VARCHAR)) AS locale,
        TRIM(CAST(locale_name AS VARCHAR)) AS locale_name
    FROM bronze.holidays_events
    WHERE COALESCE(CAST(transferred AS BOOLEAN), FALSE) = FALSE
),
matched AS (
    SELECT
        h.date,
        CAST(s.store_nbr AS INTEGER) AS store_nbr,
        h.type,
        h.locale
    FROM active_holidays h
    JOIN bronze.stores s
      ON (h.locale = 'National')
      OR (h.locale = 'Regional' AND h.locale_name = TRIM(CAST(s.state AS VARCHAR)))
      OR (h.locale = 'Local'    AND h.locale_name = TRIM(CAST(s.city AS VARCHAR)))
)
SELECT
    date,
    store_nbr,
    MAX(CASE WHEN type IN ('Holiday', 'Transfer', 'Bridge', 'Additional') THEN 1 ELSE 0 END) AS is_holiday_off,
    MAX(CASE WHEN type IN ('Holiday', 'Transfer', 'Bridge', 'Additional') AND locale = 'National' THEN 1 ELSE 0 END) AS is_national_holiday,
    MAX(CASE WHEN type IN ('Holiday', 'Transfer', 'Bridge', 'Additional') AND locale = 'Regional' THEN 1 ELSE 0 END) AS is_regional_holiday,
    MAX(CASE WHEN type IN ('Holiday', 'Transfer', 'Bridge', 'Additional') AND locale = 'Local'    THEN 1 ELSE 0 END) AS is_local_holiday,
    MAX(CASE WHEN type = 'Work Day' THEN 1 ELSE 0 END) AS is_work_day,
    MAX(CASE WHEN type = 'Event'    THEN 1 ELSE 0 END) AS is_event,
    CAST(COUNT(*) AS INTEGER) AS holiday_event_count
FROM matched
GROUP BY date, store_nbr
ORDER BY date, store_nbr;
