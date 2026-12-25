"""DS-05a: Base Feature Matrix (`X_base`, 28 features) for horizon = 16 days.

Owner: TV2 | Reviewer: TV1 (QA-13)
Aligned with `docs/feature_hypotheses.md` (DA-04) and `config/config.yaml`:
  - Sorts by (store_nbr, family, date) and asserts unique grain.
  - Builds safe sales lags (>= horizon) and rolling stats after `shift(horizon)`.
  - Replaces contemporaneous `dcoilwtico_ffill(d)` with safe daily `oil_lag16`
    and `oil_lag28` (prevents future oil leakage across T+1..T+16).
  - Drops `transactions_day` and all non-feature / leakage-prone columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

BASE_FEATURE_COLUMNS: list[str] = [
    # Calendar (7)
    "year",
    "quarter",
    "month",
    "day",
    "day_of_week",
    "is_weekend",
    "is_payday_cycle",
    # Store & Family identifiers / attributes (5)
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
    # Sales lags >= 16 (4)
    "sales_lag_16",
    "sales_lag_21",
    "sales_lag_28",
    "sales_lag_35",
    # Sales rolling stats after shift(16) (6)
    "sales_roll_mean_7",
    "sales_roll_mean_14",
    "sales_roll_mean_28",
    "sales_roll_std_7",
    "sales_roll_std_14",
    "sales_roll_std_28",
    # Exogenous known at forecast origin T (4)
    "onpromotion",
    "is_holiday_off",
    "is_work_day",
    "is_event",
    # Safe oil lags >= 16 (2)
    "oil_lag16",
    "oil_lag28",
]

OIL_LAGS: tuple[int, ...] = (16, 28)


def _compute_oil_lags(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Compute daily `oil_lag16` and `oil_lag28` on unique sorted dates."""
    oil_daily = (
        df[["date", "dcoilwtico_ffill"]]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    assert not oil_daily["date"].duplicated().any(), "Duplicate date in oil_daily!"
    for lag in OIL_LAGS:
        assert lag >= horizon, f"Oil lag {lag} < horizon {horizon} causes leakage!"
        oil_daily[f"oil_lag{lag}"] = oil_daily["dcoilwtico_ffill"].shift(lag)
    return oil_daily[["date", *(f"oil_lag{lag}" for lag in OIL_LAGS)]]


V2_ADDED: list[str] = [
    "sales_lag_364",
    "sales_lag_365",
    "sales_lag_364_roll_mean_14",
    "day_of_year",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_holiday_weekend",
    "is_event_clean",
    "promo_roll_mean_7",
    "promo_roll_mean_28",
    "promo_ratio_28d",
    "promo_lag_1",
    "promo_lag_7",
]
BASE_FEATURE_COLUMNS_V2: list[str] = [
    c for c in BASE_FEATURE_COLUMNS if c != "is_event"
] + V2_ADDED


def get_base_columns(feature_version: str = "v4") -> list[str]:
    """Return ordered feature column list for `v4` (28 cols) or `v2` (40 cols)."""
    if feature_version == "v4":
        return BASE_FEATURE_COLUMNS.copy()
    if feature_version == "v2":
        return BASE_FEATURE_COLUMNS_V2.copy()
    raise ValueError(f"Unsupported feature_version={feature_version!r}")


def _v2_calendar(out: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Build store-date causal holiday bridge flags and earthquake-free `is_event_clean`."""
    import duckdb

    path = Path(__file__).resolve().parents[2] / "data/warehouse/store_sales.duckdb"
    period = cfg["v41"]["features_v2"]["terremoto_manabi"]
    keys = ["store_nbr", "date"]
    start = out["date"].min() - pd.Timedelta(days=2)
    stop = out["date"].max() + pd.Timedelta(days=2)
    with duckdb.connect(str(path), read_only=True) as con:
        ev = con.execute(
            """
            SELECT DISTINCT s.store_nbr, CAST(h.date AS DATE) AS date
            FROM bronze.holidays_events h CROSS JOIN bronze.stores s
            WHERE NOT h.transferred AND TRIM(h.type) = 'Event'
              AND NOT (h.date BETWEEN ?::DATE AND ?::DATE
                       AND TRIM(h.description) ILIKE 'Terremoto Manabi%')
              AND (h.locale = 'National'
                   OR (h.locale = 'Regional' AND h.locale_name = s.state)
                   OR (h.locale = 'Local' AND h.locale_name = s.city))
            """,
            [period["start"], period["end"]],
        ).df()
        holidays = con.execute(
            """
            SELECT store_nbr, date_key AS date, is_holiday_off
            FROM gold.dim_holiday_store_daily
            WHERE date_key BETWEEN ? AND ?
            """,
            [start, stop],
        ).df()
    for table in (ev, holidays):
        table["date"] = pd.to_datetime(table["date"]).astype("datetime64[ns]")
    grid = pd.MultiIndex.from_product(
        [out["store_nbr"].unique(), pd.date_range(start, stop)], names=keys
    ).to_frame(index=False)
    grid = grid.merge(holidays, on=keys, how="left", validate="one_to_one")
    grid["is_holiday_off"] = grid["is_holiday_off"].fillna(0).astype("int8")
    h = grid.groupby("store_nbr", sort=False)["is_holiday_off"]
    prev, nxt = h.shift(1), h.shift(-1)
    dow = grid["date"].dt.dayofweek
    grid["is_day_before_holiday"] = nxt.eq(1).astype("int8")
    grid["is_day_after_holiday"] = prev.eq(1).astype("int8")
    sat = dow.eq(5) & (prev.eq(1) | h.shift(-2).eq(1))
    sun = dow.eq(6) & (h.shift(2).eq(1) | nxt.eq(1))
    grid["is_holiday_weekend"] = (sat | sun).astype("int8")
    grid["is_event_clean"] = (
        pd.MultiIndex.from_frame(grid[keys])
        .isin(pd.MultiIndex.from_frame(ev[keys]))
        .astype("int8")
    )
    return grid.drop(columns="is_holiday_off")


def _add_v2(out: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Append causal yearly sales lags, promo rolling/lag features, and v2 calendar flags."""
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    keys = ["store_nbr", "family"]
    g = out.groupby(keys, sort=False, observed=True)
    if g["date"].diff().dropna().ne(pd.Timedelta(days=1)).any():
        raise ValueError("Missing date in a store-family series")
    out["sales_lag_364"] = g["sales"].shift(364)
    out["sales_lag_365"] = g["sales"].shift(365)
    out["sales_lag_364_roll_mean_14"] = (
        out.groupby(keys, sort=False, observed=True)["sales_lag_364"]
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
    )
    out["day_of_year"] = out["date"].dt.dayofyear
    promo = g["onpromotion"]
    for w in (7, 28):
        out[f"promo_roll_mean_{w}"] = promo.transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
    out["promo_ratio_28d"] = out["onpromotion"] / (out["promo_roll_mean_28"] + 1e-6)
    for k in (1, 7):
        out[f"promo_lag_{k}"] = promo.shift(k)
    return out.merge(
        _v2_calendar(out, cfg),
        on=["store_nbr", "date"],
        how="left",
        sort=False,
        validate="many_to_one",
    )


def build_base_features(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    feature_version: str = "v4",
    *,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build leak-free `X_base` (`v4` 28 cols or `v2` 40 cols) retaining `date` and `sales`."""
    if config is not None and cfg is not None:
        raise ValueError("Supply either config or cfg")
    cfg = config if config is not None else cfg
    if cfg is None:
        raise ValueError("Missing config")
    columns = get_base_columns(feature_version)
    horizon = int(cfg["forecast"]["horizon"])
    lags = [int(lag) for lag in cfg["forecast"]["lags"]]
    windows = [int(w) for w in cfg["forecast"]["rolling_windows"]]

    out = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True).copy()
    assert not out.duplicated(["store_nbr", "family", "date"]).any(), (
        "Duplicate (store_nbr, family, date) keys detected!"
    )

    g = out.groupby(["store_nbr", "family"], sort=False)["sales"]
    for lag in lags:
        assert lag >= horizon, f"Lag {lag} < horizon {horizon} causes leakage!"
        out[f"sales_lag_{lag}"] = g.shift(lag)

    shifted = g.shift(horizon)
    out["_shifted_sales"] = shifted
    g_shifted = out.groupby(["store_nbr", "family"], sort=False)["_shifted_sales"]
    for w in windows:
        out[f"sales_roll_mean_{w}"] = g_shifted.transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
        out[f"sales_roll_std_{w}"] = (
            g_shifted.transform(lambda s: s.rolling(w, min_periods=2).std())
            .fillna(0.0)
        )
    out.drop(columns=["_shifted_sales"], inplace=True)

    # Safe daily oil lags (>= horizon) instead of contemporaneous dcoilwtico_ffill
    oil_lags_df = _compute_oil_lags(out, horizon=horizon)
    out = out.merge(oil_lags_df, on="date", how="left", validate="many_to_one")

    # Explicitly drop forbidden / unused columns and enforce fixed output schema
    out.drop(
        columns=["transactions_day", "dcoilwtico_ffill"],
        errors="ignore",
        inplace=True,
    )
    if feature_version == "v2":
        out = _add_v2(out, cfg)
    return out[["date", "sales", *columns]]


def split_xy(
    base_df: pd.DataFrame, feature_version: str = "v4"
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model feature matrix `X_base` (`v4` 28 cols or `v2` 40 cols) and target `y`."""
    columns = get_base_columns(feature_version)
    return base_df[columns].copy(), base_df["sales"].copy()


def build_train_filter_and_weights(
    train_df: pd.DataFrame,
    filter_pre_opening: bool = True,
    use_time_decay: bool = False,
    early_weight: float = 0.4,
) -> tuple[pd.Series, np.ndarray]:
    """Build per-fold Train-only pre-first-positive-sale mask and optional time-decay weights."""
    if not 0 < early_weight <= 1:
        raise ValueError("early_weight must be in (0, 1]")
    date = pd.to_datetime(train_df["date"])
    pos = train_df["sales"].gt(0)
    first_positive_sale_date = (
        date.where(pos).groupby(train_df["store_nbr"], sort=False).transform("min")
    )
    keep = pd.Series(True, index=train_df.index, dtype=bool)
    if filter_pre_opening:
        keep = first_positive_sale_date.isna() | date.ge(first_positive_sale_date)
    weights = np.ones(len(train_df), dtype="float64")
    if use_time_decay:
        early = date.between("2013-01-01", "2014-03-31")
        weights[early.to_numpy()] = early_weight
    return keep, weights


def main() -> None:
    """Smoke check DS-05a on ml_base_dataset.parquet."""
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(root / "data" / "artifacts" / "ml_base_dataset.parquet")

    base_df = build_base_features(df, cfg)
    X, y = split_xy(base_df)
    assert list(X.columns) == BASE_FEATURE_COLUMNS
    assert len(X.columns) == 28
    assert len(X) == len(df)
    assert "transactions_day" not in base_df.columns
    assert "dcoilwtico_ffill" not in base_df.columns
    print(
        f"DS-05a OK! base_df={base_df.shape}, X_base={X.shape}, y={y.shape}, "
        f"features={len(BASE_FEATURE_COLUMNS)}"
    )


if __name__ == "__main__":
    main()
