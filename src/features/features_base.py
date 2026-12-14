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


def build_base_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Build leak-free `X_base` table retaining `date` and `sales` for splits/joining."""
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
    return out[["date", "sales", *BASE_FEATURE_COLUMNS]]


def split_xy(base_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model feature matrix `X_base` (28 cols) and target `y` (`sales`)."""
    return base_df[BASE_FEATURE_COLUMNS].copy(), base_df["sales"].copy()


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
