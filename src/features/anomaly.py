"""DS-02: Anomaly Detection using per-fold Isolation Forest.

Owner: TV2 | Reviewer: TV3 (QA-12)
Rules:
  - Fit IsolationForest ONLY on each fold's Train split (never on Val/Test).
  - Never pass contemporaneous `is_anomaly_day(d)` as an ML feature.
  - Merge Train flags onto `full_grid_df` (Train + Val/Test) BEFORE calling
    `.shift(horizon).rolling(window, min_periods=1).sum().fillna(0.0)` so
    Val/Test rows receive exact historical counts with 0 NaNs and 0 leakage.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest

ANOMALY_FEATURES = ["daily_sales", "sales_deviation_28d", "promo_family_count"]


def _build_store_daily_features(train_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate (store_nbr, family, date) rows to (store_nbr, date) in Train."""
    work = train_df[["store_nbr", "date", "sales", "onpromotion"]].copy()
    work["_promo_flag"] = (work["onpromotion"] > 0).astype(int)

    daily = (
        work.groupby(["store_nbr", "date"], as_index=False)
        .agg(
            daily_sales=("sales", "sum"),
            promo_family_count=("_promo_flag", "sum"),
        )
        .sort_values(["store_nbr", "date"])
        .reset_index(drop=True)
    )
    daily["sales_mean_28d"] = (
        daily.groupby("store_nbr")["daily_sales"]
        .transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    )
    daily["sales_deviation_28d"] = (
        daily["daily_sales"] - daily["sales_mean_28d"]
    ).fillna(0.0)
    return daily


def fit_train_anomalies(
    train_df: pd.DataFrame,
    contamination: float = 0.01,
    seed: int = 42,
    return_details: bool = False,
) -> pd.DataFrame:
    """Fit IsolationForest on Train only and flag anomalous (store_nbr, date) pairs."""
    daily = _build_store_daily_features(train_df)
    model = IsolationForest(
        contamination=contamination,
        random_state=seed,
        n_estimators=200,
        n_jobs=-1,
    )
    preds = model.fit_predict(daily[ANOMALY_FEATURES])
    daily["is_anomaly_day"] = (preds == -1).astype(int)

    if return_details:
        return daily
    return daily[["store_nbr", "date", "is_anomaly_day"]]


def build_lagged_anomaly_feature(
    train_flags_df: pd.DataFrame,
    full_grid_df: pd.DataFrame,
    horizon: int = 16,
    window: int = 28,
) -> pd.DataFrame:
    """Build lagged historical anomaly count `anomaly_cnt_28d` with 0 NaNs."""
    keys = ["store_nbr", "date"]
    df = (
        full_grid_df[keys]
        .drop_duplicates()
        .sort_values(keys)
        .merge(
            train_flags_df[keys + ["is_anomaly_day"]],
            on=keys,
            how="left",
            validate="one_to_one",
        )
    )
    # For evaluation day d = T + k (k = 1..16), d - 16 <= T lies strictly in Train.
    df["anomaly_cnt_28d"] = (
        df.groupby("store_nbr")["is_anomaly_day"]
        .transform(
            lambda s: s.shift(horizon).rolling(window, min_periods=1).sum()
        )
        .fillna(0.0)
    )
    return df[["store_nbr", "date", "anomaly_cnt_28d"]]


def _observed_store_daily(frame: pd.DataFrame) -> pd.DataFrame:
    """Build store-day anomaly features keeping only genuinely observed days."""
    keys = ["store_nbr", "date"]
    daily = _build_store_daily_features(frame)
    if "is_missing_day" not in frame:
        return daily
    missing = frame.groupby(keys, as_index=False)["is_missing_day"].all()
    daily = daily.merge(missing, on=keys, validate="one_to_one")
    return daily.loc[~daily["is_missing_day"].astype(bool)].reset_index(drop=True)


def build_anomaly_feature_for_cutoff(
    df: pd.DataFrame,
    fit_end_date: str | pd.Timestamp,
    horizon: int = 16,
    window: int = 28,
    contamination: float = 0.01,
    n_estimators: int = 500,
    max_samples: int | float | str = 256,
    random_state: int = 42,
    score_end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Fit IsolationForest up to `fit_end_date` and score up to `score_end_date` (default: `fit_end_date`)."""
    if horizon != 16 or window != 28:
        raise ValueError("v4.1 requires horizon=16 and window=28")
    keys = ["store_nbr", "date"]
    x = df.copy(deep=False).assign(date=pd.to_datetime(df["date"]).dt.normalize())
    fit_end = pd.Timestamp(fit_end_date).normalize()
    score_end = fit_end if score_end_date is None else pd.Timestamp(score_end_date).normalize()
    if score_end < fit_end:
        raise ValueError("score_end_date cannot precede fit_end_date")
    if (
        x[keys].isna().any().any()
        or not x["date"].eq(fit_end).any()
        or not x["date"].eq(score_end).any()
    ):
        raise ValueError("Missing key or cutoff outside the calendar")
    grid = x[keys].drop_duplicates().sort_values(keys)
    gaps = grid.groupby("store_nbr")["date"].diff().dropna()
    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Calendar has gaps")

    obs_fit = _observed_store_daily(x.loc[x["date"].le(fit_end)])
    if obs_fit.empty:
        raise ValueError("No observed store-days before fit_end_date")

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    ).fit(obs_fit[ANOMALY_FEATURES])

    obs_score = (
        obs_fit
        if score_end == fit_end
        else _observed_store_daily(x.loc[x["date"].le(score_end)])
    )
    flags = obs_score[keys].copy()
    flags["is_anomaly_day"] = (model.predict(obs_score[ANOMALY_FEATURES]) == -1).astype("int8")
    return build_lagged_anomaly_feature(
        flags, grid, horizon=horizon, window=window
    )


def _get_fold_masks(
    dates: pd.Series, cfg: dict, split_name: str
) -> tuple[pd.Series, pd.Series]:
    """Build strict chronological Train and Val/Test boolean masks from config."""
    sp = cfg["splits"][split_name]
    eval_start = pd.Timestamp(sp.get("val_start", sp.get("test_start")))
    eval_end = pd.Timestamp(sp.get("val_end", sp.get("test_end")))
    train_start = pd.Timestamp(sp["train_start"])
    train_end = pd.Timestamp(sp["train_end"])

    dt = pd.to_datetime(dates)
    tr_mask = (dt >= train_start) & (dt <= train_end)
    ev_mask = (dt >= eval_start) & (dt <= eval_end)
    assert dt[tr_mask].max() < dt[ev_mask].min(), f"Time order violation in {split_name}!"
    assert int(dt[ev_mask].nunique()) == int(cfg["forecast"]["horizon"]), (
        f"Expected horizon={cfg['forecast']['horizon']} in {split_name}"
    )
    return tr_mask, ev_mask


def main() -> None:
    """Run DS-02 verification across fold_1, fold_2, and local_test + EDA audit."""
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(
        root / "data" / "artifacts" / "ml_base_dataset.parquet",
        columns=["store_nbr", "date", "sales", "onpromotion"],
    )

    iso_cfg = cfg["unsupervised"]["isolation_forest"]
    contamination = float(iso_cfg["contamination"])
    window = int(iso_cfg["lag_window_days"])
    horizon = int(cfg["forecast"]["horizon"])
    seed = int(cfg["project"]["random_seed"])

    print(
        f"DS-02 Config: contamination={contamination}, seed={seed}, "
        f"horizon={horizon}, window={window}"
    )

    last_details: pd.DataFrame | None = None
    for split_name in ("fold_1", "fold_2", "local_test"):
        tr_mask, ev_mask = _get_fold_masks(df["date"], cfg, split_name)
        train_df = df.loc[tr_mask]
        full_df = df.loc[tr_mask | ev_mask]

        flags_detail = fit_train_anomalies(
            train_df, contamination=contamination, seed=seed, return_details=True
        )
        flags = flags_detail[["store_nbr", "date", "is_anomaly_day"]]
        feat = build_lagged_anomaly_feature(
            flags, full_df, horizon=horizon, window=window
        )

        # Verify 0 NaNs across full_df and specifically on Val/Test
        assert int(feat["anomaly_cnt_28d"].isna().sum()) == 0
        eval_dates = set(pd.to_datetime(df.loc[ev_mask, "date"]).unique())
        eval_feat = feat[pd.to_datetime(feat["date"]).isin(eval_dates)]
        assert int(eval_feat["anomaly_cnt_28d"].isna().sum()) == 0

        # Perturbation test: corrupt Val/Test sales -> anomaly_cnt_28d must be identical
        df_corrupt = full_df.copy()
        ev_in_full = pd.to_datetime(df_corrupt["date"]).isin(eval_dates)
        df_corrupt.loc[ev_in_full, "sales"] = 999999.0
        flags_corrupt = fit_train_anomalies(
            df_corrupt.loc[~ev_in_full], contamination=contamination, seed=seed
        )
        feat_corrupt = build_lagged_anomaly_feature(
            flags_corrupt, df_corrupt, horizon=horizon, window=window
        )
        pd.testing.assert_frame_equal(feat, feat_corrupt, check_exact=True)

        n_anom = int(flags["is_anomaly_day"].sum())
        print(
            f"  [{split_name}] train_days={pd.to_datetime(train_df['date']).nunique():,} | "
            f"flagged_store_days={n_anom:,} ({100.0 * n_anom / len(flags):.2f}%) | "
            f"eval_cnt_max={feat['anomaly_cnt_28d'].max():.0f} | 0 NaN & Perturbation OK"
        )
        last_details = flags_detail

    assert last_details is not None
    anoms = last_details.loc[last_details["is_anomaly_day"] == 1].copy()
    anoms["date_str"] = pd.to_datetime(anoms["date"]).dt.strftime("%Y-%m-%d")

    print("\n=== Top 15 Store-Days Flagged by Isolation Forest (local_test Train) ===")
    print(
        anoms.sort_values("daily_sales", ascending=False)[
            ["date_str", "store_nbr", "daily_sales", "sales_deviation_28d", "promo_family_count"]
        ]
        .head(15)
        .to_string(index=False)
    )

    print("\n=== Earthquake Window Check (2016-04-16 .. 2016-04-21) ===")
    eq = anoms[(anoms["date_str"] >= "2016-04-16") & (anoms["date_str"] <= "2016-04-21")]
    print(
        eq.groupby("date_str", as_index=False)
        .agg(
            flagged_stores=("store_nbr", "count"),
            max_daily_sales=("daily_sales", "max"),
            max_deviation_28d=("sales_deviation_28d", "max"),
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
