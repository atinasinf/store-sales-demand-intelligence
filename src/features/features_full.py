"""DS-05b: Full Feature Matrix (`X_full`, 30 features) joining DS-05a + DS-02 + DS-03.

Owner: TV3 | Reviewer: TV1
Aligned with `docs/feature_hypotheses.md` (DA-04) and `config/config.yaml`:
  - Reuses `build_base_features` (28 columns) from `src.features.features_base`.
  - Fits `IsolationForest` (`DS-02`) and `KMeans` (`DS-03`) STRICTLY on each fold's
    Train split (`date <= train_end`) — never reading precomputed Parquet clusters.
  - Shifts Train anomaly flags by `horizon` (16 days) on the full calendar grid
    before rolling 28 days, producing `anomaly_cnt_28d` with 0 NaNs and 0 leakage.
  - Merges `ml_cluster_id` (`many_to_one` on `store_nbr`) without touching `orig_cluster_kaggle`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.anomaly import (  # noqa: E402
    build_lagged_anomaly_feature,
    fit_train_anomalies,
)
from src.features.clustering import fit_fold_clusters  # noqa: E402
from src.features.features_base import (  # noqa: E402
    BASE_FEATURE_COLUMNS,
    build_base_features,
)

UNSUPERVISED_FEATURE_COLUMNS: list[str] = [
    "ml_cluster_id",
    "anomaly_cnt_28d",
]
FULL_FEATURE_COLUMNS: list[str] = [
    *BASE_FEATURE_COLUMNS,
    *UNSUPERVISED_FEATURE_COLUMNS,
]
FORBIDDEN_COLUMNS: set[str] = {
    "is_anomaly_day",
    "transactions",
    "transactions_day",
    "dcoilwtico_ffill",
    "orig_cluster_kaggle",
}


def build_full_features(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    split_name: str,
    base_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build leak-free `X_full` (30 features) retaining `date` and `sales` for splits."""
    splits = cfg.get("splits", {})
    if split_name not in splits:
        valid_names = ", ".join(sorted(splits))
        raise ValueError(
            f"Unknown split_name '{split_name}'. Valid splits in config: [{valid_names}]"
        )

    sp = splits[split_name]
    train_start = pd.Timestamp(sp["train_start"])
    train_end = pd.Timestamp(sp["train_end"])

    horizon = int(cfg["forecast"]["horizon"])
    seed = int(cfg["project"]["random_seed"])

    iso_cfg = cfg["unsupervised"]["isolation_forest"]
    contamination = float(iso_cfg["contamination"])
    lag_window_days = int(iso_cfg["lag_window_days"])

    km_cfg = cfg["unsupervised"]["kmeans"]
    k_candidates = [int(k) for k in km_cfg["k_candidates"]]
    n_init = int(km_cfg["n_init"])
    min_cluster_size = int(km_cfg["min_cluster_size"])

    # 1. Reuse DS-05a base features (28 cols) cleanly without duplicating lag/rolling logic
    work_base = build_base_features(df, cfg) if base_df is None else base_df.copy()
    n_rows_base = len(work_base)
    orig_index = work_base.index

    # 2. Slice STRICT Train window (date <= train_end) before fitting unsupervised models
    dates_ts = pd.to_datetime(df["date"])
    train_mask = (dates_ts >= train_start) & (dates_ts <= train_end)
    train_df = df.loc[train_mask]
    assert not train_df.empty, f"Empty Train split for '{split_name}'"
    assert pd.to_datetime(train_df["date"]).max() <= train_end, (
        f"TIME ORDER VIOLATION: Train data exceeds {train_end.date()} for '{split_name}'"
    )

    # 3. Fit DS-02 IsolationForest on Train only -> lag 16d + 28d rolling on full grid
    train_flags = fit_train_anomalies(
        train_df,
        contamination=contamination,
        seed=seed,
    ).copy()
    train_flags["date"] = pd.to_datetime(train_flags["date"])

    full_grid = work_base[["store_nbr", "date"]].drop_duplicates().copy()
    full_grid["date"] = pd.to_datetime(full_grid["date"])

    anomaly_feat = build_lagged_anomaly_feature(
        train_flags_df=train_flags,
        full_grid_df=full_grid,
        horizon=horizon,
        window=lag_window_days,
    ).rename(columns={"date": "_merge_date"})

    work_base["_merge_date"] = pd.to_datetime(work_base["date"])
    full_df = work_base.merge(
        anomaly_feat[["store_nbr", "_merge_date", "anomaly_cnt_28d"]],
        on=["store_nbr", "_merge_date"],
        how="left",
        validate="many_to_one",
    )
    full_df.drop(columns=["_merge_date"], inplace=True)

    # 4. Fit DS-03 K-Means on Train only -> map ml_cluster_id by store_nbr
    cluster_res = fit_fold_clusters(
        train_df=train_df,
        k_candidates=k_candidates,
        n_init=n_init,
        min_cluster_size=min_cluster_size,
        seed=seed,
    )
    cluster_map = cluster_res["profiles"][["store_nbr", "ml_cluster_id"]].copy()
    full_df = full_df.merge(
        cluster_map,
        on="store_nbr",
        how="left",
        validate="many_to_one",
    )

    # Restore exact base row alignment and enforce clean dtypes/schema
    full_df.index = orig_index
    full_df["ml_cluster_id"] = full_df["ml_cluster_id"].astype(np.int64)
    full_df["anomaly_cnt_28d"] = full_df["anomaly_cnt_28d"].astype(float)
    full_df = full_df[["date", "sales", *FULL_FEATURE_COLUMNS]]

    # 5. Mandatory integrity & anti-leakage assertions
    assert len(full_df) == n_rows_base, (
        f"Row count mismatch after unsupervised joins: base={n_rows_base}, full={len(full_df)}"
    )
    assert full_df.index.equals(orig_index), "Row index alignment broken in build_full_features!"
    assert int(full_df["anomaly_cnt_28d"].isna().sum()) == 0, (
        "NaN values detected in `anomaly_cnt_28d`!"
    )
    assert int(full_df["ml_cluster_id"].isna().sum()) == 0, (
        "NaN values detected in `ml_cluster_id`!"
    )
    assert len(FULL_FEATURE_COLUMNS) == 30, (
        f"Expected 30 full features (28 base + 2 unsupervised), got {len(FULL_FEATURE_COLUMNS)}"
    )
    assert FORBIDDEN_COLUMNS.isdisjoint(FULL_FEATURE_COLUMNS), (
        "Forbidden column detected in FULL_FEATURE_COLUMNS!"
    )
    assert FORBIDDEN_COLUMNS.isdisjoint(full_df.columns), (
        "Forbidden column detected in build_full_features output!"
    )

    return full_df


def split_xy(full_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model feature matrix `X_full` (30 cols) and target `y` (`sales`)."""
    return full_df[FULL_FEATURE_COLUMNS].copy(), full_df["sales"].copy()


def main() -> None:
    """Smoke check DS-05b across fold_1, fold_2, and local_test on ml_base_dataset.parquet."""
    root = REPO_ROOT
    cfg = yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(root / "data" / "artifacts" / "ml_base_dataset.parquet")

    t_base0 = time.perf_counter()
    shared_base = build_base_features(df, cfg)
    t_base = time.perf_counter() - t_base0
    print(f"Computed shared X_base: shape={shared_base.shape} in {t_base:.2f}s")

    dates_ts = pd.to_datetime(shared_base["date"])
    for split_name in ("fold_1", "fold_2", "local_test"):
        sp = cfg["splits"][split_name]
        eval_start = pd.Timestamp(sp.get("val_start", sp.get("test_start")))
        eval_end = pd.Timestamp(sp.get("val_end", sp.get("test_end")))
        eval_mask = (dates_ts >= eval_start) & (dates_ts <= eval_end)

        t0 = time.perf_counter()
        # Run full end-to-end on fold_1 without shared_base to exercise default 3-arg path too
        full_df = build_full_features(
            df,
            cfg,
            split_name,
            base_df=None if split_name == "fold_1" else shared_base,
        )
        X, y = split_xy(full_df)
        dt = time.perf_counter() - t0

        eval_X = X.loc[eval_mask]
        eval_nans = int(eval_X.isna().sum().sum())
        clusters = sorted(int(c) for c in eval_X["ml_cluster_id"].unique())
        anom_max = float(eval_X["anomaly_cnt_28d"].max())

        assert list(X.columns) == FULL_FEATURE_COLUMNS
        assert len(X) == len(df) and len(y) == len(df)
        assert eval_nans == 0, f"Found {eval_nans} NaNs on Eval of {split_name}!"

        print(
            f"[{split_name}] full_df={full_df.shape} | X_full={X.shape} (+2 cols: {UNSUPERVISED_FEATURE_COLUMNS}) | "
            f"eval_rows={len(eval_X):,} | eval_NaNs={eval_nans} | clusters={clusters} | "
            f"eval_anom_max={anom_max:.0f} | time={dt:.2f}s"
        )


if __name__ == "__main__":
    main()
