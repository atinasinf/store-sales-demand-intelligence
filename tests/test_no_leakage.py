"""DS-01 (Part 1): Time-based validation split & metric tests against data leakage.

Owner: TV1 | Reviewer: TV2 (QA-11)
Run: pytest -v tests/test_no_leakage.py -k "split"
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.validation import (  # noqa: E402
    EVAL_SPLITS,
    get_split_masks,
    get_splits,
    load_config,
    mae,
    pinball_loss,
    rmsle,
)

CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
PARQUET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"


def test_split_boundaries_and_horizon_on_parquet() -> None:
    """Verify strict time order, 16-day contiguous blocks, and exact grid counts on ml_base_dataset.parquet."""
    assert CONFIG_PATH.is_file(), f"Config not found: {CONFIG_PATH}"
    assert PARQUET_PATH.is_file(), f"Parquet artifact not found: {PARQUET_PATH}"

    cfg = load_config(CONFIG_PATH)
    assert load_config() == cfg
    horizon = int(cfg["forecast"]["horizon"])
    assert horizon == 16

    df = pd.read_parquet(PARQUET_PATH, columns=["date", "store_nbr", "family"])
    dates_ts = pd.to_datetime(df["date"])
    splits = get_splits(df, cfg, split_names=EVAL_SPLITS)

    expected_rows_per_eval = horizon * 54 * 33  # 28,512 rows per 16-day block
    prev_eval_max: pd.Timestamp | None = None

    for name in EVAL_SPLITS:
        train_mask, eval_mask = splits[name]
        sp = cfg["splits"][name]
        eval_start = pd.Timestamp(sp.get("val_start", sp.get("test_start")))
        eval_end = pd.Timestamp(sp.get("val_end", sp.get("test_end")))

        train_dates = dates_ts[train_mask]
        eval_dates = dates_ts[eval_mask]

        assert train_dates.min() == pd.Timestamp(sp["train_start"])
        assert train_dates.max() == pd.Timestamp(sp["train_end"])
        assert eval_dates.min() == eval_start
        assert eval_dates.max() == eval_end
        assert train_dates.max() < eval_dates.min()

        assert eval_dates.nunique() == 16
        assert (eval_dates.max() - eval_dates.min()).days + 1 == 16

        eval_df = df.loc[eval_mask]
        assert len(eval_df) == expected_rows_per_eval
        assert not eval_df.duplicated(subset=["date", "store_nbr", "family"]).any()

        if prev_eval_max is not None:
            assert prev_eval_max < eval_dates.min()
        prev_eval_max = eval_dates.max()


def test_split_handles_object_date_and_datetime64() -> None:
    """Verify get_split_masks yields identical masks for datetime.date objects and datetime64[ns]."""
    cfg = load_config(CONFIG_PATH)
    date_range = pd.date_range("2013-01-01", "2017-08-15", freq="D")
    s_dt64 = pd.Series(date_range)
    s_obj = pd.Series(date_range.date, dtype=object)

    for split_name in EVAL_SPLITS:
        tr_dt, ev_dt = get_split_masks(s_dt64, cfg, split_name)
        tr_obj, ev_obj = get_split_masks(s_obj, cfg, split_name)
        assert tr_dt.equals(tr_obj)
        assert ev_dt.equals(ev_obj)


def test_split_order_agnostic_and_overlap_guard() -> None:
    """Verify get_splits accepts descending split_names while still rejecting overlapping eval windows."""
    cfg = load_config()
    df_dates = pd.DataFrame(
        {"date": pd.date_range("2013-01-01", "2017-08-15", freq="D")}
    )

    desc_order = ("local_test", "fold_2", "fold_1")
    desc_splits = get_splits(df_dates, cfg, split_names=desc_order)
    assert tuple(desc_splits.keys()) == desc_order

    overlap_eval_cfg = {
        "forecast": {"horizon": 16},
        "splits": {
            "f1": {
                "train_start": "2017-06-01",
                "train_end": "2017-06-28",
                "val_start": "2017-06-29",
                "val_end": "2017-07-14",
            },
            "f2": {
                "train_start": "2017-06-01",
                "train_end": "2017-07-10",
                "val_start": "2017-07-11",
                "val_end": "2017-07-26",
            },
        },
    }
    with pytest.raises(AssertionError, match="TIME ORDER VIOLATION"):
        get_splits(df_dates, overlap_eval_cfg, split_names=("f2", "f1"))


def test_split_rejects_time_order_violation_and_wrong_horizon() -> None:
    """Verify get_split_masks rejects overlapping train/eval windows and non-16-day horizons."""
    dates = pd.Series(pd.date_range("2017-06-01", "2017-07-20", freq="D"))

    overlap_cfg = {
        "forecast": {"horizon": 16},
        "splits": {
            "bad_overlap": {
                "train_start": "2017-06-01",
                "train_end": "2017-06-29",
                "val_start": "2017-06-29",
                "val_end": "2017-07-14",
            }
        },
    }
    with pytest.raises(AssertionError, match="TIME ORDER VIOLATION"):
        get_split_masks(dates, overlap_cfg, "bad_overlap")

    short_cfg = {
        "forecast": {"horizon": 16},
        "splits": {
            "bad_short": {
                "train_start": "2017-06-01",
                "train_end": "2017-06-28",
                "val_start": "2017-06-29",
                "val_end": "2017-07-13",  # 15 days
            }
        },
    }
    with pytest.raises(AssertionError, match="HORIZON != 16"):
        get_split_masks(dates, short_cfg, "bad_short")

    # 16 unique days spread over a 17-calendar-day span (missing 2017-07-05)
    gapped_dates = dates[dates != pd.Timestamp("2017-07-05")].reset_index(drop=True)
    gap_cfg = {
        "forecast": {"horizon": 16},
        "splits": {
            "bad_gap": {
                "train_start": "2017-06-01",
                "train_end": "2017-06-28",
                "val_start": "2017-06-29",
                "val_end": "2017-07-15",
            }
        },
    }
    with pytest.raises(AssertionError, match="Eval span is 17 calendar days"):
        get_split_masks(gapped_dates, gap_cfg, "bad_gap")

    missing_bounds_cfg = {
        "forecast": {"horizon": 16},
        "splits": {
            "bad_keys": {
                "train_start": "2017-06-01",
                "train_end": "2017-06-28",
            }
        },
    }
    with pytest.raises(KeyError, match="Missing eval date bounds"):
        get_split_masks(dates, missing_bounds_cfg, "bad_keys")


def test_metrics_rmsle_mae_pinball_values_and_edges() -> None:
    """Verify RMSLE, MAE, and Pinball Loss exact values, clipping, symmetry/asymmetry, and guards."""
    y_true = np.array([0.0, 3.0, 15.0])
    assert rmsle(y_true, y_true) == 0.0
    assert mae(y_true, y_true) == 0.0
    assert pinball_loss(y_true, y_true, 0.5) == 0.0

    # Negative predictions must be clipped to 0.0 before log1p / MAE / Pinball
    y_pred = np.array([-5.0, 7.0, 10.0])
    expected_rmsle = np.sqrt(
        np.mean(
            (np.log1p(np.array([0.0, 7.0, 10.0])) - np.log1p(y_true)) ** 2
        )
    )
    expected_mae = np.mean(np.abs(y_true - np.array([0.0, 7.0, 10.0])))
    assert rmsle(y_true, y_pred) == pytest.approx(expected_rmsle, rel=1e-12)
    assert mae(y_true, y_pred) == pytest.approx(expected_mae, rel=1e-12)
    assert pinball_loss(y_true, y_pred, 0.5) == pytest.approx(
        0.5 * expected_mae, rel=1e-12
    )

    # Pinball asymmetry: under-prediction penalized more at alpha=0.90; over-prediction at alpha=0.10
    loss_low = pinball_loss([10.0], [4.0], alpha=0.10)
    loss_high = pinball_loss([10.0], [4.0], alpha=0.90)
    assert loss_low == pytest.approx(0.6, rel=1e-12)
    assert loss_high == pytest.approx(5.4, rel=1e-12)
    assert loss_high > loss_low

    over_low = pinball_loss([4.0], [10.0], alpha=0.10)
    over_high = pinball_loss([4.0], [10.0], alpha=0.90)
    assert over_low == pytest.approx(5.4, rel=1e-12)
    assert over_high == pytest.approx(0.6, rel=1e-12)
    assert over_low > over_high

    with pytest.raises(ValueError, match="empty"):
        rmsle([], [])
    with pytest.raises(ValueError, match="Shape mismatch"):
        mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        rmsle([1.0, np.nan], [1.0, 2.0])
    for bad_alpha in (0.0, 1.0, -0.1, True):
        with pytest.raises(ValueError, match="alpha"):
            pinball_loss([1.0], [1.0], alpha=bad_alpha)


# --- Part 2 (DS-05a / DS-05b): Feature schemas and perturbation tests ---
from src.features.features_base import (  # noqa: E402
    BASE_FEATURE_COLUMNS,
    build_base_features,
    split_xy,
)
from src.features.features_full import (  # noqa: E402
    FORBIDDEN_COLUMNS as FULL_FORBIDDEN_COLUMNS,
    FULL_FEATURE_COLUMNS,
    UNSUPERVISED_FEATURE_COLUMNS,
    build_full_features,
    split_xy as split_full_xy,
)


def assert_perturbation_invariant(
    df: pd.DataFrame,
    cfg: dict,
    eval_mask: pd.Series,
    feature_fn,
    feature_cols: list[str],
) -> None:
    """Corrupt Val/Test `sales` to 999999.0 and assert eval features are bit-identical."""
    eval_dates = set(pd.to_datetime(df.loc[eval_mask, "date"]).unique())

    orig_out = feature_fn(df, cfg)
    orig_eval = pd.to_datetime(orig_out["date"]).isin(eval_dates)
    X1 = orig_out.loc[orig_eval, feature_cols].reset_index(drop=True)

    df_bad = df.copy()
    df_bad.loc[eval_mask, "sales"] = 999999.0
    bad_out = feature_fn(df_bad, cfg)
    bad_eval = pd.to_datetime(bad_out["date"]).isin(eval_dates)
    X2 = bad_out.loc[bad_eval, feature_cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(X1, X2, check_exact=True)


def test_base_features_schema_and_forbidden_columns() -> None:
    """Verify X_base has exact 28 DA-04 columns and excludes all forbidden/leakage fields."""
    assert len(BASE_FEATURE_COLUMNS) == 28
    assert len(set(BASE_FEATURE_COLUMNS)) == 28

    forbidden = {
        "transactions_day",
        "dcoilwtico_ffill",
        "is_anomaly_day",
        "is_missing_day",
        "sales",
        "date",
    }
    assert forbidden.isdisjoint(BASE_FEATURE_COLUMNS)

    horizon = int(load_config(CONFIG_PATH)["forecast"]["horizon"])
    for col in BASE_FEATURE_COLUMNS:
        if col.startswith("sales_lag_"):
            assert int(col.rsplit("_", 1)[-1]) >= horizon
        if col.startswith("oil_lag"):
            assert int(col.replace("oil_lag", "")) >= horizon


def test_perturbation_no_leakage() -> None:
    """Run DS-05a Perturbation Test across fold_1, fold_2, and local_test."""
    assert PARQUET_PATH.is_file(), f"Missing parquet artifact: {PARQUET_PATH}"
    cfg = load_config(CONFIG_PATH)
    df = pd.read_parquet(PARQUET_PATH)

    # Subset representative stores (keeps runtime fast while testing exact full-calendar lags)
    sample_stores = (1, 2, 44, 52)
    df_sub = df[df["store_nbr"].isin(sample_stores)].reset_index(drop=True)

    base_sub = build_base_features(df_sub, cfg)
    X_all, y_all = split_xy(base_sub)
    assert list(X_all.columns) == BASE_FEATURE_COLUMNS
    assert len(y_all) == len(df_sub)
    assert "transactions_day" not in base_sub.columns
    assert "dcoilwtico_ffill" not in base_sub.columns

    for split_name in EVAL_SPLITS:
        _, eval_mask_sub = get_split_masks(df_sub["date"], cfg, split_name)
        assert_perturbation_invariant(
            df=df_sub,
            cfg=cfg,
            eval_mask=eval_mask_sub,
            feature_fn=build_base_features,
            feature_cols=BASE_FEATURE_COLUMNS,
        )

        _, eval_mask_out = get_split_masks(base_sub["date"], cfg, split_name)
        assert int(base_sub.loc[eval_mask_out, BASE_FEATURE_COLUMNS].isna().sum().sum()) == 0


def test_full_features_schema_and_forbidden_columns() -> None:
    """Verify the 30 ordered X_full features, exclusions and minimum lags."""
    assert len(FULL_FEATURE_COLUMNS) == len(set(FULL_FEATURE_COLUMNS)) == 30
    assert UNSUPERVISED_FEATURE_COLUMNS == ["ml_cluster_id", "anomaly_cnt_28d"]
    assert FULL_FEATURE_COLUMNS == [*BASE_FEATURE_COLUMNS, *UNSUPERVISED_FEATURE_COLUMNS]
    forbidden = FULL_FORBIDDEN_COLUMNS | {"is_missing_day", "sales", "date"}
    assert forbidden.isdisjoint(FULL_FEATURE_COLUMNS)

    horizon = int(load_config(CONFIG_PATH)["forecast"]["horizon"])
    for col in FULL_FEATURE_COLUMNS:
        if col.startswith("sales_lag_"):
            assert int(col.removeprefix("sales_lag_")) >= horizon
        elif col.startswith("oil_lag"):
            assert int(col.removeprefix("oil_lag")) >= horizon


def test_perturbation_full_features_no_leakage() -> None:
    """Changing every sale after each cutoff must leave all eval features unchanged."""
    cfg = load_config(CONFIG_PATH)
    horizon = int(cfg["forecast"]["horizon"])
    # Keep all stores for K-Means and match the row order used by build_base_features.
    sample_families = ("GROCERY I", "PRODUCE", "BOOKS")
    keys = ["store_nbr", "family", "date"]
    df_sub = pd.read_parquet(
        PARQUET_PATH, filters=[("family", "in", sample_families)]
    ).sort_values(keys, ignore_index=True)
    assert df_sub["store_nbr"].nunique() == 54
    assert set(df_sub["family"]) == set(sample_families)
    assert len(df_sub) == 54 * len(sample_families) * 1688

    for split_name in EVAL_SPLITS:
        # Rebuild from raw rows both times, including IsolationForest and K-Means.
        orig_out = build_full_features(df_sub, cfg, split_name=split_name)
        X_all, y_all = split_full_xy(orig_out)
        assert list(X_all.columns) == FULL_FEATURE_COLUMNS
        assert len(X_all) == len(y_all) == len(df_sub)
        assert FULL_FORBIDDEN_COLUMNS.isdisjoint(X_all.columns)
        pd.testing.assert_frame_equal(orig_out[keys], df_sub[keys], check_exact=True)

        train_mask, eval_mask = get_split_masks(df_sub["date"], cfg, split_name)
        train_end = pd.Timestamp(cfg["splits"][split_name]["train_end"])
        future_mask = pd.to_datetime(df_sub["date"]) > train_end
        assert not future_mask[train_mask].any()
        assert future_mask[eval_mask].all()
        assert eval_mask.sum() == horizon * 54 * len(sample_families)

        df_bad = df_sub.copy()
        df_bad.loc[future_mask, "sales"] = 999999.0
        bad_out = build_full_features(df_bad, cfg, split_name=split_name)
        pd.testing.assert_frame_equal(bad_out[keys], df_sub[keys], check_exact=True)
        X1 = X_all.loc[eval_mask]
        X2 = bad_out.loc[eval_mask, FULL_FEATURE_COLUMNS]
        pd.testing.assert_frame_equal(X1, X2, check_exact=True, obj=f"{split_name} X_full")

        assert not X1.isna().any().any(), split_name
        counts = X1["anomaly_cnt_28d"]
        assert np.isfinite(counts).all() and (counts >= 0).all()
        clusters = X1["ml_cluster_id"]
        assert np.issubdtype(clusters.dtype, np.integer)
        assert (clusters >= 0).all() and clusters.nunique() >= 3
        per_store = X1.groupby("store_nbr")["ml_cluster_id"].nunique()
        assert len(per_store) == 54 and per_store.eq(1).all()

