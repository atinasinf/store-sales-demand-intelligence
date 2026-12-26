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


# --- Part 3 (ML v4.1 / T023): 5-Fold Expanding CV, Feature v2 & Internal Cutoff Anti-Leakage ---
from src.features.features_base import (  # noqa: E402
    BASE_FEATURE_COLUMNS_V2,
    build_train_filter_and_weights,
    get_base_columns,
)
from src.features.features_full import (  # noqa: E402
    FULL_FEATURE_COLUMNS_V2,
    get_full_columns,
)
from src.models.validation import (  # noqa: E402
    CV_FOLD_ORDER_V41,
    get_cv_folds_v41,
    get_local_test_split,
)

V2_EXPECTED_ADDED_COLUMNS: tuple[str, ...] = (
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
)
V2_PROMO_COLUMNS: tuple[str, ...] = (
    "promo_roll_mean_7",
    "promo_roll_mean_28",
    "promo_ratio_28d",
    "promo_lag_1",
    "promo_lag_7",
)


def _extract_sales_lag_days(col: str) -> int:
    """Parse leading lag integer from names like `sales_lag_16` or `sales_lag_364_roll_mean_14`."""
    return int(col.removeprefix("sales_lag_").split("_", 1)[0])


def test_v41_cv_folds_and_local_test_row_counts_on_parquet() -> None:
    """Verify v4.1 5-fold CV and local_test preserve 1-day gaps, 32d/16d spans, and 28,512 eval rows."""
    cfg = load_config(CONFIG_PATH)
    horizon = int(cfg["v41"]["cv"]["horizon_days"])
    inner_val_days = int(cfg["v41"]["cv"]["inner_val_days"])
    assert horizon == 16
    assert inner_val_days == 32

    df = pd.read_parquet(PARQUET_PATH, columns=["date", "store_nbr", "family"])
    dates_ts = pd.to_datetime(df["date"]).dt.normalize()
    expected_eval_rows = horizon * 54 * 33  # 28,512 rows per 16-day block

    cv_folds = get_cv_folds_v41(cfg)
    assert tuple(f["fold_name"] for f in cv_folds) == CV_FOLD_ORDER_V41

    prev_outer_end: pd.Timestamp | None = None
    for fold in cv_folds:
        assert "train_end" not in fold, f"Ambiguous key 'train_end' in CV fold {fold['fold_name']}"
        ite = pd.Timestamp(fold["inner_train_end"])
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        assert (ivs - ite).days == 1
        assert (ive - ivs).days + 1 == inner_val_days
        assert (ovs - ive).days == 1
        assert (ove - ovs).days + 1 == horizon

        inner_val_mask = (dates_ts >= ivs) & (dates_ts <= ive)
        outer_val_mask = (dates_ts >= ovs) & (dates_ts <= ove)
        assert int(dates_ts[inner_val_mask].nunique()) == inner_val_days
        assert int(dates_ts[outer_val_mask].nunique()) == horizon

        outer_df = df.loc[outer_val_mask]
        assert len(outer_df) == expected_eval_rows, fold["fold_name"]
        assert not outer_df.duplicated(subset=["date", "store_nbr", "family"]).any()

        if prev_outer_end is not None:
            assert prev_outer_end < ovs
        prev_outer_end = ove

    lt = get_local_test_split(cfg)
    lt_train_end = pd.Timestamp(lt["train_end"])
    lt_start = pd.Timestamp(lt["test_start"])
    lt_end = pd.Timestamp(lt["test_end"])
    assert (lt_start - lt_train_end).days == 1
    assert (lt_end - lt_start).days + 1 == horizon

    lt_mask = (dates_ts >= lt_start) & (dates_ts <= lt_end)
    lt_df = df.loc[lt_mask]
    assert int(dates_ts[lt_mask].nunique()) == horizon
    assert len(lt_df) == expected_eval_rows
    assert not lt_df.duplicated(subset=["date", "store_nbr", "family"]).any()


def test_v2_feature_schemas_and_forbidden_columns() -> None:
    """Verify X_base_v2 (40 cols) and X_full_v2 (42 cols) ban promo_lead_1 and enforce lags >= 16."""
    cfg = load_config(CONFIG_PATH)
    horizon = int(cfg["forecast"]["horizon"])

    base_v2 = get_base_columns("v2")
    full_v2 = get_full_columns("v2")
    assert base_v2 == BASE_FEATURE_COLUMNS_V2
    assert full_v2 == FULL_FEATURE_COLUMNS_V2
    assert len(base_v2) == len(set(base_v2)) == 40
    assert len(full_v2) == len(set(full_v2)) == 42
    assert full_v2 == [*base_v2, *UNSUPERVISED_FEATURE_COLUMNS]

    for col in V2_EXPECTED_ADDED_COLUMNS:
        assert col in base_v2
        assert col in full_v2

    cfg_forbidden = set(cfg["v41"]["features_v2"]["forbidden_columns"])
    assert "promo_lead_1" in cfg_forbidden
    forbidden = (
        FULL_FORBIDDEN_COLUMNS
        | cfg_forbidden
        | {"promo_lead_1", "is_event", "is_missing_day", "sales", "date"}
    )
    assert forbidden.isdisjoint(base_v2)
    assert forbidden.isdisjoint(full_v2)

    for col in full_v2:
        if col.startswith("sales_lag_"):
            assert _extract_sales_lag_days(col) >= horizon, f"Unsafe lag column: {col}"
        elif col.startswith("oil_lag"):
            assert int(col.removeprefix("oil_lag")) >= horizon, f"Unsafe oil lag column: {col}"


def test_train_filter_and_weights_store52_cv_season_and_causal_bounds() -> None:
    """Verify Train-only pre-opening filter keeps Store 52 in cv_season and applies time-decay weights."""
    cfg = load_config(CONFIG_PATH)
    cv_folds = {f["fold_name"]: f for f in get_cv_folds_v41(cfg)}

    df = pd.read_parquet(PARQUET_PATH, columns=["date", "store_nbr", "family", "sales"])
    dates_ts = pd.to_datetime(df["date"]).dt.normalize()

    # In cv_season (both inner_train <= 2016-06-28 and full train <= 2016-07-30), Store 52 has 0 positive sales.
    for cutoff_key in ("inner_train_end", "inner_val_end"):
        cutoff = pd.Timestamp(cv_folds["cv_season"][cutoff_key])
        train_cv = df.loc[dates_ts <= cutoff].copy()
        s52_mask = train_cv["store_nbr"] == 52
        assert bool(s52_mask.any())
        assert int((train_cv.loc[s52_mask, "sales"] > 0).sum()) == 0

        keep, weights = build_train_filter_and_weights(
            train_cv, filter_pre_opening=True, use_time_decay=False
        )
        assert keep.index.equals(train_cv.index)
        assert bool(keep.loc[s52_mask].all()), (
            f"Store 52 must be 100% retained in cv_season ({cutoff_key})!"
        )
        assert train_cv.loc[keep, "store_nbr"].nunique() == 54
        assert float(keep.mean()) < 1.0, "Expected pre-opening rows of later-opening stores to be filtered"
        assert np.all(weights == 1.0)

        # For every store that DOES have positive sales in Train, kept rows must be >= first_positive_sale_date.
        tr_dates = pd.to_datetime(train_cv["date"]).dt.normalize()
        first_pos = tr_dates.where(train_cv["sales"] > 0).groupby(train_cv["store_nbr"]).transform("min")
        has_pos = first_pos.notna()
        assert bool((tr_dates.loc[keep & has_pos] >= first_pos.loc[keep & has_pos]).all())
        assert bool((tr_dates.loc[(~keep) & has_pos] < first_pos.loc[(~keep) & has_pos]).all())

    # Contrast with fold_2 (<= 2017-07-14): Store 52 opened on 2017-04-20 so pre-opening zeros ARE filtered there.
    f2_cutoff = pd.Timestamp(cv_folds["fold_2"]["inner_val_end"])
    train_f2 = df.loc[dates_ts <= f2_cutoff].copy()
    keep_f2, weights_f2 = build_train_filter_and_weights(
        train_f2, filter_pre_opening=True, use_time_decay=True, early_weight=0.4
    )
    s52_f2 = train_f2["store_nbr"] == 52
    assert bool((~keep_f2.loc[s52_f2]).any()), "Expected Store 52 pre-opening rows filtered in fold_2"
    assert bool(keep_f2.loc[s52_f2].any()), "Expected Store 52 active rows retained in fold_2"
    assert train_f2.loc[keep_f2, "store_nbr"].nunique() == 54

    f2_dates = pd.to_datetime(train_f2["date"]).dt.normalize()
    early_mask = f2_dates.between("2013-01-01", "2014-03-31").to_numpy()
    assert np.allclose(weights_f2[early_mask], 0.4)
    assert np.allclose(weights_f2[~early_mask], 1.0)


def test_perturbation_base_features_v2_sales_and_causal_promo() -> None:
    """Verify X_base_v2 is bit-identical under future sales perturbation and causal under future promo changes."""
    cfg = load_config(CONFIG_PATH)
    df = pd.read_parquet(PARQUET_PATH)
    sample_stores = (1, 2, 44, 52)
    df_sub = df.loc[df["store_nbr"].isin(sample_stores)].reset_index(drop=True)

    base_v4 = build_base_features(df_sub, cfg, feature_version="v4")
    base_v2 = build_base_features(df_sub, cfg, feature_version="v2")
    X_v2, y_v2 = split_xy(base_v2, feature_version="v2")
    assert list(X_v2.columns) == BASE_FEATURE_COLUMNS_V2
    assert len(X_v2) == len(y_v2) == len(df_sub)
    assert "promo_lead_1" not in base_v2.columns

    # Verify Terremoto Manabi earthquake window (2016-04-16..2016-05-16) is cleaned in is_event_clean vs v4 is_event.
    eq_cfg = cfg["v41"]["features_v2"]["terremoto_manabi"]
    v4_dates = pd.to_datetime(base_v4["date"]).dt.normalize()
    v2_dates = pd.to_datetime(base_v2["date"]).dt.normalize()
    eq_mask_v4 = v4_dates.between(eq_cfg["start"], eq_cfg["end"])
    eq_mask_v2 = v2_dates.between(eq_cfg["start"], eq_cfg["end"])
    assert int(base_v4.loc[eq_mask_v4, "is_event"].sum()) > int(
        base_v2.loc[eq_mask_v2, "is_event_clean"].sum()
    )
    assert int(base_v2.loc[~eq_mask_v2, "is_event_clean"].sum()) > 0, (
        "is_event_clean must retain genuine non-earthquake events outside Terremoto Manabi"
    )

    # Verify exact causal promo lag/rolling formulas on a single store-family series.
    s1_g1 = base_v2.loc[(base_v2["store_nbr"] == 1) & (base_v2["family"] == "GROCERY I")].reset_index(drop=True)
    assert np.allclose(
        s1_g1["promo_lag_1"].iloc[1:].to_numpy(),
        s1_g1["onpromotion"].iloc[:-1].to_numpy(),
    )
    assert np.allclose(
        s1_g1["promo_lag_7"].iloc[7:].to_numpy(),
        s1_g1["onpromotion"].iloc[:-7].to_numpy(),
    )
    assert np.allclose(
        s1_g1["promo_roll_mean_7"].to_numpy(),
        s1_g1["onpromotion"].rolling(7, min_periods=1).mean().to_numpy(),
    )

    # 1. Sales perturbation across all 5 v4.1 CV outer_val blocks and local_test.
    sub_dates = pd.to_datetime(df_sub["date"]).dt.normalize()
    eval_windows: list[tuple[str, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = [
        (
            f["fold_name"],
            pd.Timestamp(f["inner_val_end"]),
            pd.Timestamp(f["outer_val_start"]),
            pd.Timestamp(f["outer_val_end"]),
        )
        for f in get_cv_folds_v41(cfg)
    ]
    lt = get_local_test_split(cfg)
    eval_windows.append(
        (
            "local_test",
            pd.Timestamp(lt["train_end"]),
            pd.Timestamp(lt["test_start"]),
            pd.Timestamp(lt["test_end"]),
        )
    )

    for split_name, cutoff, ev_start, ev_end in eval_windows:
        future_mask = sub_dates > cutoff
        df_bad = df_sub.copy()
        df_bad.loc[future_mask, "sales"] = 999999.0
        bad_v2 = build_base_features(df_bad, cfg, feature_version="v2")

        orig_ev = v2_dates.between(ev_start, ev_end)
        bad_ev = pd.to_datetime(bad_v2["date"]).dt.normalize().between(ev_start, ev_end)
        X1 = base_v2.loc[orig_ev, BASE_FEATURE_COLUMNS_V2].reset_index(drop=True)
        X2 = bad_v2.loc[bad_ev, BASE_FEATURE_COLUMNS_V2].reset_index(drop=True)
        pd.testing.assert_frame_equal(X1, X2, check_exact=True, obj=f"{split_name} X_base_v2")
        assert int(X1.isna().sum().sum()) == 0, f"NaN detected in {split_name} X_base_v2"

    # 2. Causal promo perturbation: corrupting future onpromotion must NOT change historical promo features.
    promo_cutoff = pd.Timestamp("2017-06-28")
    df_promo_bad = df_sub.copy()
    df_promo_bad.loc[sub_dates > promo_cutoff, "onpromotion"] = 9999
    bad_promo_v2 = build_base_features(df_promo_bad, cfg, feature_version="v2")
    hist_mask_orig = v2_dates <= promo_cutoff
    hist_mask_bad = pd.to_datetime(bad_promo_v2["date"]).dt.normalize() <= promo_cutoff
    pd.testing.assert_frame_equal(
        base_v2.loc[hist_mask_orig, list(V2_PROMO_COLUMNS)].reset_index(drop=True),
        bad_promo_v2.loc[hist_mask_bad, list(V2_PROMO_COLUMNS)].reset_index(drop=True),
        check_exact=True,
        obj="causal onpromotion features",
    )


def test_perturbation_full_features_v2_no_internal_or_future_leakage() -> None:
    """Verify X_full_v2 (42 cols) has 0 internal inner_val leakage and 0 outer_val/local_test leakage."""
    cfg = load_config(CONFIG_PATH)
    horizon = int(cfg["forecast"]["horizon"])
    sample_families = ("GROCERY I", "PRODUCE", "BOOKS")
    keys = ["store_nbr", "family", "date"]

    df_sub = pd.read_parquet(
        PARQUET_PATH, filters=[("family", "in", sample_families)]
    ).sort_values(keys, ignore_index=True)
    assert df_sub["store_nbr"].nunique() == 54
    assert len(df_sub) == 54 * len(sample_families) * 1688
    sub_dates = pd.to_datetime(df_sub["date"]).dt.normalize()

    cv_by_name = {f["fold_name"]: f for f in get_cv_folds_v41(cfg)}

    # Check cv_season (full v4.1 500/100 to verify Store 52 inactive cluster=0), plus fold_1 and fold_2.
    for fname, n_if, n_km in (("cv_season", 500, 100), ("fold_1", 100, 20), ("fold_2", 100, 20)):
        fold = cv_by_name[fname]
        ite = pd.Timestamp(fold["inner_train_end"])
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        inner_val_mask = sub_dates.between(ivs, ive)
        outer_val_mask = sub_dates.between(ovs, ove)
        assert int(outer_val_mask.sum()) == horizon * 54 * len(sample_families)

        # Tier 1: Internal cutoff (fit_end_date = inner_train_end, score_end_date = None).
        # Corrupting all sales > inner_train_end:
        #   - All 42 columns must be bit-identical on the first `horizon` (16) days of inner_val.
        #   - Both unsupervised columns (`ml_cluster_id`, `anomaly_cnt_28d`) must be bit-identical
        #     across ALL 32 days of inner_val AND all 16 days of outer_val (proving IF & KMeans
        #     never fit on inner_val or outer_val).
        inner_val_first16_mask = sub_dates.between(ivs, ivs + pd.Timedelta(days=horizon - 1))
        df_bad_internal = df_sub.copy()
        df_bad_internal.loc[sub_dates > ite, "sales"] = 999999.0

        orig_internal = build_full_features(
            df_sub,
            fit_end_date=ite,
            config=cfg,
            feature_version="v2",
            n_estimators_if=n_if,
            n_init_km=n_km,
        )
        bad_internal = build_full_features(
            df_bad_internal,
            fit_end_date=ite,
            config=cfg,
            feature_version="v2",
            n_estimators_if=n_if,
            n_init_km=n_km,
        )
        X_orig_int, _ = split_full_xy(orig_internal, feature_version="v2")
        assert list(X_orig_int.columns) == FULL_FEATURE_COLUMNS_V2
        assert "promo_lead_1" not in orig_internal.columns

        pd.testing.assert_frame_equal(
            X_orig_int.loc[inner_val_first16_mask],
            bad_internal.loc[inner_val_first16_mask, FULL_FEATURE_COLUMNS_V2],
            check_exact=True,
            obj=f"{fname} internal inner_val[:16d] X_full_v2",
        )
        for block_label, mask in (("inner_val", inner_val_mask), ("outer_val", outer_val_mask)):
            U1 = X_orig_int.loc[mask, UNSUPERVISED_FEATURE_COLUMNS]
            U2 = bad_internal.loc[mask, UNSUPERVISED_FEATURE_COLUMNS]
            pd.testing.assert_frame_equal(
                U1, U2, check_exact=True, obj=f"{fname} internal {block_label} unsupervised"
            )
            assert int(X_orig_int.loc[mask].isna().sum().sum()) == 0, f"NaN in {fname} {block_label}"

        if fname == "cv_season":
            s52_clusters = X_orig_int.loc[outer_val_mask & (df_sub["store_nbr"] == 52), "ml_cluster_id"]
            assert bool((s52_clusters == 0).all()), "Inactive Store 52 in cv_season must map to cluster 0"

        # Tier 2: Refit/outer_val cutoff (corrupting sales > inner_val_end).
        df_bad_future = df_sub.copy()
        df_bad_future.loc[sub_dates > ive, "sales"] = 999999.0

        for label, fit_d, score_d in (
            ("es_scored_outer", ite, ive),
            ("refit_outer", ive, None),
        ):
            orig_out = build_full_features(
                df_sub,
                fit_end_date=fit_d,
                config=cfg,
                feature_version="v2",
                n_estimators_if=n_if,
                n_init_km=n_km,
                score_end_date=score_d,
            )
            bad_out = build_full_features(
                df_bad_future,
                fit_end_date=fit_d,
                config=cfg,
                feature_version="v2",
                n_estimators_if=n_if,
                n_init_km=n_km,
                score_end_date=score_d,
            )
            X1 = orig_out.loc[outer_val_mask, FULL_FEATURE_COLUMNS_V2]
            X2 = bad_out.loc[outer_val_mask, FULL_FEATURE_COLUMNS_V2]
            pd.testing.assert_frame_equal(
                X1, X2, check_exact=True, obj=f"{fname} {label} X_full_v2"
            )
            assert int(X1.isna().sum().sum()) == 0
            per_store = X1.groupby("store_nbr")["ml_cluster_id"].nunique()
            assert len(per_store) == 54 and per_store.eq(1).all()

    # Check local_test cutoff (fit_end_date = 2017-07-30).
    lt = get_local_test_split(cfg)
    lt_train_end = pd.Timestamp(lt["train_end"])
    lt_mask = sub_dates.between(pd.Timestamp(lt["test_start"]), pd.Timestamp(lt["test_end"]))
    assert int(lt_mask.sum()) == horizon * 54 * len(sample_families)

    df_bad_lt = df_sub.copy()
    df_bad_lt.loc[sub_dates > lt_train_end, "sales"] = 999999.0
    orig_lt = build_full_features(
        df_sub,
        fit_end_date=lt_train_end,
        config=cfg,
        feature_version="v2",
        n_estimators_if=100,
        n_init_km=20,
    )
    bad_lt = build_full_features(
        df_bad_lt,
        fit_end_date=lt_train_end,
        config=cfg,
        feature_version="v2",
        n_estimators_if=100,
        n_init_km=20,
    )
    X1_lt = orig_lt.loc[lt_mask, FULL_FEATURE_COLUMNS_V2]
    X2_lt = bad_lt.loc[lt_mask, FULL_FEATURE_COLUMNS_V2]
    pd.testing.assert_frame_equal(X1_lt, X2_lt, check_exact=True, obj="local_test X_full_v2")
    assert int(X1_lt.isna().sum().sum()) == 0


def test_full_features_v2_score_end_date_does_not_leak_into_if_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M1/M2 path (fit_end_date=inner_train_end, score_end_date=inner_val_end) fits IF strictly <= inner_train_end."""
    from sklearn.ensemble import IsolationForest

    cfg = load_config(CONFIG_PATH)
    horizon = int(cfg["forecast"]["horizon"])
    fold = {f["fold_name"]: f for f in get_cv_folds_v41(cfg)}["cv_season"]
    ite = pd.Timestamp(fold["inner_train_end"])
    ivs = pd.Timestamp(fold["inner_val_start"])
    ive = pd.Timestamp(fold["inner_val_end"])
    ovs = pd.Timestamp(fold["outer_val_start"])
    ove = pd.Timestamp(fold["outer_val_end"])

    sample_families = ("GROCERY I", "PRODUCE", "BOOKS")
    keys = ["store_nbr", "family", "date"]
    df_sub = pd.read_parquet(
        PARQUET_PATH, filters=[("family", "in", sample_families)]
    ).sort_values(keys, ignore_index=True)
    sub_dates = pd.to_datetime(df_sub["date"]).dt.normalize()

    # Count genuinely observed store-days <= ite vs <= ive (excluding synthetic all-missing closure days).
    obs_daily = df_sub.groupby(["store_nbr", "date"], as_index=False)["is_missing_day"].all()
    obs_daily["date"] = pd.to_datetime(obs_daily["date"]).dt.normalize()
    obs_valid = obs_daily.loc[~obs_daily["is_missing_day"].astype(bool)]
    expected_fit_rows = int((obs_valid["date"] <= ite).sum())
    score_rows = int((obs_valid["date"] <= ive).sum())
    assert score_rows > expected_fit_rows

    fit_row_counts: list[int] = []
    orig_fit = IsolationForest.fit

    def _spy_fit(self, X, y=None, sample_weight=None):
        fit_row_counts.append(len(X))
        return orig_fit(self, X, y=y, sample_weight=sample_weight)

    monkeypatch.setattr(IsolationForest, "fit", _spy_fit)

    df_bad = df_sub.copy()
    df_bad.loc[sub_dates > ite, "sales"] = 999999.0

    orig_out = build_full_features(
        df_sub,
        fit_end_date=ite,
        config=cfg,
        feature_version="v2",
        score_end_date=ive,
        n_estimators_if=20,
        n_init_km=10,
    )
    bad_out = build_full_features(
        df_bad,
        fit_end_date=ite,
        config=cfg,
        feature_version="v2",
        score_end_date=ive,
        n_estimators_if=20,
        n_init_km=10,
    )

    assert fit_row_counts == [expected_fit_rows, expected_fit_rows], (
        f"IsolationForest.fit received unexpected row counts {fit_row_counts}; expected {expected_fit_rows}"
    )

    # First 16 days of inner_val must be bit-identical across all 42 columns.
    first16_mask = sub_dates.between(ivs, ivs + pd.Timedelta(days=horizon - 1))
    pd.testing.assert_frame_equal(
        orig_out.loc[first16_mask, FULL_FEATURE_COLUMNS_V2],
        bad_out.loc[first16_mask, FULL_FEATURE_COLUMNS_V2],
        check_exact=True,
        obj="cv_season score_end_date=ive inner_val[:16d] X_full_v2",
    )

    # ml_cluster_id must be bit-identical across all 32d inner_val and 16d outer_val.
    inner_outer_mask = sub_dates.between(ivs, ove)
    pd.testing.assert_series_equal(
        orig_out.loc[inner_outer_mask, "ml_cluster_id"],
        bad_out.loc[inner_outer_mask, "ml_cluster_id"],
        check_exact=True,
        obj="cv_season score_end_date=ive ml_cluster_id",
    )
    assert int(orig_out.loc[sub_dates.between(ovs, ove), FULL_FEATURE_COLUMNS_V2].isna().sum().sum()) == 0


def test_tuning_utils_refit_trees_uses_configured_2017_folds() -> None:
    """Verify local_test Refit tree count equals ceil(mean(cv_recent_2, fold_1, fold_2))."""
    pytest.importorskip("optuna")
    from src.models.tuning_utils import compute_local_test_refit_trees

    cfg = load_config(CONFIG_PATH)
    refit_folds = tuple(cfg["v41"]["cv"]["refit_local_test_folds"])
    assert refit_folds == ("cv_recent_2", "fold_1", "fold_2")

    best_iters = {
        "cv_season": 9999,
        "cv_recent_1": 1,
        "cv_recent_2": 400,
        "fold_1": 500,
        "fold_2": 502,
    }
    # mean(400, 500, 502) = 467.333... -> ceil = 468 (unaffected by cv_season / cv_recent_1)
    assert compute_local_test_refit_trees(best_iters, refit_folds=refit_folds) == 468


def test_model_lgbm_keeps_lazy_tuning_utils_import() -> None:
    """Verify importing src.models.model_lgbm never eagerly imports tuning_utils or optuna."""
    import subprocess

    cmd = [
        sys.executable,
        "-c",
        (
            "import sys, src.models.model_lgbm as m; "
            "assert 'optuna' not in sys.modules, 'optuna imported eagerly!'; "
            "assert 'src.models.tuning_utils' not in sys.modules, 'tuning_utils imported eagerly!'; "
            "assert hasattr(m, 'run_lgbm_m2_feature_v2')"
        ),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_m2_winner_selection_strictly_cv5_and_min_delta_gate() -> None:
    """Verify T024 Mốc 2 winner selection uses CV5 RMSLE only, ignores local_test, and enforces min_delta."""
    from src.models.model_lgbm import _select_m2_winner

    def _rec(name: str, cv5: float, lt: float, *, td: bool, w: float) -> dict[str, object]:
        return {
            "feature_set_name": name,
            "cv_mean_rmsle": cv5,
            "local_test_rmsle": lt,
            "use_time_decay": td,
            "early_weight": w,
        }

    # 1. Unweighted tie: X_base_v2 wins by Occam's Razor even if X_full_v2 has much lower local_test.
    unweighted_tie = {
        "X_base_v2": _rec("X_base_v2", 0.390000, 0.410000, td=False, w=1.0),
        "X_full_v2": _rec("X_full_v2", 0.390000, 0.350000, td=False, w=1.0),
    }
    w_none, s_none = _select_m2_winner(unweighted_tie, [], min_delta=0.0005)
    assert w_none["feature_set_name"] == "X_base_v2"
    assert s_none["decision"] == "not_tested"

    # 2. Improvement < 0.0005 (0.00049) -> rejected even when weighted candidate has vastly better local_test.
    unweighted = {
        "X_base_v2": _rec("X_base_v2", 0.391000, 0.405000, td=False, w=1.0),
        "X_full_v2": _rec("X_full_v2", 0.390500, 0.406000, td=False, w=1.0),
    }
    weighted_below = [
        _rec("X_base_v2", 0.390010, 0.340000, td=True, w=0.4),
        _rec("X_full_v2", 0.390100, 0.330000, td=True, w=0.3),
    ]
    winner_rej, sum_rej = _select_m2_winner(unweighted, weighted_below, min_delta=0.0005)
    assert sum_rej["decision"] == "rejected"
    assert winner_rej["feature_set_name"] == "X_full_v2"
    assert winner_rej["use_time_decay"] is False
    assert winner_rej["early_weight"] == 1.0
    assert sum_rej["delta_cv_mean_rmsle"] == pytest.approx(0.00049, abs=1e-9)

    # 3. Improvement == 0.00050 -> kept; on exact CV5 tie among weights, prefer X_base_v2 & larger early_weight.
    weighted_exact = [
        _rec("X_full_v2", 0.390000, 0.320000, td=True, w=0.5),
        _rec("X_base_v2", 0.390000, 0.399000, td=True, w=0.3),
        _rec("X_base_v2", 0.390000, 0.401000, td=True, w=0.5),
    ]
    winner_kept, sum_kept = _select_m2_winner(unweighted, weighted_exact, min_delta=0.0005)
    assert sum_kept["decision"] == "kept"
    assert winner_kept["feature_set_name"] == "X_base_v2"
    assert winner_kept["use_time_decay"] is True
    assert winner_kept["early_weight"] == 0.5
    assert sum_kept["delta_cv_mean_rmsle"] == pytest.approx(0.0005, abs=1e-9)


def test_m2_unsup_cache_matches_build_full_features_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Mốc 2 unsupervised array cache invokes build_full_features once and matches bit-for-bit."""
    import src.models.model_lgbm as model_lgbm

    cfg = load_config(CONFIG_PATH)
    fold = {f["fold_name"]: f for f in get_cv_folds_v41(cfg)}["cv_season"]
    ite = pd.Timestamp(fold["inner_train_end"])
    ivs = pd.Timestamp(fold["inner_val_start"])
    ive = pd.Timestamp(fold["inner_val_end"])
    ovs = pd.Timestamp(fold["outer_val_start"])
    ove = pd.Timestamp(fold["outer_val_end"])

    sample_families = ("GROCERY I", "PRODUCE", "BOOKS")
    df_sub = pd.read_parquet(
        PARQUET_PATH, filters=[("family", "in", sample_families)]
    ).sort_values(["store_nbr", "family", "date"], ignore_index=True)
    shared_base = build_base_features(df_sub, cfg, feature_version="v2")
    dates_arr = pd.to_datetime(shared_base["date"]).dt.normalize()

    direct_full = build_full_features(
        df=df_sub,
        fit_end_date=ite,
        config=cfg,
        feature_version="v2",
        base_df=shared_base,
        score_end_date=ive,
        n_estimators_if=20,
        n_init_km=10,
    )

    call_count = 0
    orig_build_full = model_lgbm.build_full_features

    def _spy_build_full(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_build_full(*args, **kwargs)

    monkeypatch.setattr(model_lgbm, "build_full_features", _spy_build_full)

    cache: dict[tuple[pd.Timestamp, pd.Timestamp | None], tuple[np.ndarray, np.ndarray]] = {}
    pair_1 = model_lgbm._get_unsupervised_arrays(
        df=df_sub,
        cfg=cfg,
        shared_base=shared_base,
        fit_end_date=ite,
        score_end_date=ive,
        feature_version="v2",
        n_estimators_if=20,
        n_init_km=10,
        unsup_cache=cache,
    )
    pair_2 = model_lgbm._get_unsupervised_arrays(
        df=df_sub,
        cfg=cfg,
        shared_base=shared_base,
        fit_end_date=ite,
        score_end_date=ive,
        feature_version="v2",
        n_estimators_if=20,
        n_init_km=10,
        unsup_cache=cache,
    )
    assert call_count == 1, f"Expected 1 build_full_features call with cache, got {call_count}"
    assert np.array_equal(pair_1[0], pair_2[0]) and np.array_equal(pair_1[1], pair_2[1])

    for label, mask in (
        ("inner_train", dates_arr <= ite),
        ("inner_val", dates_arr.between(ivs, ive)),
        ("outer_val", dates_arr.between(ovs, ove)),
    ):
        cached_slice = model_lgbm._slice_with_optional_unsupervised(shared_base, mask, pair_2)
        pd.testing.assert_frame_equal(
            cached_slice[FULL_FEATURE_COLUMNS_V2],
            direct_full.loc[mask, FULL_FEATURE_COLUMNS_V2],
            check_exact=True,
            obj=f"cached vs direct {label} X_full_v2",
        )


