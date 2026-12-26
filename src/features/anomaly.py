"""DS-02, T017 & T026: Anomaly Detection using per-fold Isolation Forest & sensitivity check.

Owner: TV2 | Reviewer: TV3 (QA-12)
Rules:
  - Fit IsolationForest ONLY on each fold's Train split (`inner_train` during CV/selection;
    never on Val/Test).
  - Never pass contemporaneous `is_anomaly_day(d)` as an ML feature.
  - Merge Train flags onto `full_grid_df` (Train + Val/Test) BEFORE calling
    `.shift(horizon).rolling(window, min_periods=1).sum().fillna(0.0)` so
    Val/Test rows receive exact historical counts with 0 NaNs and 0 leakage.
  - T026 (`--mode sensitivity`) evaluates all 8 `(contamination, max_samples)` candidates
    (`n_estimators=500`, `seed=42`) across the 5 v4.1 expanding CV folds using fixed
    default LightGBM (`X_full_v2`, 42 cols, `fit_end_date=inner_train_end`,
    `score_end_date=inner_val_end`), applies the `>= 0.0005` improvement threshold over
    `contamination=0.01`, logs real-event alignment (`Event Lift`), and writes
    `data/artifacts/tuning/isolation_forest_best_params.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_HOLIDAYS_PATH = REPO_ROOT / "data" / "raw" / "holidays_events.csv"
DEFAULT_TUNING_PATH = (
    REPO_ROOT / "data" / "artifacts" / "tuning" / "isolation_forest_best_params.json"
)
DEFAULT_CHECKPOINT_PATH = (
    REPO_ROOT
    / "data"
    / "artifacts"
    / "tuning"
    / "checkpoints"
    / "isolation_forest_progress.json"
)

ANOMALY_FEATURES = ["daily_sales", "sales_deviation_28d", "promo_family_count"]
BASELINE_CONTAMINATION = 0.01
SELECTION_THRESHOLD = 0.0005
EXPECTED_N_STORES = 54
EXPECTED_N_FAMILIES = 33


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


def _fit_if_candidate_flags(
    observed_daily: pd.DataFrame,
    fit_end_date: str | pd.Timestamp,
    score_end_date: str | pd.Timestamp,
    contamination: float,
    max_samples: int | float | str,
    n_estimators: int,
    random_state: int,
) -> pd.DataFrame:
    """Fit IsolationForest strictly on `date <= fit_end_date` and score `date <= score_end_date`."""
    fit_end = pd.Timestamp(fit_end_date).normalize()
    score_end = pd.Timestamp(score_end_date).normalize()
    if score_end < fit_end:
        raise ValueError("score_end_date cannot precede fit_end_date")

    dates = pd.to_datetime(observed_daily["date"]).dt.normalize()
    obs_fit = observed_daily.loc[dates.le(fit_end)]
    if obs_fit.empty:
        raise ValueError("No observed store-days before fit_end_date")

    model = IsolationForest(
        n_estimators=int(n_estimators),
        max_samples=max_samples,
        contamination=float(contamination),
        random_state=int(random_state),
        n_jobs=-1,
    ).fit(obs_fit[ANOMALY_FEATURES])

    obs_score = (
        obs_fit.copy()
        if score_end == fit_end
        else observed_daily.loc[dates.le(score_end)].copy()
    )
    obs_score["date"] = pd.to_datetime(obs_score["date"]).dt.normalize()
    obs_score["is_anomaly_day"] = (
        model.predict(obs_score[ANOMALY_FEATURES]) == -1
    ).astype("int8")
    return obs_score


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

    obs_score = _observed_store_daily(x.loc[x["date"].le(score_end)])
    scored = _fit_if_candidate_flags(
        observed_daily=obs_score,
        fit_end_date=fit_end,
        score_end_date=score_end,
        contamination=contamination,
        max_samples=max_samples,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    return build_lagged_anomaly_feature(
        scored[[*keys, "is_anomaly_day"]], grid, horizon=horizon, window=window
    )


def _build_if_candidates(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Read v4.1 config and construct the exact 8 Isolation Forest sensitivity candidates."""
    if_cfg = cfg["v41"]["unsupervised_v41"]["isolation_forest"]
    n_estimators = int(if_cfg["n_estimators"])
    candidates = [
        {
            "contamination": float(contamination),
            "max_samples": int(max_samples),
            "n_estimators": n_estimators,
        }
        for contamination, max_samples in product(
            if_cfg["contamination_candidates"],
            if_cfg["max_samples_candidates"],
        )
    ]
    assert len(candidates) == 8, f"Expected 8 IF candidates, got {len(candidates)}"
    assert {c["contamination"] for c in candidates} == {0.005, 0.01, 0.02, 0.03}
    assert {c["max_samples"] for c in candidates} == {256, 512}
    assert all(c["n_estimators"] == 500 for c in candidates)
    return candidates


def _load_event_dates(holidays_path: str | Path = DEFAULT_HOLIDAYS_PATH) -> dict[str, set[pd.Timestamp]]:
    """Load active holiday and Mother's Day dates from `holidays_events.csv` (optional)."""
    path = Path(holidays_path)
    if not path.is_file():
        return {"active_holidays": set(), "mothers_day": set()}

    hol = pd.read_csv(path)
    hol["date"] = pd.to_datetime(hol["date"]).dt.normalize()
    active = hol.loc[~hol["transferred"].fillna(False).astype(bool)]
    holiday_dates = set(active.loc[active["type"] == "Holiday", "date"])
    mothers_day_dates = set(
        active.loc[
            active["description"].fillna("").str.contains("Dia de la Madre", case=False),
            "date",
        ]
    )
    return {"active_holidays": holiday_dates, "mothers_day": mothers_day_dates}


def _event_window_metrics(
    details: pd.DataFrame,
    mask: pd.Series,
    overall_rate: float,
) -> dict[str, Any]:
    """Compute anomaly counts, rate, flagged stores, and Event Lift for one date mask."""
    in_df = details.loc[mask]
    out_df = details.loc[~mask]
    if in_df.empty:
        return {
            "store_days": 0,
            "flagged_store_days": 0,
            "flagged_stores": 0,
            "anomaly_rate": None,
            "non_event_anomaly_rate": float(overall_rate),
            "event_lift": None,
        }

    in_flagged = in_df.loc[in_df["is_anomaly_day"] == 1]
    in_rate = float(len(in_flagged) / len(in_df))
    out_rate = (
        float(out_df["is_anomaly_day"].mean()) if not out_df.empty else None
    )
    lift = (
        float(in_rate / out_rate)
        if out_rate is not None and out_rate > 0.0
        else None
    )
    return {
        "store_days": int(len(in_df)),
        "flagged_store_days": int(len(in_flagged)),
        "flagged_stores": int(in_flagged["store_nbr"].nunique()),
        "anomaly_rate": in_rate,
        "non_event_anomaly_rate": out_rate,
        "event_lift": lift,
    }


def _summarize_anomaly_events(
    train_details: pd.DataFrame,
    event_dates: dict[str, set[pd.Timestamp]] | None = None,
) -> dict[str, Any]:
    """Summarize store-day anomaly flags directly (never summing rolling `anomaly_cnt_28d`)."""
    dates = pd.to_datetime(train_details["date"]).dt.normalize()
    flagged = train_details.loc[train_details["is_anomaly_day"] == 1]
    n_observed = int(len(train_details))
    n_anomalies = int(len(flagged))
    overall_rate = float(n_anomalies / n_observed) if n_observed > 0 else 0.0

    ev_map = event_dates or {"active_holidays": set(), "mothers_day": set()}
    events: dict[str, dict[str, Any]] = {
        "earthquake_2016_04_16": _event_window_metrics(
            train_details, dates.eq(pd.Timestamp("2016-04-16")), overall_rate
        ),
        "earthquake_window_2016_04_16_21": _event_window_metrics(
            train_details,
            dates.between("2016-04-16", "2016-04-21"),
            overall_rate,
        ),
        "terremoto_manabi_2016_04_16_05_16": _event_window_metrics(
            train_details,
            dates.between("2016-04-16", "2016-05-16"),
            overall_rate,
        ),
        "active_holidays": _event_window_metrics(
            train_details, dates.isin(ev_map["active_holidays"]), overall_rate
        ),
        "mothers_day": _event_window_metrics(
            train_details, dates.isin(ev_map["mothers_day"]), overall_rate
        ),
    }
    return {
        "n_observed_store_days": n_observed,
        "n_anomalies": n_anomalies,
        "anomaly_rate": overall_rate,
        "n_flagged_stores": int(flagged["store_nbr"].nunique()),
        "n_flagged_dates": int(pd.to_datetime(flagged["date"]).dt.normalize().nunique()),
        "events": events,
    }


def _candidate_key(fold_name: str, contamination: float, max_samples: int) -> tuple[str, float, int]:
    """Canonical unique key for `(fold, contamination, max_samples)` checkpoints."""
    return (str(fold_name), round(float(contamination), 6), int(max_samples))


def _build_config_signature(
    cfg: dict[str, Any],
    fit_params: dict[str, Any],
    folds: list[dict[str, Any]],
    seed: int,
    feature_version: str = "v2",
) -> str:
    """Compute SHA-256 signature of experiment configuration to guard `--resume`."""
    payload = {
        "task": "T026_if_sensitivity",
        "evaluation_model": "lightgbm",
        "feature_version": feature_version,
        "score_end_date_policy": "inner_val_end",
        "filter_pre_opening": True,
        "use_time_decay": False,
        "seed": int(seed),
        "fit_params": fit_params,
        "cv_cfg": {
            "init_trees": int(cfg["v41"]["cv"]["init_trees"]),
            "max_trees_cap": int(cfg["v41"]["cv"]["max_trees_cap"]),
            "early_stopping_rounds": int(cfg["v41"]["cv"]["early_stopping_rounds"]),
        },
        "kmeans_cfg": dict(cfg["v41"]["unsupervised_v41"]["kmeans"]),
        "if_cfg": dict(cfg["v41"]["unsupervised_v41"]["isolation_forest"]),
        "folds": folds,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _save_if_checkpoint(
    checkpoint_path: str | Path,
    signature: str,
    results: list[dict[str, Any]],
    status: str = "running",
    total_evaluations: int = 40,
) -> None:
    """Atomically save T026 sensitivity progress JSON under checkpoints subdirectory."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    payload = {
        "status": status,
        "config_signature": signature,
        "completed_evaluations": len(results),
        "total_evaluations": int(total_evaluations),
        "results": results,
    }
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(out_path)


def _load_if_checkpoint(
    checkpoint_path: str | Path,
    signature: str,
) -> list[dict[str, Any]]:
    """Load and validate an existing T026 checkpoint matching `signature`."""
    path = Path(checkpoint_path)
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("config_signature") != signature:
        raise ValueError(
            "Existing T026 checkpoint config_signature does not match current run; "
            "remove the stale checkpoint or run without --resume."
        )
    loaded = list(data.get("results", []))
    return [r for r in loaded if bool(r.get("zero_truncation_verified", False))]


def _aggregate_if_results(
    results: list[dict[str, Any]],
    expected_candidates: list[dict[str, Any]],
    expected_fold_names: list[str],
) -> pd.DataFrame:
    """Validate all 40 `(fold, contamination, max_samples)` rows and aggregate CV metrics."""
    expected_n = len(expected_candidates) * len(expected_fold_names)
    if len(results) != expected_n:
        raise ValueError(f"Expected {expected_n} IF evaluation rows, got {len(results)}")

    results_df = pd.DataFrame(results)
    if results_df.duplicated(subset=["fold_name", "contamination", "max_samples"]).any():
        raise ValueError("Duplicate (fold_name, contamination, max_samples) rows found!")

    expected_keys = {
        _candidate_key(fold_name, c["contamination"], c["max_samples"])
        for fold_name in expected_fold_names
        for c in expected_candidates
    }
    actual_keys = {
        _candidate_key(row["fold_name"], row["contamination"], row["max_samples"])
        for _, row in results_df.iterrows()
    }
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"IF result grid mismatch: missing={missing[:5]}, extra={extra[:5]}")

    summary = (
        results_df.groupby(["contamination", "max_samples"], as_index=False)
        .agg(
            cv_mean_rmsle=("rmsle", "mean"),
            cv_std_rmsle=("rmsle", lambda s: float(np.std(s, ddof=0))),
            cv_mean_mae=("mae", "mean"),
            anomaly_rate=("anomaly_rate", "mean"),
            mean_earthquake_flagged_stores=("earthquake_window_flagged_stores", "mean"),
            mean_earthquake_event_lift=("earthquake_window_event_lift", "mean"),
            mean_terremoto_event_lift=("terremoto_event_lift", "mean"),
            n_folds=("fold_name", "nunique"),
            zero_truncation_verified=("zero_truncation_verified", "all"),
        )
        .sort_values(["contamination", "max_samples"])
        .reset_index(drop=True)
    )
    assert len(summary) == len(expected_candidates)
    assert summary["n_folds"].eq(len(expected_fold_names)).all()
    assert bool(np.isfinite(summary["cv_mean_rmsle"]).all())
    if not bool(summary["zero_truncation_verified"].all()):
        raise RuntimeError(
            "One or more LightGBM IF sensitivity evaluations failed zero_truncation_verified!"
        )
    return summary


def _select_if_best_params(
    summary: pd.DataFrame,
    baseline_contamination: float = BASELINE_CONTAMINATION,
    threshold: float = SELECTION_THRESHOLD,
) -> tuple[pd.Series, pd.Series, pd.Series, float, str]:
    """Select IF params using unrounded `>= threshold` improvement rule over baseline 0.01."""
    ordered = summary.sort_values(
        ["cv_mean_rmsle", "cv_std_rmsle", "max_samples"],
        ascending=[True, True, True],
    )
    base_rows = ordered.loc[np.isclose(ordered["contamination"], baseline_contamination)]
    alt_rows = ordered.loc[~np.isclose(ordered["contamination"], baseline_contamination)]
    if base_rows.empty or alt_rows.empty:
        raise ValueError("Summary must contain both baseline and alternative contamination rows")

    baseline = base_rows.iloc[0]
    alternative = alt_rows.iloc[0]
    delta = float(baseline["cv_mean_rmsle"] - alternative["cv_mean_rmsle"])

    if delta >= float(threshold):
        selected = alternative
        reason = (
            f"Selected contamination={float(selected['contamination'])} "
            f"(max_samples={int(selected['max_samples'])}) because CV Mean RMSLE improved by "
            f"{delta:.6f} >= {threshold:.4f} vs best baseline contamination={baseline_contamination} "
            f"({float(baseline['cv_mean_rmsle']):.6f} -> {float(selected['cv_mean_rmsle']):.6f})."
        )
    else:
        selected = baseline
        reason = (
            f"Kept baseline contamination={baseline_contamination} "
            f"(max_samples={int(selected['max_samples'])}) because best alternative "
            f"(contamination={float(alternative['contamination'])}, max_samples={int(alternative['max_samples'])}) "
            f"improved CV Mean RMSLE by {delta:.6f} < {threshold:.4f} "
            f"({float(baseline['cv_mean_rmsle']):.6f} vs {float(alternative['cv_mean_rmsle']):.6f})."
        )
    return selected, baseline, alternative, delta, reason


def _prepare_if_fold_data(
    raw_df: pd.DataFrame,
    base_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    fold: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Build per-fold cached frame (`X_base_v2` + `KMeans`), masks, and pre-opening filter."""
    from src.features.clustering import fit_store_clusters_for_cutoff
    from src.features.features_base import build_train_filter_and_weights

    ite = pd.Timestamp(fold["inner_train_end"]).normalize()
    ivs = pd.Timestamp(fold["inner_val_start"]).normalize()
    ive = pd.Timestamp(fold["inner_val_end"]).normalize()
    ovs = pd.Timestamp(fold["outer_val_start"]).normalize()
    ove = pd.Timestamp(fold["outer_val_end"]).normalize()
    t_start = pd.Timestamp(fold["train_start"]).normalize()
    assert t_start < ite < ivs <= ive < ovs <= ove

    km_cfg = cfg["v41"]["unsupervised_v41"]["kmeans"]
    t_km = time.perf_counter()
    cluster_map, cluster_meta = fit_store_clusters_for_cutoff(
        df=raw_df,
        fit_end_date=ite,
        k_candidates=[int(k) for k in km_cfg["k_candidates"]],
        n_init=int(km_cfg["n_init"]),
        min_cluster_size=int(km_cfg["min_cluster_size"]),
        random_state=seed,
    )
    km_seconds = float(time.perf_counter() - t_km)

    dates_all = pd.to_datetime(base_df["date"]).dt.normalize()
    upto_ove_mask = dates_all.le(ove).to_numpy(dtype=bool)
    fold_base = base_df.loc[upto_ove_mask].reset_index(drop=True)
    fold_missing = is_missing_arr[upto_ove_mask]

    base_with_cluster = fold_base.merge(
        cluster_map,
        on="store_nbr",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    assert len(base_with_cluster) == len(fold_base)
    assert bool(base_with_cluster["ml_cluster_id"].notna().all())
    base_with_cluster["ml_cluster_id"] = base_with_cluster["ml_cluster_id"].astype(np.int64)
    base_with_cluster["_merge_date"] = pd.to_datetime(base_with_cluster["date"]).dt.normalize()

    fold_dates = base_with_cluster["_merge_date"]
    inner_train_raw_mask = (fold_dates >= t_start) & (fold_dates <= ite) & (~fold_missing)
    inner_val_mask = (fold_dates >= ivs) & (fold_dates <= ive)
    outer_val_mask = (fold_dates >= ovs) & (fold_dates <= ove)

    expected_inner_val = int(cfg["v41"]["cv"]["inner_val_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    expected_outer_val = int(cfg["v41"]["cv"]["horizon_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    assert int(inner_val_mask.sum()) == expected_inner_val, (
        f"{fold['fold_name']}: expected {expected_inner_val} inner_val rows, got {int(inner_val_mask.sum())}"
    )
    assert int(outer_val_mask.sum()) == expected_outer_val, (
        f"{fold['fold_name']}: expected {expected_outer_val} outer_val rows, got {int(outer_val_mask.sum())}"
    )

    keep_sub, _ = build_train_filter_and_weights(
        train_df=base_with_cluster.loc[inner_train_raw_mask],
        filter_pre_opening=True,
        use_time_decay=False,
    )
    inner_train_keep_idx = base_with_cluster.loc[inner_train_raw_mask].loc[keep_sub].index
    inner_train_kept_mask = pd.Series(False, index=base_with_cluster.index)
    inner_train_kept_mask.loc[inner_train_keep_idx] = True
    store52_train_rows = int(
        (base_with_cluster.loc[inner_train_kept_mask, "store_nbr"] == 52).sum()
    )

    fold_grid = (
        base_with_cluster[["store_nbr", "_merge_date"]]
        .rename(columns={"_merge_date": "date"})
        .drop_duplicates()
        .sort_values(["store_nbr", "date"])
        .reset_index(drop=True)
    )
    return {
        "fold": fold,
        "ite": ite,
        "ive": ive,
        "ovs": ovs,
        "ove": ove,
        "base_with_cluster": base_with_cluster,
        "fold_grid": fold_grid,
        "inner_train_raw_rows": int(inner_train_raw_mask.sum()),
        "inner_train_mask": inner_train_kept_mask.to_numpy(dtype=bool),
        "inner_val_mask": inner_val_mask.to_numpy(dtype=bool),
        "outer_val_mask": outer_val_mask.to_numpy(dtype=bool),
        "store52_train_rows": store52_train_rows,
        "kmeans_best_k": int(cluster_meta["best_k"]),
        "kmeans_seconds": km_seconds,
    }


def _evaluate_if_candidate_lgbm(
    fold_cache: dict[str, Any],
    observed_daily: pd.DataFrame,
    event_dates: dict[str, set[pd.Timestamp]],
    candidate: dict[str, Any],
    feature_cols: list[str],
    fit_params: dict[str, Any],
    cv_cfg: dict[str, Any],
    seed: int,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fit one IF candidate (`<= ite`), score `<= ive`, evaluate fixed LightGBM on `outer_val`."""
    from src.models.model_lgbm import FULL_CATEGORICAL_FEATURES, _encode_categoricals
    from src.models.tuning_utils import fit_lgbm_no_truncation, is_zero_truncation_verified
    from src.models.validation import mae, rmsle

    fold_name = str(fold_cache["fold"]["fold_name"])
    ite = fold_cache["ite"]
    ive = fold_cache["ive"]

    t_if = time.perf_counter()
    details = _fit_if_candidate_flags(
        observed_daily=observed_daily,
        fit_end_date=ite,
        score_end_date=ive,
        contamination=candidate["contamination"],
        max_samples=candidate["max_samples"],
        n_estimators=candidate["n_estimators"],
        random_state=seed,
    )
    anomaly_df = build_lagged_anomaly_feature(
        train_flags_df=details[["store_nbr", "date", "is_anomaly_day"]],
        full_grid_df=fold_cache["fold_grid"],
        horizon=int(cv_cfg["horizon_days"]),
        window=28,
    ).rename(columns={"date": "_merge_date"})
    if_seconds = float(time.perf_counter() - t_if)

    assert not anomaly_df.duplicated(subset=["store_nbr", "_merge_date"]).any()
    assert bool(anomaly_df["anomaly_cnt_28d"].notna().all())
    assert bool(anomaly_df["anomaly_cnt_28d"].between(0, 28).all())

    train_details = details.loc[pd.to_datetime(details["date"]).dt.normalize().le(ite)]
    event_stats = _summarize_anomaly_events(train_details, event_dates=event_dates)

    full_df = fold_cache["base_with_cluster"].merge(
        anomaly_df[["store_nbr", "_merge_date", "anomaly_cnt_28d"]],
        on=["store_nbr", "_merge_date"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    assert len(full_df) == len(fold_cache["base_with_cluster"])
    assert bool(full_df["anomaly_cnt_28d"].notna().all())
    assert len(feature_cols) == 42
    assert "promo_lead_1" not in feature_cols
    assert "is_anomaly_day" not in feature_cols

    train_df = full_df.loc[fold_cache["inner_train_mask"]]
    val_df = full_df.loc[fold_cache["inner_val_mask"]]
    outer_df = full_df.loc[fold_cache["outer_val_mask"]]

    x_train, (x_val, x_outer), _ = _encode_categoricals(
        train_df[feature_cols],
        (val_df[feature_cols], outer_df[feature_cols]),
        cat_cols=FULL_CATEGORICAL_FEATURES,
    )
    assert x_train.shape[1] == 42
    assert x_val.shape == (57024, 42)
    assert x_outer.shape == (28512, 42)

    y_train_log = np.log1p(np.clip(train_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
    y_val_log = np.log1p(np.clip(val_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
    y_true = outer_df["sales"].to_numpy(dtype=np.float64)

    mean_anom_cnt = float(outer_df["anomaly_cnt_28d"].mean())
    max_anom_cnt = float(outer_df["anomaly_cnt_28d"].max())
    n_train_rows = int(len(train_df))
    n_val_rows = int(len(val_df))
    n_eval_rows = int(len(outer_df))
    del full_df, train_df, val_df, outer_df

    eq_win = event_stats["events"]["earthquake_window_2016_04_16_21"]
    eq_manabi = event_stats["events"]["terremoto_manabi_2016_04_16_05_16"]

    if dry_run:
        del x_train, x_val, x_outer
        gc.collect()
        return {
            "fold_name": fold_name,
            "contamination": float(candidate["contamination"]),
            "max_samples": int(candidate["max_samples"]),
            "n_estimators": int(candidate["n_estimators"]),
            "n_train_rows": n_train_rows,
            "n_val_rows": n_val_rows,
            "n_eval_rows": n_eval_rows,
            "store52_train_rows": fold_cache["store52_train_rows"],
            "n_observed_store_days": event_stats["n_observed_store_days"],
            "n_anomalies": event_stats["n_anomalies"],
            "anomaly_rate": event_stats["anomaly_rate"],
            "outer_mean_anomaly_cnt_28d": mean_anom_cnt,
            "outer_max_anomaly_cnt_28d": max_anom_cnt,
            "earthquake_window_flagged_stores": eq_win["flagged_stores"],
            "earthquake_window_event_lift": eq_win["event_lift"],
            "terremoto_event_lift": eq_manabi["event_lift"],
            "event_stats": event_stats,
            "if_seconds": if_seconds,
            "fit_seconds": 0.0,
            "dry_run": True,
        }

    t_lgb = time.perf_counter()
    model, best_iter = fit_lgbm_no_truncation(
        params=fit_params,
        X_inner_tr=x_train,
        y_inner_tr_log=y_train_log,
        X_inner_va=x_val,
        y_inner_va_log=y_val_log,
        sample_weight_tr=None,
        init_trees=int(cv_cfg["init_trees"]),
        max_trees_cap=int(cv_cfg["max_trees_cap"]),
        early_stop=int(cv_cfg["early_stopping_rounds"]),
        random_state=seed,
    )
    fit_seconds = float(time.perf_counter() - t_lgb)
    verified = is_zero_truncation_verified(
        model, best_iter, early_stop=int(cv_cfg["early_stopping_rounds"])
    )

    y_pred_log = model.predict(x_outer, num_iteration=best_iter)
    y_pred = np.clip(np.expm1(y_pred_log), 0.0, None)
    assert len(y_pred) == 28512
    assert bool(np.isfinite(y_pred).all())
    assert bool((y_pred >= 0.0).all())

    fold_rmsle = rmsle(y_true, y_pred)
    fold_mae = mae(y_true, y_pred)
    tree_budget = int(model.n_estimators)

    del model, x_train, x_val, x_outer
    gc.collect()

    return {
        "fold_name": fold_name,
        "contamination": float(candidate["contamination"]),
        "max_samples": int(candidate["max_samples"]),
        "n_estimators": int(candidate["n_estimators"]),
        "rmsle": float(fold_rmsle),
        "mae": float(fold_mae),
        "best_iteration": int(best_iter),
        "tree_budget": tree_budget,
        "zero_truncation_verified": bool(verified),
        "n_train_rows": n_train_rows,
        "n_val_rows": n_val_rows,
        "n_eval_rows": n_eval_rows,
        "store52_train_rows": fold_cache["store52_train_rows"],
        "n_observed_store_days": event_stats["n_observed_store_days"],
        "n_anomalies": event_stats["n_anomalies"],
        "anomaly_rate": event_stats["anomaly_rate"],
        "n_flagged_stores": event_stats["n_flagged_stores"],
        "n_flagged_dates": event_stats["n_flagged_dates"],
        "outer_mean_anomaly_cnt_28d": mean_anom_cnt,
        "outer_max_anomaly_cnt_28d": max_anom_cnt,
        "earthquake_window_flagged_stores": eq_win["flagged_stores"],
        "earthquake_window_event_lift": eq_win["event_lift"],
        "terremoto_event_lift": eq_manabi["event_lift"],
        "event_stats": event_stats,
        "if_seconds": if_seconds,
        "fit_seconds": fit_seconds,
    }


def run_if_sensitivity_v41(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    tuning_path: str | Path = DEFAULT_TUNING_PATH,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    holidays_path: str | Path = DEFAULT_HOLIDAYS_PATH,
    dry_run: bool = False,
    pilot: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run T026 Isolation Forest sensitivity across 8 candidates × 5 CV folds with LightGBM."""
    from src.features.features_base import build_base_features
    from src.features.features_full import get_full_columns
    from src.models.model_lgbm import _default_lgbm_fit_params
    from src.models.tuning_utils import save_tuning_artifact
    from src.models.validation import get_cv_folds_v41, load_config

    if dry_run and pilot:
        raise ValueError("Choose either --dry-run or --pilot, not both")

    t_total = time.perf_counter()
    cfg = load_config(config_path)
    cv_cfg = cfg["v41"]["cv"]
    folds = get_cv_folds_v41(cfg)
    seed = int(cfg["v41"]["tuning"]["seed"])
    fit_params = _default_lgbm_fit_params()
    all_candidates = _build_if_candidates(cfg)
    feature_cols = get_full_columns("v2")
    assert len(feature_cols) == 42
    assert "promo_lead_1" not in feature_cols
    assert "is_event" not in feature_cols
    assert "is_anomaly_day" not in feature_cols

    if pilot:
        candidates = [
            c
            for c in all_candidates
            if np.isclose(c["contamination"], BASELINE_CONTAMINATION) and c["max_samples"] == 256
        ]
        assert len(candidates) == 1
    elif dry_run:
        candidates = [
            c
            for c in all_candidates
            if (np.isclose(c["contamination"], 0.005) and c["max_samples"] == 256)
            or (np.isclose(c["contamination"], 0.03) and c["max_samples"] == 512)
        ]
        assert len(candidates) == 2
    else:
        candidates = all_candidates

    signature = _build_config_signature(cfg, fit_params, folds, seed=seed, feature_version="v2")
    results: list[dict[str, Any]] = []
    if resume and not dry_run:
        results = _load_if_checkpoint(checkpoint_path, signature)
        print(f"[T026 Resume] Loaded {len(results)} completed evaluation(s) from checkpoint.")
    completed_keys = {
        _candidate_key(r["fold_name"], r["contamination"], r["max_samples"]) for r in results
    }

    t_base = time.perf_counter()
    raw_df = pd.read_parquet(dataset_path)
    raw_df["date"] = pd.to_datetime(raw_df["date"]).astype("datetime64[ns]")
    raw_df = raw_df.sort_values(
        ["store_nbr", "family", "date"], kind="mergesort"
    ).reset_index(drop=True)
    base_df = build_base_features(raw_df, cfg, feature_version="v2")
    assert (raw_df["store_nbr"].to_numpy() == base_df["store_nbr"].to_numpy()).all()
    assert (raw_df["family"].to_numpy() == base_df["family"].to_numpy()).all()
    assert (
        pd.to_datetime(raw_df["date"]).to_numpy()
        == pd.to_datetime(base_df["date"]).to_numpy()
    ).all()
    is_missing_arr = raw_df["is_missing_day"].fillna(False).to_numpy(dtype=bool)
    observed_daily = _observed_store_daily(raw_df)
    event_dates = _load_event_dates(holidays_path)
    base_seconds = float(time.perf_counter() - t_base)

    print(
        f"[T026 IF Sensitivity] candidates={len(candidates)} | folds={len(folds)} | "
        f"model=lightgbm | feature_set=X_full_v2 (42) | score_end_date=inner_val_end | "
        f"dry_run={dry_run} | pilot={pilot} | resume={resume} | base_time={base_seconds:.2f}s"
    )

    fold_list_to_run = (
        [f for f in folds if f["fold_name"] in ("cv_season", "fold_1")] if dry_run else folds
    )
    total_kmeans_sec = 0.0
    total_if_sec = 0.0
    total_lgbm_sec = 0.0

    for fold_idx, fold in enumerate(fold_list_to_run, start=1):
        fold_name = str(fold["fold_name"])
        pending_cands = [
            c
            for c in candidates
            if _candidate_key(fold_name, c["contamination"], c["max_samples"]) not in completed_keys
        ]
        if not pending_cands:
            print(f"\n=== [T026 | {fold_idx}/{len(fold_list_to_run)}] '{fold_name}' already complete (skipped) ===")
            continue

        fold_cache = _prepare_if_fold_data(
            raw_df=raw_df,
            base_df=base_df,
            is_missing_arr=is_missing_arr,
            fold=fold,
            cfg=cfg,
            seed=seed,
        )
        total_kmeans_sec += fold_cache["kmeans_seconds"]
        print(
            f"\n=== [T026 | {fold_idx}/{len(fold_list_to_run)}] '{fold_name}' "
            f"(fit<={fold['inner_train_end']}, score<={fold['inner_val_end']}, "
            f"train={fold_cache['inner_train_raw_rows']:,}->{int(fold_cache['inner_train_mask'].sum()):,}, "
            f"Store52={fold_cache['store52_train_rows']:,}, K*={fold_cache['kmeans_best_k']}, "
            f"km={fold_cache['kmeans_seconds']:.1f}s) ==="
        )

        for cand in pending_cands:
            res = _evaluate_if_candidate_lgbm(
                fold_cache=fold_cache,
                observed_daily=observed_daily,
                event_dates=event_dates,
                candidate=cand,
                feature_cols=feature_cols,
                fit_params=fit_params,
                cv_cfg=cv_cfg,
                seed=seed,
                dry_run=dry_run,
            )
            total_if_sec += res["if_seconds"]
            total_lgbm_sec += res["fit_seconds"]
            results.append(res)
            completed_keys.add(_candidate_key(fold_name, cand["contamination"], cand["max_samples"]))

            if dry_run:
                print(
                    f"  [DRY-RUN c={cand['contamination']:.3f}, ms={cand['max_samples']}] "
                    f"anom={res['n_anomalies']:,} ({100*res['anomaly_rate']:.2f}%) | "
                    f"eq_stores={res['earthquake_window_flagged_stores']} | "
                    f"outer_cnt_max={res['outer_max_anomaly_cnt_28d']:.0f} | if={res['if_seconds']:.1f}s"
                )
            else:
                _save_if_checkpoint(
                    checkpoint_path,
                    signature=signature,
                    results=results,
                    status="running",
                    total_evaluations=len(all_candidates) * len(folds),
                )
                print(
                    f"  [{len(results)}/{len(all_candidates) * len(folds)}] "
                    f"c={cand['contamination']:.3f}, ms={cand['max_samples']} | "
                    f"RMSLE={res['rmsle']:.6f} | MAE={res['mae']:.4f} | "
                    f"best_iter={res['best_iteration']}/{res['tree_budget']} "
                    f"(ok={res['zero_truncation_verified']}) | "
                    f"anom={100*res['anomaly_rate']:.2f}% | if={res['if_seconds']:.1f}s | lgb={res['fit_seconds']:.1f}s"
                )
                if not bool(res["zero_truncation_verified"]):
                    raise RuntimeError(
                        f"T026 aborted: zero_truncation_verified=False on "
                        f"({fold_name}, c={cand['contamination']}, ms={cand['max_samples']}). "
                        f"Progress saved to {checkpoint_path}."
                    )

        del fold_cache
        gc.collect()

    total_wall_seconds = float(time.perf_counter() - t_total)
    if dry_run:
        print(
            f"\n[T026 DRY-RUN PASSED] checked {len(results)} boundary (fold, candidate) pairs | "
            f"wall={total_wall_seconds:.2f}s (no files written)"
        )
        return {"dry_run": True, "checked_evaluations": len(results), "results": results}

    if pilot:
        print(
            f"\n[T026 PILOT DONE] completed {len(results)} evaluations | "
            f"wall={total_wall_seconds:.2f}s | est_full_8_candidates≈{base_seconds + 8 * (total_wall_seconds - base_seconds):.0f}s"
        )
        return {"pilot": True, "completed_evaluations": len(results), "results": results}

    expected_fold_names = [str(f["fold_name"]) for f in folds]
    summary = _aggregate_if_results(results, all_candidates, expected_fold_names)
    selected, baseline, alternative, delta, reason = _select_if_best_params(
        summary,
        baseline_contamination=BASELINE_CONTAMINATION,
        threshold=SELECTION_THRESHOLD,
    )

    payload: dict[str, Any] = {
        "model_name": "isolation_forest",
        "milestone": "m3_tuned",
        "seed": seed,
        "best_params": {
            "n_estimators": 500,
            "contamination": float(selected["contamination"]),
            "max_samples": int(selected["max_samples"]),
        },
        "evaluation_model": "lightgbm",
        "evaluation_params": fit_params,
        "feature_version": "v2",
        "feature_set": "X_full_v2",
        "score_end_date_policy": "inner_val_end",
        "selection_metric": "indirect_cv_mean_rmsle",
        "selection_threshold": SELECTION_THRESHOLD,
        "selection_reason": reason,
        "baseline_contamination": BASELINE_CONTAMINATION,
        "baseline_cv_mean_rmsle": float(baseline["cv_mean_rmsle"]),
        "best_alternative_contamination": float(alternative["contamination"]),
        "best_alternative_max_samples": int(alternative["max_samples"]),
        "best_alternative_cv_mean_rmsle": float(alternative["cv_mean_rmsle"]),
        "improvement_vs_baseline": float(
            baseline["cv_mean_rmsle"] - selected["cv_mean_rmsle"]
        ),
        "raw_best_alternative_improvement": float(delta),
        "cv_mean_rmsle": float(selected["cv_mean_rmsle"]),
        "cv_std_rmsle": float(selected["cv_std_rmsle"]),
        "cv_mean_mae": float(selected["cv_mean_mae"]),
        "best_iterations_per_fold": {},
        "refit_n_estimators": 500,
        "param_importances": {},
        "early_stopping_applicable_to_if": False,
        "zero_truncation_verified": bool(summary["zero_truncation_verified"].all()),
        "n_candidates": len(all_candidates),
        "n_folds": len(folds),
        "n_evaluations": len(results),
        "timing_seconds": {
            "base_seconds": round(base_seconds, 2),
            "kmeans_seconds": round(total_kmeans_sec, 2),
            "if_seconds": round(total_if_sec, 2),
            "lgbm_seconds": round(total_lgbm_sec, 2),
            "total_wall_seconds": round(total_wall_seconds, 2),
        },
        "total_wall_seconds": round(total_wall_seconds, 4),
        "sensitivity_summary": summary.to_dict(orient="records"),
        "fold_results": results,
    }
    _save_if_checkpoint(
        checkpoint_path,
        signature=signature,
        results=results,
        status="completed",
        total_evaluations=len(all_candidates) * len(folds),
    )
    save_tuning_artifact(tuning_path, payload)

    print(f"\n[T026 DONE] {reason}")
    print(f"Saved tuning artifact: {tuning_path}")
    return payload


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


def _run_legacy_ds02() -> None:
    """Run legacy DS-02 verification across fold_1, fold_2, and local_test + EDA audit."""
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    df = pd.read_parquet(
        DEFAULT_DATASET_PATH,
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


def main() -> None:
    """CLI entrypoint supporting legacy DS-02 verification and T026 sensitivity check."""
    parser = argparse.ArgumentParser(description="DS-02 / T017 / T026 Isolation Forest Anomaly Detection")
    parser.add_argument(
        "--mode",
        choices=("legacy", "sensitivity"),
        default="legacy",
        help="Run legacy DS-02 audit ('legacy') or T026 8-candidate sensitivity ('sensitivity').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="In sensitivity mode, verify IF prep/merge/encoding on boundary candidates without fitting LightGBM.",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="In sensitivity mode, run only default IF (0.01, 256) across 5 folds to measure runtime.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="In sensitivity mode, resume from data/artifacts/tuning/checkpoints/isolation_forest_progress.json.",
    )
    args = parser.parse_args()
    if args.mode == "legacy":
        _run_legacy_ds02()
    else:
        run_if_sensitivity_v41(
            dry_run=args.dry_run,
            pilot=args.pilot,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
