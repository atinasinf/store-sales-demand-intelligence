"""DS-01: Shared 16-day time-based validation splits and standard evaluation metrics.

Owner: TV1 | Reviewer: TV2 (QA-11)
Provides the single source of truth for fold_1, fold_2, and local_test splits
as well as RMSLE, MAE, and Pinball Loss across Stage 3 models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
EVAL_SPLITS: tuple[str, ...] = ("fold_1", "fold_2", "local_test")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the locked project YAML configuration using UTF-8 encoding."""
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_split_masks(
    dates: pd.Series, cfg: dict[str, Any], split_name: str
) -> tuple[pd.Series, pd.Series]:
    """Return boolean (train_mask, eval_mask) enforcing strict time order and 16-day horizon."""
    sp = cfg["splits"][split_name]
    horizon = int(cfg["forecast"]["horizon"])
    eval_start = sp.get("val_start", sp.get("test_start"))
    eval_end = sp.get("val_end", sp.get("test_end"))
    if eval_start is None or eval_end is None:
        raise KeyError(f"Missing eval date bounds for '{split_name}'")

    # Normalize dates so datetime.date (Parquet object dtype), datetime64, and ISO strings compare cleanly.
    dates_ts = pd.to_datetime(dates)
    train_mask = (dates_ts >= pd.Timestamp(sp["train_start"])) & (
        dates_ts <= pd.Timestamp(sp["train_end"])
    )
    eval_mask = (dates_ts >= pd.Timestamp(eval_start)) & (
        dates_ts <= pd.Timestamp(eval_end)
    )

    assert bool(train_mask.any()), f"Empty train split for '{split_name}'"
    assert bool(eval_mask.any()), f"Empty eval split for '{split_name}'"
    assert dates_ts[train_mask].max() < dates_ts[eval_mask].min(), (
        "TIME ORDER VIOLATION!"
    )

    n_eval_days = int(dates_ts[eval_mask].nunique())
    assert n_eval_days == horizon, (
        f"HORIZON != {horizon}! Got {n_eval_days} days for '{split_name}'"
    )
    span_days = int((dates_ts[eval_mask].max() - dates_ts[eval_mask].min()).days) + 1
    assert span_days == horizon, (
        f"HORIZON != {horizon}! Eval span is {span_days} calendar days for '{split_name}'"
    )

    return train_mask, eval_mask


def get_splits(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    split_names: tuple[str, ...] = EVAL_SPLITS,
    date_col: str = "date",
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Build and cross-check time-ordered (train_mask, eval_mask) pairs across splits."""
    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found in DataFrame")

    dates_ts = pd.to_datetime(df[date_col])
    splits: dict[str, tuple[pd.Series, pd.Series]] = {}
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for name in split_names:
        train_mask, eval_mask = get_split_masks(dates_ts, cfg, name)
        intervals.append((dates_ts[eval_mask].min(), dates_ts[eval_mask].max()))
        splits[name] = (train_mask, eval_mask)

    intervals.sort(key=lambda pair: pair[0])
    for (_, prev_max), (curr_min, _) in zip(intervals, intervals[1:]):
        assert prev_max < curr_min, "TIME ORDER VIOLATION!"

    return splits


def _validate_metric_inputs(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Coerce prediction/target arrays to float64 and reject empty, mismatched, or non-finite inputs."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} != y_pred {yp.shape}")
    if yt.size == 0:
        raise ValueError("Metric inputs must not be empty")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Metric inputs must not contain NaN or Inf")
    return yt, yp


def rmsle(y_true: Any, y_pred: Any) -> float:
    """Compute Root Mean Squared Logarithmic Error with non-negative clipping."""
    yt, yp = _validate_metric_inputs(y_true, y_pred)
    yt_clipped = np.clip(yt, 0.0, None)
    yp_clipped = np.clip(yp, 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(yp_clipped) - np.log1p(yt_clipped)) ** 2)))


def mae(y_true: Any, y_pred: Any) -> float:
    """Compute Mean Absolute Error after clipping negative predictions to 0."""
    yt, yp = _validate_metric_inputs(y_true, y_pred)
    yp_clipped = np.clip(yp, 0.0, None)
    return float(np.mean(np.abs(yt - yp_clipped)))


def pinball_loss(y_true: Any, y_pred: Any, alpha: float) -> float:
    """Compute Pinball (quantile) loss for alpha in (0, 1) with non-negative y_pred clipping."""
    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not np.isfinite(alpha)
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")

    yt, yp = _validate_metric_inputs(y_true, y_pred)
    yp_clipped = np.clip(yp, 0.0, None)
    diff = yt - yp_clipped
    q = float(alpha)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


# --- ML v4.1 (T005): 5-Fold Expanding Window CV with strict 3-role separation ---
CV_FOLD_ORDER_V41: tuple[str, ...] = (
    "cv_season",
    "cv_recent_1",
    "cv_recent_2",
    "fold_1",
    "fold_2",
)


def _require_v41_cv_section(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and return config['v41']['cv'] with explicit error messages."""
    v41 = config.get("v41") if isinstance(config, dict) else None
    if not isinstance(v41, dict) or not isinstance(v41.get("cv"), dict):
        raise KeyError("Missing 'v41.cv' configuration section for v4.1 splits")
    return v41["cv"]


def get_cv_folds_v41(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the 5 locked v4.1 expanding CV folds in fixed order 0..4.

    Role cutoffs per fold (do NOT add an ambiguous `train_end` key here):
      - `inner_train_end`: cutoff for early-stopping train split and fitting
        IsolationForest, KMeans, StandardScaler, OneHotEncoder, CategoricalDtype.
      - `inner_val_end`: cutoff for 100% Train Refit of that CV fold before
        scoring `outer_val` (`outer_val_start..outer_val_end`).
      - `local_test.train_end` (from `get_local_test_split`): cutoff for final
        100% Train Refit before scoring `local_test`.

    Enforces:
      - fixed order: cv_season, cv_recent_1, cv_recent_2, fold_1, fold_2
      - 1-day gaps: inner_train_end -> inner_val_start and inner_val_end -> outer_val_start
      - exact inner_val_days (32d) and horizon_days (16d)
      - cross-fold expanding window (`prev.train_start == curr.train_start`,
        `prev.inner_train_end < curr.inner_train_end`, `prev.outer_val_end < curr.outer_val_start`)
      - when `v41.cv.local_test` is present, `folds[-1].outer_val_end <= local_test.train_end`
      - returns fresh dict copies with ISO date strings so callers cannot mutate config
    """
    cv_cfg = _require_v41_cv_section(config)
    horizon_days = int(cv_cfg["horizon_days"])
    inner_val_days = int(cv_cfg["inner_val_days"])
    raw_folds = cv_cfg.get("folds")

    if horizon_days != 16:
        raise ValueError(f"v4.1 horizon_days must be 16, got {horizon_days}")
    if inner_val_days != 32:
        raise ValueError(f"v4.1 inner_val_days must be 32, got {inner_val_days}")
    if not isinstance(raw_folds, list) or len(raw_folds) != len(CV_FOLD_ORDER_V41):
        got = 0 if not isinstance(raw_folds, list) else len(raw_folds)
        raise ValueError(f"Expected {len(CV_FOLD_ORDER_V41)} v4.1 CV folds, got {got}")

    validated: list[dict[str, Any]] = []
    prev_t_start: pd.Timestamp | None = None
    prev_ite: pd.Timestamp | None = None
    prev_ove: pd.Timestamp | None = None

    for idx, (expected_name, fold) in enumerate(zip(CV_FOLD_ORDER_V41, raw_folds)):
        if not isinstance(fold, dict):
            raise ValueError(f"CV fold at index {idx} must be a dict")
        name = fold.get("fold_name")
        if name != expected_name:
            raise ValueError(
                f"CV fold order violation at index {idx}: expected '{expected_name}', got '{name}'"
            )

        t_start = pd.Timestamp(fold["train_start"])
        ite = pd.Timestamp(fold["inner_train_end"])
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        if not (t_start < ite):
            raise ValueError(
                f"{name}: train_start ({t_start.date()}) must precede inner_train_end ({ite.date()})"
            )
        if (ivs - ite).days != 1:
            raise ValueError(
                f"{name}: expected 1-day gap inner_train_end -> inner_val_start, got {(ivs - ite).days}"
            )
        if (ive - ivs).days + 1 != inner_val_days:
            raise ValueError(
                f"{name}: expected inner_val span {inner_val_days}d, got {(ive - ivs).days + 1}d"
            )
        if (ovs - ive).days != 1:
            raise ValueError(
                f"{name}: expected 1-day gap inner_val_end -> outer_val_start, got {(ovs - ive).days}"
            )
        if (ove - ovs).days + 1 != horizon_days:
            raise ValueError(
                f"{name}: expected outer_val span {horizon_days}d, got {(ove - ovs).days + 1}d"
            )

        if prev_t_start is not None and t_start != prev_t_start:
            raise ValueError(
                f"{name}: expanding CV requires constant train_start ({prev_t_start.date()}), got {t_start.date()}"
            )
        if prev_ite is not None and not (prev_ite < ite):
            raise ValueError(
                f"{name}: inner_train_end ({ite.date()}) must strictly expand past previous ({prev_ite.date()})"
            )
        if prev_ove is not None and not (prev_ove < ovs):
            raise ValueError(
                f"{name}: outer_val_start ({ovs.date()}) overlaps previous outer_val_end ({prev_ove.date()})"
            )

        prev_t_start, prev_ite, prev_ove = t_start, ite, ove

        validated.append(
            {
                "fold_name": str(name),
                "train_start": t_start.strftime("%Y-%m-%d"),
                "inner_train_end": ite.strftime("%Y-%m-%d"),
                "inner_val_start": ivs.strftime("%Y-%m-%d"),
                "inner_val_end": ive.strftime("%Y-%m-%d"),
                "outer_val_start": ovs.strftime("%Y-%m-%d"),
                "outer_val_end": ove.strftime("%Y-%m-%d"),
                "inner_val_days": inner_val_days,
                "horizon_days": horizon_days,
            }
        )

    lt = cv_cfg.get("local_test")
    if isinstance(lt, dict) and "train_end" in lt:
        lt_train_end = pd.Timestamp(lt["train_end"])
        last_ove = pd.Timestamp(validated[-1]["outer_val_end"])
        if last_ove > lt_train_end:
            raise ValueError(
                f"Last CV fold outer_val_end ({last_ove.date()}) exceeds local_test.train_end ({lt_train_end.date()})"
            )

    return validated


def get_local_test_split(config: dict[str, Any]) -> dict[str, Any]:
    """Return validated local_test split dict (train_end=2017-07-30, 16-day eval window)."""
    cv_cfg = _require_v41_cv_section(config)
    horizon_days = int(cv_cfg["horizon_days"])
    lt = cv_cfg.get("local_test")
    if not isinstance(lt, dict):
        raise KeyError("Missing 'v41.cv.local_test' configuration section")

    name = str(lt.get("fold_name", "local_test"))
    if name != "local_test":
        raise ValueError(f"Expected fold_name='local_test', got '{name}'")

    t_start = pd.Timestamp(lt["train_start"])
    t_end = pd.Timestamp(lt["train_end"])
    ev_start = pd.Timestamp(lt["test_start"])
    ev_end = pd.Timestamp(lt["test_end"])
    lt_horizon = int(lt.get("horizon_days", horizon_days))

    if lt_horizon != horizon_days or horizon_days != 16:
        raise ValueError(
            f"local_test horizon_days mismatch: {lt_horizon} vs {horizon_days}"
        )
    if not (t_start < t_end):
        raise ValueError(
            f"local_test: train_start ({t_start.date()}) must precede train_end ({t_end.date()})"
        )
    if (ev_start - t_end).days != 1:
        raise ValueError(
            f"local_test: expected 1-day gap train_end -> test_start, got {(ev_start - t_end).days}"
        )
    if (ev_end - ev_start).days + 1 != horizon_days:
        raise ValueError(
            f"local_test: expected test span {horizon_days}d, got {(ev_end - ev_start).days + 1}d"
        )

    # Cross-check against locked v4 splits.local_test when present to prevent silent drift.
    legacy_splits = config.get("splits") if isinstance(config, dict) else None
    legacy_lt = legacy_splits.get("local_test") if isinstance(legacy_splits, dict) else None
    if isinstance(legacy_lt, dict):
        for key, actual in (
            ("train_start", t_start),
            ("train_end", t_end),
            ("test_start", ev_start),
            ("test_end", ev_end),
        ):
            if key in legacy_lt and pd.Timestamp(legacy_lt[key]) != actual:
                raise ValueError(
                    f"local_test.{key} ({actual.date()}) mismatches locked splits.local_test.{key} "
                    f"({pd.Timestamp(legacy_lt[key]).date()})"
                )

    return {
        "fold_name": name,
        "train_start": t_start.strftime("%Y-%m-%d"),
        "train_end": t_end.strftime("%Y-%m-%d"),
        "test_start": ev_start.strftime("%Y-%m-%d"),
        "test_end": ev_end.strftime("%Y-%m-%d"),
        "horizon_days": horizon_days,
    }
