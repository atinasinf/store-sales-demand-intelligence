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
