"""T006 (DS-07): Shared Optuna tuning, zero-truncation fitting & Asymmetric CQR utilities.

Owner: TV1 | Reviewer: TV2
Implements the ML v4.1 contracts defined in
`specs/001-ml-v41-tuning/contracts/ml-pipeline-contracts.md` and
`specs/001-ml-v41-tuning/data-model.md`.

Provides:
  - StopOnPlateau (counts TrialState.COMPLETE only)
  - fit_lgbm_no_truncation (LightGBM 4.7.0 eval_X/eval_y compatible, auto-doubling cap)
  - fit_catboost_no_truncation (CatBoost 0-indexed best_iteration -> 1-indexed, auto-doubling cap)
  - report_and_maybe_prune (cumulative running_mean across fixed fold order 0..k)
  - calibrate_asymmetric_cqr_log / apply_asymmetric_cqr_log (separate lower/upper OOF tails)
  - save_tuning_artifact (UTF-8 JSON writer rejecting NaN/Inf)
"""

from __future__ import annotations

import datetime as dt
import inspect
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor

_LGBM_RESERVED_KEYS: frozenset[str] = frozenset(
    {
        "n_estimators",
        "num_iterations",
        "num_boost_round",
        "random_state",
        "seed",
        "n_jobs",
        "verbosity",
        "early_stopping_rounds",
        "early_stopping_round",
    }
)

_CATBOOST_RESERVED_KEYS: frozenset[str] = frozenset(
    {
        "iterations",
        "n_estimators",
        "num_boost_round",
        "num_trees",
        "early_stopping_rounds",
        "random_seed",
        "random_state",
        "verbose",
        "logging_level",
        "silent",
        "allow_writing_files",
        "thread_count",
        "use_best_model",
    }
)


def _validate_tree_budget(init_trees: int, max_trees_cap: int, early_stop: int) -> None:
    """Validate tree-cap and early-stopping bounds to avoid infinite loops."""
    if early_stop <= 0:
        raise ValueError(f"early_stop must be > 0, got {early_stop}")
    if init_trees <= early_stop:
        raise ValueError(
            f"init_trees ({init_trees}) must be strictly greater than early_stop ({early_stop})"
        )
    if max_trees_cap < init_trees:
        raise ValueError(
            f"max_trees_cap ({max_trees_cap}) must be >= init_trees ({init_trees})"
        )


def _validate_alpha(alpha: Any, name: str) -> float:
    """Validate quantile miscoverage rate strictly inside (0, 1)."""
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not np.isfinite(alpha)
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(f"{name} must be strictly in (0, 1), got {alpha!r}")
    return float(alpha)


def _coerce_finite_1d(arr: Any, name: str) -> np.ndarray:
    """Convert array-like input to finite 1D float64 numpy array."""
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if out.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must not contain NaN or Inf")
    return out


class StopOnPlateau:
    """Stop an Optuna study when COMPLETE trials stop improving by `min_delta`.

    Ignores PRUNED, FAIL, RUNNING, and WAITING trials so pruning never triggers
    premature plateau stopping.
    """

    def __init__(self, patience: int = 15, min_delta: float = 0.0005) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_delta < 0.0 or not np.isfinite(min_delta):
            raise ValueError(f"min_delta must be finite and >= 0, got {min_delta}")
        self.best: float = float("inf")
        self.stale: int = 0
        self.patience: int = int(patience)
        self.min_delta: float = float(min_delta)

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if (
            trial.state != optuna.trial.TrialState.COMPLETE
            or trial.value is None
            or not np.isfinite(trial.value)
        ):
            return
        value = float(trial.value)
        if self.best - value >= self.min_delta:
            self.best = value
            self.stale = 0
        else:
            self.stale += 1
            if self.stale >= self.patience:
                study.stop()


def fit_lgbm_no_truncation(
    params: dict[str, Any],
    X_inner_tr: Any,
    y_inner_tr_log: Any,
    X_inner_va: Any,
    y_inner_va_log: Any,
    sample_weight_tr: Any = None,
    init_trees: int = 5000,
    max_trees_cap: int = 20000,
    early_stop: int = 100,
    random_state: int = 42,
) -> tuple[lgb.LGBMRegressor, int]:
    """Fit LightGBM on log1p(sales) with auto-doubling cap to prevent truncation.

    IMPORTANT: `(X_inner_va, y_inner_va_log)` must be the 28-32 day tail of Train,
    never a 16-day `outer_val` or `local_test` block.
    Preserves keys like `objective` and `alpha` so this works for both regression
    and quantile models while deduplicating conflicting tree/seed/ES aliases.
    """
    _validate_tree_budget(init_trees, max_trees_cap, early_stop)
    fit_params = {
        k: v for k, v in dict(params).items() if k not in _LGBM_RESERVED_KEYS
    }

    n_trees = int(init_trees)
    while True:
        model = lgb.LGBMRegressor(
            **fit_params,
            n_estimators=n_trees,
            random_state=int(random_state),
            n_jobs=-1,
            verbosity=-1,
        )
        sig_params = inspect.signature(model.fit).parameters
        fit_kwargs: dict[str, Any] = {
            "callbacks": [
                lgb.early_stopping(stopping_rounds=int(early_stop), verbose=False)
            ],
        }
        if sample_weight_tr is not None:
            fit_kwargs["sample_weight"] = sample_weight_tr
        if "eval_X" in sig_params and "eval_y" in sig_params:
            fit_kwargs["eval_X"] = X_inner_va
            fit_kwargs["eval_y"] = y_inner_va_log
        else:
            fit_kwargs["eval_set"] = [(X_inner_va, y_inner_va_log)]

        model.fit(X_inner_tr, y_inner_tr_log, **fit_kwargs)
        raw_best = getattr(model, "best_iteration_", None)
        best_iter = int(raw_best) if raw_best else n_trees
        if best_iter < n_trees - early_stop or n_trees >= max_trees_cap:
            return model, best_iter
        n_trees = min(n_trees * 2, int(max_trees_cap))


def fit_catboost_no_truncation(
    params: dict[str, Any],
    train_pool: Any,
    eval_pool: Any,
    init_trees: int = 5000,
    max_trees_cap: int = 20000,
    early_stop: int = 100,
    random_seed: int = 42,
) -> tuple[CatBoostRegressor, int]:
    """Fit CatBoostRegressor on Pools with auto-doubling cap and 1-indexed best_iter.

    CatBoost's `get_best_iteration()` is 0-indexed, so this returns `raw_best + 1`
    to match LightGBM's 1-indexed tree count convention.
    """
    _validate_tree_budget(init_trees, max_trees_cap, early_stop)
    fit_params = {
        k: v for k, v in dict(params).items() if k not in _CATBOOST_RESERVED_KEYS
    }

    n_trees = int(init_trees)
    while True:
        model = CatBoostRegressor(
            **fit_params,
            iterations=n_trees,
            random_seed=int(random_seed),
            early_stopping_rounds=int(early_stop),
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
        )
        model.fit(train_pool, eval_set=eval_pool, use_best_model=True)
        raw_best = model.get_best_iteration()
        best_iter = (
            int(raw_best) + 1 if raw_best is not None and raw_best >= 0 else n_trees
        )
        if best_iter < n_trees - early_stop or n_trees >= max_trees_cap:
            return model, best_iter
        n_trees = min(n_trees * 2, int(max_trees_cap))


def report_and_maybe_prune(
    trial: optuna.Trial, fold_scores: list[float], fold_idx: int
) -> float:
    """Report cumulative running_mean across fixed fold order 0..k for MedianPruner."""
    if fold_idx < 0:
        raise ValueError(f"fold_idx must be >= 0, got {fold_idx}")
    scores = np.asarray(fold_scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("fold_scores must not be empty")
    if not np.all(np.isfinite(scores)):
        raise ValueError("fold_scores must not contain NaN or Inf")

    running_mean = float(np.mean(scores))
    trial.report(running_mean, step=int(fold_idx))
    if trial.should_prune():
        raise optuna.TrialPruned()
    return running_mean


def calibrate_asymmetric_cqr_log(
    y_true_oof: Any,
    p10_oof: Any,
    p90_oof: Any,
    alpha_low: float = 0.10,
    alpha_high: float = 0.10,
) -> tuple[float, float]:
    """Compute separate lower/upper Asymmetric CQR offsets on OUT-OF-FOLD log1p predictions.

    Note: `q_lo` and `q_hi` may be positive (widening an under-covered tail) or
    negative (slightly tightening an over-covered tail) — both are mathematically valid.
    """
    a_lo = _validate_alpha(alpha_low, "alpha_low")
    a_hi = _validate_alpha(alpha_high, "alpha_high")

    y_arr = _coerce_finite_1d(y_true_oof, "y_true_oof")
    p10_arr = _coerce_finite_1d(p10_oof, "p10_oof")
    p90_arr = _coerce_finite_1d(p90_oof, "p90_oof")
    if not (y_arr.shape == p10_arr.shape == p90_arr.shape):
        raise ValueError(
            f"Shape mismatch: y_true={y_arr.shape}, p10={p10_arr.shape}, p90={p90_arr.shape}"
        )

    z_true = np.log1p(np.clip(y_arr, 0.0, None))
    z_lo = np.log1p(np.clip(p10_arr, 0.0, None))
    z_hi = np.log1p(np.clip(p90_arr, 0.0, None))

    s_lo = z_lo - z_true  # > 0 when y_true falls below P10
    s_hi = z_true - z_hi  # > 0 when y_true exceeds P90

    n = int(z_true.size)
    q_lvl_lo = min(float(np.ceil((n + 1) * (1.0 - a_lo)) / n), 1.0)
    q_lvl_hi = min(float(np.ceil((n + 1) * (1.0 - a_hi)) / n), 1.0)

    q_lo = float(np.quantile(s_lo, q_lvl_lo, method="higher"))
    q_hi = float(np.quantile(s_hi, q_lvl_hi, method="higher"))
    return q_lo, q_hi


def apply_asymmetric_cqr_log(
    p10_raw: Any,
    p50_raw: Any,
    p90_raw: Any,
    q_lo: float,
    q_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply (q_lo, q_hi) on log1p scale and sort row-wise to guarantee 0 <= P10 <= P50 <= P90."""
    if isinstance(q_lo, bool) or not np.isfinite(q_lo):
        raise ValueError(f"q_lo must be finite, got {q_lo!r}")
    if isinstance(q_hi, bool) or not np.isfinite(q_hi):
        raise ValueError(f"q_hi must be finite, got {q_hi!r}")

    p10_arr = _coerce_finite_1d(p10_raw, "p10_raw")
    p50_arr = _coerce_finite_1d(p50_raw, "p50_raw")
    p90_arr = _coerce_finite_1d(p90_raw, "p90_raw")
    if not (p10_arr.shape == p50_arr.shape == p90_arr.shape):
        raise ValueError(
            f"Shape mismatch: p10={p10_arr.shape}, p50={p50_arr.shape}, p90={p90_arr.shape}"
        )

    p10_adj = np.clip(
        np.expm1(np.log1p(np.clip(p10_arr, 0.0, None)) - float(q_lo)), 0.0, None
    )
    p50_adj = np.clip(p50_arr, 0.0, None)
    p90_adj = np.clip(
        np.expm1(np.log1p(np.clip(p90_arr, 0.0, None)) + float(q_hi)), 0.0, None
    )

    stacked = np.sort(np.vstack([p10_adj, p50_adj, p90_adj]), axis=0)
    return stacked[0].copy(), stacked[1].copy(), stacked[2].copy()


def _json_default(obj: Any) -> Any:
    """Serialize numpy, pathlib, and pandas/datetime types safely for tuning JSON logs."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (pd.Timestamp, dt.datetime, dt.date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_tuning_artifact(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a tuning/study JSON artifact with strict finite-number enforcement."""
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        default=_json_default,
    )
    out_path.write_text(serialized + "\n", encoding="utf-8")
