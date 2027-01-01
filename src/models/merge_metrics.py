"""DS-12 (T015 / T034): Aggregate per-model JSON metrics into `data/artifacts/metrics.json`.

Owner: TV3 | Reviewer: TV2
Aligned with:
  - `specs/001-ml-v41-tuning/data-model.md` (`MetricsSummary`)
  - `specs/001-ml-v41-tuning/contracts/ml-pipeline-contracts.md`
  - `dashboard/common/forecast.py` (`validate_metrics_schema`, `load_ml_artifacts`)
  - Precedence Rule v4.1: select `champion_model` and `selected_feature_set` objectively
    from 5-fold CV metrics (never hardcode `X_full`), surface Asymmetric CQR tail metrics
    for Dashboard Trang 3 (T035), and compile `milestone_comparison`
    (`Mốc 0 -> Mốc 1 -> Mốc 2 -> Mốc 3`) with transparent audit metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_METRICS_DIR = REPO_ROOT / "data" / "artifacts" / "metrics"
DEFAULT_TUNING_DIR = REPO_ROOT / "data" / "artifacts" / "tuning"
DEFAULT_M0_BACKUP_DIR = REPO_ROOT / "data" / "artifacts_m0_v4" / "metrics"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "artifacts" / "metrics.json"

MODEL_KEYS: tuple[str, ...] = ("seasonal_naive", "ridge", "lightgbm", "catboost")
REQUIRED_FILES: dict[str, str] = {
    "seasonal_naive": "seasonal_naive.json",
    "ridge": "ridge.json",
    "lightgbm": "lightgbm.json",
    "catboost": "catboost.json",
    "quantile": "quantile.json",
}
REQUIRED_MODEL_FIELDS: tuple[str, ...] = (
    "val_f1_rmsle",
    "val_f2_rmsle",
    "val_mean_rmsle",
    "test_rmsle",
    "test_mae",
    "fit_seconds",
)
OPTIONAL_MODEL_EXT_FIELDS: tuple[str, ...] = (
    "cv_5fold_mean_rmsle",
    "cv_5fold_std_rmsle",
    "cv_5fold_mean_mae",
    "cv_5fold_seed42_rmsle",
    "cv_5fold_fold_std_rmsle",
    "val_f1_mae",
    "val_f2_mae",
    "val_mean_mae",
    "milestone",
    "best_alpha",
    "selected_feature_version",
    "selected_feature_set",
    "zero_truncation_verified",
)
OPTIONAL_QUANTILE_EXT_FIELDS: tuple[str, ...] = (
    "q_lo",
    "q_hi",
    "q_lo_hi_scope",
    "below_p10_pct",
    "above_p90_pct",
    "coverage_pct",
    "cqr_mode",
    "cqr_selection_reason",
    "milestone",
    "feature_set_name",
    "zero_truncation_verified",
)
TIE_BREAK_DELTA: float = 0.0005

_MILESTONE_ORDER: dict[str, int] = {
    "m0_v4": 0,
    "m1_protocol": 1,
    "m2_feature_v2": 2,
    "m3_tuned": 3,
}
_MODEL_ORDER: dict[str, int] = {
    "seasonal_naive": 0,
    "ridge": 1,
    "lightgbm": 2,
    "catboost": 3,
    "quantile": 4,
    "quantile_p10": 5,
    "quantile_p50": 6,
    "quantile_p90": 7,
}
_EXPECTED_OPTIONAL_MILESTONE_FILES: tuple[tuple[str, str], ...] = (
    ("m0_backup", "lightgbm.json"),
    ("m0_backup", "catboost.json"),
    ("tuning", "lightgbm_m1_protocol.json"),
    ("tuning", "lightgbm_m2_feature_v2.json"),
    ("tuning", "catboost_m1_protocol.json"),
    ("tuning", "catboost_m2_feature_v2.json"),
)
_ACADEMIC_HONESTY_NOTE: str = (
    "Academic honesty note (SS-TSF-2026-V4.1): Feature v2 and v4.1 tuning upgrades were "
    "designed after analyzing Milestone 0 (v4) errors (including v4 local_test findings). "
    "Accordingly, local_test metrics validate post-error-analysis improvement rather than "
    "a first-open blind test."
)


def _load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file and ensure the top-level value is a dictionary."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_nonneg_finite_num(value: Any) -> bool:
    return type(value) in (int, float) and bool(np.isfinite(value)) and float(value) >= 0.0


def _is_finite_num(value: Any) -> bool:
    return type(value) in (int, float) and bool(np.isfinite(value))


def validate_metrics_summary(metrics: dict[str, Any]) -> None:
    """Validate `metrics.json` against Section 2.4 Dashboard contract & `MetricsSummary`."""
    if not isinstance(metrics, dict) or metrics.get("champion_model") not in MODEL_KEYS:
        raise ValueError(f"Invalid or missing champion_model: {metrics.get('champion_model')!r}")
    for key in ("champion_model", "models", "ablation_multiseed", "quantile"):
        if key not in metrics:
            raise ValueError(f"metrics.json missing required key: '{key}'")

    models = metrics["models"]
    if not isinstance(models, dict):
        raise TypeError("metrics.json['models'] must be a dict")
    for name in MODEL_KEYS:
        if name not in models or not isinstance(models[name], dict):
            raise ValueError(f"metrics.json['models'] missing model '{name}'")
        for field in REQUIRED_MODEL_FIELDS:
            val = models[name].get(field)
            if not _is_nonneg_finite_num(val):
                raise ValueError(f"Invalid or missing {name}.{field}: {val!r}")

    ablation = metrics["ablation_multiseed"]
    if not isinstance(ablation, dict):
        raise TypeError("metrics.json['ablation_multiseed'] must be a dict")
    for field in ("base_mean", "base_std", "full_mean", "full_std"):
        if not _is_nonneg_finite_num(ablation.get(field)):
            raise ValueError(f"Invalid or missing ablation_multiseed.{field}")
    seeds = ablation.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError(f"Invalid ablation_multiseed.seeds: {seeds!r}")

    quantile = metrics["quantile"]
    if not isinstance(quantile, dict):
        raise TypeError("metrics.json['quantile'] must be a dict")
    for field in ("pinball_p10", "pinball_p50", "pinball_p90", "empirical_coverage_pct"):
        if not _is_nonneg_finite_num(quantile.get(field)):
            raise ValueError(f"Invalid or missing quantile.{field}")
    if float(quantile["empirical_coverage_pct"]) > 100.0:
        raise ValueError(
            f"empirical_coverage_pct out of range [0, 100]: {quantile['empirical_coverage_pct']}"
        )
    for pct_field in ("coverage_pct", "below_p10_pct", "above_p90_pct"):
        if pct_field in quantile:
            val = quantile[pct_field]
            if not _is_nonneg_finite_num(val) or float(val) > 100.0:
                raise ValueError(f"Invalid quantile.{pct_field}: {val!r}")
    for q_field in ("q_lo", "q_hi"):
        if q_field in quantile and not _is_finite_num(quantile[q_field]):
            raise ValueError(f"Invalid quantile.{q_field}: {quantile[q_field]!r}")


def _normalize_model_entry(raw: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Extract required Dashboard fields plus optional v4.1 metadata for one model."""
    entry: dict[str, Any] = {}
    for field in REQUIRED_MODEL_FIELDS:
        if field == "val_mean_rmsle" and field not in raw and "mean_val_rmsle" in raw:
            val = raw["mean_val_rmsle"]
        else:
            val = raw.get(field)
        if not _is_nonneg_finite_num(val):
            raise ValueError(f"{model_name}.json missing or invalid field '{field}': {val!r}")
        entry[field] = float(val)

    for field in OPTIONAL_MODEL_EXT_FIELDS:
        if field in raw and raw[field] is not None:
            entry[field] = raw[field]
    return entry


def _resolve_tiebreak_mae(raw: dict[str, Any], use_5fold: bool) -> float | None:
    """Resolve MAE on the same CV scope used for Champion selection."""
    keys = (
        ("cv_5fold_mean_mae", "cv_mean_mae", "val_mean_mae", "test_mae")
        if use_5fold
        else ("val_mean_mae", "cv_5fold_mean_mae", "cv_mean_mae", "test_mae")
    )
    for key in keys:
        val = raw.get(key)
        if _is_nonneg_finite_num(val):
            return float(val)
    return None


def _select_champion(
    lgbm_raw: dict[str, Any],
    cb_raw: dict[str, Any],
) -> tuple[str, str]:
    """Select champion objectively between LightGBM and CatBoost on CV metrics."""
    use_5fold = _is_nonneg_finite_num(lgbm_raw.get("cv_5fold_mean_rmsle")) and _is_nonneg_finite_num(
        cb_raw.get("cv_5fold_mean_rmsle")
    )
    metric_key = "cv_5fold_mean_rmsle" if use_5fold else "val_mean_rmsle"
    lgbm_score = float(lgbm_raw[metric_key])
    cb_score = float(cb_raw[metric_key])
    diff = lgbm_score - cb_score

    if abs(diff) >= TIE_BREAK_DELTA:
        winner = "catboost" if diff > 0 else "lightgbm"
        return (
            winner,
            f"lower {metric_key} ({lgbm_score:.6f} vs {cb_score:.6f}; "
            f"|delta|={abs(diff):.6f} >= {TIE_BREAK_DELTA})",
        )

    # Tie-break within 0.0005 using same-scope CV MAE, then 3-seed std.
    lgbm_mae = _resolve_tiebreak_mae(lgbm_raw, use_5fold=use_5fold)
    cb_mae = _resolve_tiebreak_mae(cb_raw, use_5fold=use_5fold)
    if lgbm_mae is not None and cb_mae is not None and lgbm_mae != cb_mae:
        winner = "catboost" if cb_mae < lgbm_mae else "lightgbm"
        return (
            winner,
            f"tie-break MAE ({lgbm_mae:.4f} vs {cb_mae:.4f}; "
            f"{metric_key} |delta|={abs(diff):.6f} < {TIE_BREAK_DELTA})",
        )

    lgbm_std = lgbm_raw.get(
        "cv_5fold_std_rmsle",
        (lgbm_raw.get("ablation_multiseed") or {}).get("full_std"),
    )
    cb_std = cb_raw.get(
        "cv_5fold_std_rmsle",
        (cb_raw.get("ablation_multiseed") or {}).get("full_std"),
    )
    if _is_nonneg_finite_num(lgbm_std) and _is_nonneg_finite_num(cb_std):
        if float(lgbm_std) != float(cb_std):
            winner = "catboost" if float(cb_std) < float(lgbm_std) else "lightgbm"
            return winner, f"tie-break std ({float(lgbm_std):.6f} vs {float(cb_std):.6f})"

    winner = "catboost" if cb_score < lgbm_score else "lightgbm"
    return winner, f"lower {metric_key} ({lgbm_score:.6f} vs {cb_score:.6f})"


def _resolve_selected_feature_set(
    champion_raw: dict[str, Any],
    lgbm_raw: dict[str, Any],
    ablation: dict[str, Any],
) -> str:
    """Resolve `selected_feature_set` objectively without hardcoding `X_full`."""
    for src in (champion_raw, lgbm_raw):
        explicit = src.get("selected_feature_set")
        if explicit in ("X_base", "X_full", "X_base_v2", "X_full_v2"):
            return str(explicit)

    is_v2 = champion_raw.get("feature_version") == "v2" or champion_raw.get("milestone") in (
        "m2_feature_v2",
        "m3_tuned",
    )
    base_label = "X_base_v2" if is_v2 else "X_base"
    full_label = "X_full_v2" if is_v2 else "X_full"
    # Only prefer X_full if it beats X_base by Dual Occam's Razor threshold.
    delta = float(ablation["base_mean"]) - float(ablation["full_mean"])
    threshold = max(TIE_BREAK_DELTA, float(ablation["base_std"]), float(ablation["full_std"]))
    if delta >= threshold:
        return full_label
    return base_label


def _extract_quantile_block(raw_q: dict[str, Any]) -> dict[str, Any]:
    """Build Dashboard-compatible & v4.1 Asymmetric CQR quantile summary."""
    quantile: dict[str, Any] = {
        "pinball_p10": float(raw_q["pinball_p10"]),
        "pinball_p50": float(raw_q["pinball_p50"]),
        "pinball_p90": float(raw_q["pinball_p90"]),
        "empirical_coverage_pct": float(raw_q["empirical_coverage_pct"]),
    }
    for field in OPTIONAL_QUANTILE_EXT_FIELDS:
        if field in raw_q and raw_q[field] is not None:
            quantile[field] = raw_q[field]

    # Surface local_test raw_before_cqr summary so Dashboard Trang 3 (T035) can show
    # before/after Asymmetric CQR comparison directly from metrics.json.
    local_split = (raw_q.get("splits") or {}).get("local_test")
    if isinstance(local_split, dict) and isinstance(local_split.get("raw_before_cqr"), dict):
        raw_lt = local_split["raw_before_cqr"]
        before_block = {
            k: raw_lt[k]
            for k in (
                "pinball_p10",
                "pinball_p50",
                "pinball_p90",
                "below_p10_pct",
                "above_p90_pct",
                "coverage_pct",
            )
            if k in raw_lt and raw_lt[k] is not None
        }
        if before_block:
            quantile["raw_before_cqr"] = before_block
    return quantile


def _collect_milestone_comparison(
    tuning_dir: Path | None,
    m0_backup_dir: Path | None,
    models: dict[str, dict[str, Any]],
    raw_q: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build quantitative `Mốc 0 -> 1 -> 2 -> 3` comparison records and list missing optional files."""
    records: list[dict[str, Any]] = []
    missing_optional: list[str] = []

    if m0_backup_dir is not None and m0_backup_dir.is_dir():
        for model_name in ("seasonal_naive", "ridge", "lightgbm", "catboost"):
            p = m0_backup_dir / f"{model_name}.json"
            if p.is_file():
                d = _load_json(p)
                records.append(
                    {
                        "milestone": "m0_v4",
                        "model_name": model_name,
                        "cv_mean_rmsle": d.get("val_mean_rmsle", d.get("mean_val_rmsle")),
                        "test_rmsle": d.get("test_rmsle"),
                        "test_mae": d.get("test_mae"),
                        "source": f"artifacts_m0_v4/metrics/{p.name}",
                    }
                )
        q_m0 = m0_backup_dir / "quantile.json"
        if q_m0.is_file():
            d = _load_json(q_m0)
            records.append(
                {
                    "milestone": "m0_v4",
                    "model_name": "quantile",
                    "pinball_p10": d.get("pinball_p10"),
                    "pinball_p50": d.get("pinball_p50"),
                    "pinball_p90": d.get("pinball_p90"),
                    "empirical_coverage_pct": d.get("empirical_coverage_pct"),
                    "source": f"artifacts_m0_v4/metrics/{q_m0.name}",
                }
            )

    if tuning_dir is not None and tuning_dir.is_dir():
        for path in sorted(tuning_dir.glob("*.json")):
            if path.name in ("kmeans_best_params.json", "isolation_forest_best_params.json"):
                continue
            d = _load_json(path)
            if "milestone" in d and "model_name" in d:
                rec: dict[str, Any] = {
                    "milestone": d["milestone"],
                    "model_name": d["model_name"],
                    "cv_mean_rmsle": d.get("cv_mean_rmsle"),
                    "cv_std_rmsle": d.get("cv_std_rmsle"),
                    "zero_truncation_verified": d.get("zero_truncation_verified"),
                    "source": f"tuning/{path.name}",
                }
                if "metric_name" in d:
                    rec["metric_name"] = d["metric_name"]
                if "cv_mean_pinball" in d:
                    rec["cv_mean_pinball"] = d["cv_mean_pinball"]
                    rec["cv_std_pinball"] = d.get("cv_std_pinball")
                if "selected_feature_set" in d:
                    rec["selected_feature_set"] = d["selected_feature_set"]
                if "local_test_rmsle" in d:
                    rec["test_rmsle"] = d["local_test_rmsle"]
                if "local_test_mae" in d:
                    rec["test_mae"] = d["local_test_mae"]
                records.append(rec)

    # Include aggregate Quantile record for current milestone (e.g., m3_tuned) so M0 -> M3
    # comparison is directly apples-to-apples alongside the M0 quantile record.
    q_milestone = raw_q.get("milestone")
    if q_milestone and q_milestone != "m0_v4":
        q_rec: dict[str, Any] = {
            "milestone": q_milestone,
            "model_name": "quantile",
            "pinball_p10": float(raw_q["pinball_p10"]),
            "pinball_p50": float(raw_q["pinball_p50"]),
            "pinball_p90": float(raw_q["pinball_p90"]),
            "empirical_coverage_pct": float(raw_q["empirical_coverage_pct"]),
            "source": "metrics/quantile.json",
        }
        for key in ("below_p10_pct", "above_p90_pct", "cqr_mode", "q_lo", "q_hi", "zero_truncation_verified"):
            if key in raw_q and raw_q[key] is not None:
                q_rec[key] = raw_q[key]
        records.append(q_rec)

    for scope, fname in _EXPECTED_OPTIONAL_MILESTONE_FILES:
        if scope == "m0_backup":
            exists = m0_backup_dir is not None and (m0_backup_dir / fname).is_file()
            rel_label = f"data/artifacts_m0_v4/metrics/{fname}"
        else:
            exists = tuning_dir is not None and (tuning_dir / fname).is_file()
            rel_label = f"data/artifacts/tuning/{fname}"
        if not exists:
            missing_optional.append(rel_label)

    if not records:
        for model_name, entry in models.items():
            records.append(
                {
                    "milestone": entry.get("milestone", "m0_v4"),
                    "model_name": model_name,
                    "cv_mean_rmsle": entry.get("cv_5fold_mean_rmsle", entry["val_mean_rmsle"]),
                    "test_rmsle": entry["test_rmsle"],
                    "test_mae": entry["test_mae"],
                    "source": f"metrics/{model_name}.json",
                }
            )

    records.sort(
        key=lambda r: (
            _MILESTONE_ORDER.get(str(r.get("milestone")), 99),
            _MODEL_ORDER.get(str(r.get("model_name")), 99),
            str(r.get("source", "")),
        )
    )
    return records, missing_optional


def _rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        np.sqrt(np.mean((np.log1p(np.clip(y_pred, 0.0, None)) - np.log1p(np.clip(y_true, 0.0, None))) ** 2))
    )


def _pinball(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def verify_artifact_bundle(
    artifacts_root: str | Path,
    summary: dict[str, Any],
    *,
    rmsle_tol: float = 1e-3,
    mae_tol: float = 1e-2,
    pinball_tol: float = 1e-2,
    pct_tol: float = 0.05,
) -> dict[str, Any]:
    """Cross-verify `metrics.json` against all 5 Parquet prediction files & Dashboard contract."""
    from dashboard.common.forecast import load_ml_artifacts, validate_metrics_schema

    root = Path(artifacts_root)
    validate_metrics_schema(summary)

    loaded_metrics, q_df, is_mock = load_ml_artifacts(root)
    if is_mock:
        raise ValueError(f"load_ml_artifacts({root}) unexpectedly fell back to mock data")
    validate_metrics_schema(loaded_metrics)

    checks: dict[str, Any] = {"dashboard_contract_pass": True, "models": {}, "quantile": {}}
    for model_name in MODEL_KEYS:
        pred_df = pd.read_parquet(root / "predictions" / f"{model_name}.parquet")
        m_entry = summary["models"][model_name]
        model_check: dict[str, float] = {}
        for split_name, rmsle_key in (
            ("fold_1", "val_f1_rmsle"),
            ("fold_2", "val_f2_rmsle"),
            ("local_test", "test_rmsle"),
        ):
            sub = pred_df[pred_df["split_name"] == split_name]
            calc_rmsle = _rmsle(sub["y_true"].to_numpy(dtype=float), sub["y_pred"].to_numpy(dtype=float))
            diff = abs(calc_rmsle - float(m_entry[rmsle_key]))
            if diff > rmsle_tol:
                raise ValueError(
                    f"Parquet/JSON mismatch for {model_name}.{rmsle_key}: "
                    f"parquet={calc_rmsle:.6f} vs json={m_entry[rmsle_key]:.6f}"
                )
            model_check[f"{rmsle_key}_abs_diff"] = round(diff, 7)
            if split_name == "local_test":
                calc_mae = float(
                    np.mean(np.abs(sub["y_true"].to_numpy(dtype=float) - sub["y_pred"].to_numpy(dtype=float)))
                )
                mae_diff = abs(calc_mae - float(m_entry["test_mae"]))
                if mae_diff > mae_tol:
                    raise ValueError(
                        f"Parquet/JSON mismatch for {model_name}.test_mae: "
                        f"parquet={calc_mae:.4f} vs json={m_entry['test_mae']:.4f}"
                    )
                model_check["test_mae_abs_diff"] = round(mae_diff, 6)
        checks["models"][model_name] = model_check

    lt_q = q_df[q_df["split_name"] == "local_test"]
    y_q = lt_q["y_true"].to_numpy(dtype=float)
    p10 = lt_q["p10"].to_numpy(dtype=float)
    p50 = lt_q["p50"].to_numpy(dtype=float)
    p90 = lt_q["p90"].to_numpy(dtype=float)
    q_meta = summary["quantile"]
    for label, arr, alpha, key in (
        ("p10", p10, 0.1, "pinball_p10"),
        ("p50", p50, 0.5, "pinball_p50"),
        ("p90", p90, 0.9, "pinball_p90"),
    ):
        calc_pb = _pinball(y_q, arr, alpha)
        diff = abs(calc_pb - float(q_meta[key]))
        if diff > pinball_tol:
            raise ValueError(
                f"Parquet/JSON mismatch for quantile.{key}: parquet={calc_pb:.4f} vs json={q_meta[key]:.4f}"
            )
        checks["quantile"][f"{key}_abs_diff"] = round(diff, 6)

    calc_cov = float(np.mean((y_q >= p10) & (y_q <= p90)) * 100.0)
    calc_below = float(np.mean(y_q < p10) * 100.0)
    calc_above = float(np.mean(y_q > p90) * 100.0)
    if abs(calc_cov - float(q_meta["empirical_coverage_pct"])) > pct_tol:
        raise ValueError(
            f"Parquet/JSON mismatch for quantile.empirical_coverage_pct: "
            f"parquet={calc_cov:.2f}% vs json={q_meta['empirical_coverage_pct']:.2f}%"
        )
    if "below_p10_pct" in q_meta and abs(calc_below - float(q_meta["below_p10_pct"])) > pct_tol:
        raise ValueError(
            f"Parquet/JSON mismatch for quantile.below_p10_pct: "
            f"parquet={calc_below:.2f}% vs json={q_meta['below_p10_pct']:.2f}%"
        )
    if "above_p90_pct" in q_meta and abs(calc_above - float(q_meta["above_p90_pct"])) > pct_tol:
        raise ValueError(
            f"Parquet/JSON mismatch for quantile.above_p90_pct: "
            f"parquet={calc_above:.2f}% vs json={q_meta['above_p90_pct']:.2f}%"
        )
    checks["quantile"]["crossing_rows"] = int(np.sum((p10 > p50) | (p50 > p90)))
    checks["quantile"]["coverage_abs_diff"] = round(abs(calc_cov - float(q_meta["empirical_coverage_pct"])), 4)
    return checks


def merge_metrics(
    metrics_dir: str | Path = DEFAULT_METRICS_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    tuning_dir: str | Path | None = DEFAULT_TUNING_DIR,
    m0_backup_dir: str | Path | None = DEFAULT_M0_BACKUP_DIR,
    *,
    verify_predictions: bool = False,
) -> dict[str, Any]:
    """Merge the 5 per-model JSON files into a validated `metrics.json`."""
    m_dir = Path(metrics_dir)
    missing = [fname for fname in REQUIRED_FILES.values() if not (m_dir / fname).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required metric JSON file(s) in {m_dir}: {', '.join(missing)}"
        )

    raw_by_key = {key: _load_json(m_dir / fname) for key, fname in REQUIRED_FILES.items()}
    models = {key: _normalize_model_entry(raw_by_key[key], key) for key in MODEL_KEYS}

    champion_model, champion_reason = _select_champion(
        raw_by_key["lightgbm"], raw_by_key["catboost"]
    )

    raw_ablation = raw_by_key["lightgbm"].get("ablation_multiseed")
    if not isinstance(raw_ablation, dict):
        raise ValueError("lightgbm.json is missing required 'ablation_multiseed' object")
    ablation: dict[str, Any] = {
        "base_mean": float(raw_ablation["base_mean"]),
        "base_std": float(raw_ablation["base_std"]),
        "full_mean": float(raw_ablation["full_mean"]),
        "full_std": float(raw_ablation["full_std"]),
        "seeds": [int(s) for s in raw_ablation["seeds"]],
    }
    for opt_ab_key in ("delta_cv5_mean_rmsle", "delta_val_mean_rmsle"):
        if opt_ab_key in raw_ablation and _is_finite_num(raw_ablation[opt_ab_key]):
            ablation[opt_ab_key] = float(raw_ablation[opt_ab_key])
    if "metric_scope" in raw_ablation and raw_ablation["metric_scope"]:
        ablation["metric_scope"] = str(raw_ablation["metric_scope"])

    raw_q = raw_by_key["quantile"]
    quantile = _extract_quantile_block(raw_q)

    selected_feature_set = _resolve_selected_feature_set(
        raw_by_key[champion_model], raw_by_key["lightgbm"], ablation
    )
    ablation["selected_feature_set"] = selected_feature_set
    fs_meta = raw_by_key[champion_model].get("feature_set_selection") or raw_by_key["lightgbm"].get(
        "feature_set_selection"
    )
    if isinstance(fs_meta, dict) and fs_meta.get("decision_reason"):
        ablation["decision_reason"] = str(fs_meta["decision_reason"])

    t_dir = Path(tuning_dir) if tuning_dir is not None else None
    b_dir = Path(m0_backup_dir) if m0_backup_dir is not None else None
    milestone_comparison, missing_optional = _collect_milestone_comparison(t_dir, b_dir, models, raw_q)

    zero_trunc_flags = [
        bool(src["zero_truncation_verified"])
        for src in (raw_by_key["lightgbm"], raw_by_key["catboost"], raw_q)
        if "zero_truncation_verified" in src and src["zero_truncation_verified"] is not None
    ]
    zero_trunc_flags.extend(
        bool(rec["zero_truncation_verified"])
        for rec in milestone_comparison
        if "zero_truncation_verified" in rec and rec["zero_truncation_verified"] is not None
    )
    cb_declared_champ = raw_by_key["catboost"].get("champion_model")

    audit_metadata: dict[str, Any] = {
        "schema_version": "v4.1",
        "milestones_present": sorted(
            {str(rec["milestone"]) for rec in milestone_comparison if rec.get("milestone")},
            key=lambda m: _MILESTONE_ORDER.get(m, 99),
        ),
        "zero_truncation_verified_all": bool(zero_trunc_flags) and all(zero_trunc_flags),
        "missing_optional_milestone_files": missing_optional,
        "academic_honesty_note": _ACADEMIC_HONESTY_NOTE,
    }
    if cb_declared_champ is not None:
        audit_metadata["champion_agreement_with_catboost_artifact"] = (
            str(cb_declared_champ) == champion_model
        )

    summary: dict[str, Any] = {
        "champion_model": champion_model,
        "champion_selection_reason": champion_reason,
        "selected_feature_set": selected_feature_set,
        "models": models,
        "ablation_multiseed": ablation,
        "quantile": quantile,
        "milestone_comparison": milestone_comparison,
        "audit_metadata": audit_metadata,
    }
    validate_metrics_summary(summary)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    if verify_predictions:
        verify_artifact_bundle(out_path.parent, summary)

    print(
        f"[DS-12 merge_metrics] champion={champion_model} ({champion_reason}) | "
        f"selected_feature_set={selected_feature_set} | milestones={len(milestone_comparison)} | "
        f"zero_trunc_all={audit_metadata['zero_truncation_verified_all']}"
    )
    if missing_optional:
        print(
            f"[DS-12 merge_metrics] Optional milestone files not yet present ({len(missing_optional)}): "
            + ", ".join(missing_optional)
        )
    print(f"Saved merged metrics: {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DS-12 (T015/T034): Merge per-model metrics JSON")
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--tuning-dir", type=Path, default=DEFAULT_TUNING_DIR)
    parser.add_argument("--m0-backup-dir", type=Path, default=DEFAULT_M0_BACKUP_DIR)
    parser.add_argument(
        "--verify-predictions",
        action="store_true",
        help="Cross-verify metrics.json against all 5 Parquet files and Dashboard contract.",
    )
    args = parser.parse_args()
    merge_metrics(
        metrics_dir=args.metrics_dir,
        output_path=args.output,
        tuning_dir=args.tuning_dir,
        m0_backup_dir=args.m0_backup_dir,
        verify_predictions=args.verify_predictions,
    )


if __name__ == "__main__":
    main()
