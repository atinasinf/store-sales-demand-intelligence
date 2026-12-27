"""DS-12 (T015 / T034): Aggregate per-model JSON metrics into `data/artifacts/metrics.json`.

Owner: TV3 | Reviewer: TV2
Aligned with:
  - `specs/001-ml-v41-tuning/data-model.md` (`MetricsSummary`)
  - `dashboard/common/forecast.py` (`validate_metrics_schema`)
  - Precedence Rule v4.1: select `champion_model` and `selected_feature_set` objectively
    from CV metrics (never hardcode `X_full`), and compile `milestone_comparison`
    (`Mốc 0 -> Mốc 1 -> Mốc 2 -> Mốc 3`) whenever milestone artifacts are present.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_METRICS_DIR = REPO_ROOT / "data" / "artifacts" / "metrics"
DEFAULT_TUNING_DIR = REPO_ROOT / "data" / "artifacts" / "tuning"
DEFAULT_M0_BACKUP_DIR = REPO_ROOT / "data" / "artifacts_m0_v4" / "metrics"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "artifacts" / "metrics.json"

MODEL_KEYS: tuple[str, ...] = ("seasonal_naive", "ridge", "lightgbm", "catboost")
CHAMPION_CANDIDATES: tuple[str, ...] = ("lightgbm", "catboost")
VALID_FEATURE_SETS: tuple[str, ...] = ("X_base", "X_full", "X_base_v2", "X_full_v2")
MILESTONE_ORDER: dict[str, int] = {
    "m0_v4": 0,
    "m1_protocol": 1,
    "m2_feature_v2": 2,
    "m3_tuned": 3,
}
SKIPPED_TUNING_FILES: frozenset[str] = frozenset(
    {"kmeans_best_params.json", "isolation_forest_best_params.json"}
)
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
    "cv_mean_mae",
    "val_f1_mae",
    "val_f2_mae",
    "val_mean_mae",
    "milestone",
    "best_alpha",
    "selected_feature_version",
    "selected_feature_set",
)
REQUIRED_ABLATION_NUM_FIELDS: tuple[str, ...] = (
    "base_mean",
    "base_std",
    "full_mean",
    "full_std",
)
REQUIRED_QUANTILE_FIELDS: tuple[str, ...] = (
    "pinball_p10",
    "pinball_p50",
    "pinball_p90",
    "empirical_coverage_pct",
)
OPTIONAL_QUANTILE_PCT_FIELDS: tuple[str, ...] = (
    "below_p10_pct",
    "above_p90_pct",
    "coverage_pct",
)
OPTIONAL_QUANTILE_SIGNED_FIELDS: tuple[str, ...] = ("q_lo", "q_hi")
OPTIONAL_QUANTILE_EXT_FIELDS: tuple[str, ...] = (
    "q_lo",
    "q_hi",
    "below_p10_pct",
    "above_p90_pct",
    "coverage_pct",
    "cqr_mode",
    "milestone",
)
TIE_BREAK_DELTA: float = 0.0005


def _load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file and ensure the top-level value is a dictionary."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_finite_num(value: Any) -> bool:
    return type(value) in (int, float) and bool(np.isfinite(value))


def _is_nonneg_finite_num(value: Any) -> bool:
    return _is_finite_num(value) and float(value) >= 0.0


def _extract_val_mean_mae(raw: dict[str, Any]) -> float | None:
    """Return validation mean MAE without ever falling back to `local_test` (`test_mae`)."""
    val_mean = raw.get("val_mean_mae")
    if _is_nonneg_finite_num(val_mean):
        return float(val_mean)
    f1_mae = raw.get("val_f1_mae")
    f2_mae = raw.get("val_f2_mae")
    if _is_nonneg_finite_num(f1_mae) and _is_nonneg_finite_num(f2_mae):
        return (float(f1_mae) + float(f2_mae)) / 2.0
    return None


def _extract_milestone_label(raw: dict[str, Any]) -> str:
    """Infer milestone tag cleanly (`m0_v4` when legacy v4 JSON omits `milestone`)."""
    ms = raw.get("milestone")
    if isinstance(ms, str) and ms.strip():
        return ms.strip()
    return "m0_v4"


def _extract_feature_set_name(raw: dict[str, Any]) -> str | None:
    """Extract canonical feature-set name from v4/v4.1 JSON keys when available."""
    for key in ("selected_feature_set", "primary_variant", "feature_set_name"):
        val = raw.get(key)
        if val in VALID_FEATURE_SETS:
            return str(val)
    fs = raw.get("feature_set")
    if isinstance(fs, str) and fs in VALID_FEATURE_SETS:
        return fs
    if isinstance(fs, dict) and fs.get("name") in VALID_FEATURE_SETS:
        return str(fs["name"])
    return None


def validate_metrics_summary(metrics: dict[str, Any]) -> None:
    """Validate `metrics.json` against Section 2.4 Dashboard contract & `MetricsSummary`."""
    if not isinstance(metrics, dict):
        raise TypeError("metrics.json root must be a dict")
    if metrics.get("champion_model") not in CHAMPION_CANDIDATES:
        raise ValueError(
            f"Invalid or missing champion_model (expected {CHAMPION_CANDIDATES}): "
            f"{metrics.get('champion_model')!r}"
        )
    for key in (
        "champion_model",
        "selected_feature_set",
        "models",
        "ablation_multiseed",
        "quantile",
        "milestone_comparison",
    ):
        if key not in metrics:
            raise ValueError(f"metrics.json missing required key: '{key}'")

    if metrics["selected_feature_set"] not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Invalid selected_feature_set (expected {VALID_FEATURE_SETS}): "
            f"{metrics['selected_feature_set']!r}"
        )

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
    for field in REQUIRED_ABLATION_NUM_FIELDS:
        if not _is_nonneg_finite_num(ablation.get(field)):
            raise ValueError(f"Invalid or missing ablation_multiseed.{field}: {ablation.get(field)!r}")
    seeds = ablation.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError(f"Invalid ablation_multiseed.seeds: {seeds!r}")

    quantile = metrics["quantile"]
    if not isinstance(quantile, dict):
        raise TypeError("metrics.json['quantile'] must be a dict")
    for field in REQUIRED_QUANTILE_FIELDS:
        if not _is_nonneg_finite_num(quantile.get(field)):
            raise ValueError(f"Invalid or missing quantile.{field}: {quantile.get(field)!r}")
    if float(quantile["empirical_coverage_pct"]) > 100.0:
        raise ValueError(
            f"empirical_coverage_pct out of range [0, 100]: {quantile['empirical_coverage_pct']}"
        )
    for field in OPTIONAL_QUANTILE_PCT_FIELDS:
        if field in quantile:
            val = quantile[field]
            if not _is_nonneg_finite_num(val) or float(val) > 100.0:
                raise ValueError(f"quantile.{field} out of range [0, 100]: {val!r}")
    for field in OPTIONAL_QUANTILE_SIGNED_FIELDS:
        if field in quantile and not _is_finite_num(quantile[field]):
            raise ValueError(f"quantile.{field} must be finite (positive or negative): {quantile[field]!r}")

    milestones = metrics["milestone_comparison"]
    if not isinstance(milestones, list) or not milestones:
        raise ValueError("metrics.json['milestone_comparison'] must be a non-empty list")
    for idx, rec in enumerate(milestones):
        if not isinstance(rec, dict) or "milestone" not in rec or "model_name" not in rec:
            raise ValueError(f"milestone_comparison[{idx}] missing 'milestone' or 'model_name'")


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

    if "val_mean_mae" not in entry:
        derived_val_mae = _extract_val_mean_mae(raw)
        if derived_val_mae is not None:
            entry["val_mean_mae"] = round(derived_val_mae, 6)
    return entry


def _select_champion(
    lgbm_raw: dict[str, Any],
    cb_raw: dict[str, Any],
) -> tuple[str, str]:
    """Select champion objectively between LightGBM and CatBoost on CV metrics only.

    Hierarchy (SS-TSF-2026-V4.1):
      1. Lower `cv_5fold_mean_rmsle` (when both models report 5-fold CV), else `val_mean_rmsle`.
      2. If `|delta| < 0.0005`: apples-to-apples validation MAE (`cv_mean_mae` for 5-fold,
         or `val_mean_mae` / mean of `val_f1_mae` & `val_f2_mae` — NEVER `test_mae`).
      3. If still tied: apples-to-apples `std` (`cv_5fold_std_rmsle` for 5-fold, or matched
         `ablation_multiseed` std when both models provide it).
      4. Final fallback: lower primary CV RMSLE (then faster `fit_seconds`, then `lightgbm`).
    """
    use_5fold = _is_nonneg_finite_num(lgbm_raw.get("cv_5fold_mean_rmsle")) and _is_nonneg_finite_num(
        cb_raw.get("cv_5fold_mean_rmsle")
    )
    metric_key = "cv_5fold_mean_rmsle" if use_5fold else "val_mean_rmsle"
    lgbm_score = float(lgbm_raw[metric_key])
    cb_score = float(cb_raw[metric_key])
    diff = lgbm_score - cb_score

    if abs(diff) >= TIE_BREAK_DELTA:
        winner = "catboost" if diff > 0 else "lightgbm"
        return winner, f"lower {metric_key} ({lgbm_score:.6f} vs {cb_score:.6f})"

    # Tie-break 1: validation MAE only (never leak local_test `test_mae`).
    if use_5fold:
        lgbm_mae = lgbm_raw.get("cv_mean_mae")
        cb_mae = cb_raw.get("cv_mean_mae")
        mae_label = "cv_mean_mae"
        if not (_is_nonneg_finite_num(lgbm_mae) and _is_nonneg_finite_num(cb_mae)):
            lgbm_mae = _extract_val_mean_mae(lgbm_raw)
            cb_mae = _extract_val_mean_mae(cb_raw)
            mae_label = "val_mean_mae"
    else:
        lgbm_mae = _extract_val_mean_mae(lgbm_raw)
        cb_mae = _extract_val_mean_mae(cb_raw)
        mae_label = "val_mean_mae"

    if _is_nonneg_finite_num(lgbm_mae) and _is_nonneg_finite_num(cb_mae):
        if float(lgbm_mae) != float(cb_mae):
            winner = "catboost" if float(cb_mae) < float(lgbm_mae) else "lightgbm"
            return (
                winner,
                f"tie-break {mae_label} ({float(lgbm_mae):.4f} vs {float(cb_mae):.4f}; "
                f"{metric_key} delta={abs(diff):.6f} < {TIE_BREAK_DELTA})",
            )

    # Tie-break 2: apples-to-apples std only (never mix 5-fold std with 3-seed std).
    if use_5fold:
        lgbm_std = lgbm_raw.get("cv_5fold_std_rmsle")
        cb_std = cb_raw.get("cv_5fold_std_rmsle")
        if _is_nonneg_finite_num(lgbm_std) and _is_nonneg_finite_num(cb_std):
            if float(lgbm_std) != float(cb_std):
                winner = "catboost" if float(cb_std) < float(lgbm_std) else "lightgbm"
                return (
                    winner,
                    f"tie-break cv_5fold_std_rmsle ({float(lgbm_std):.6f} vs {float(cb_std):.6f})",
                )
    else:
        lgbm_ab = lgbm_raw.get("ablation_multiseed")
        cb_ab = cb_raw.get("ablation_multiseed")
        if isinstance(lgbm_ab, dict) and isinstance(cb_ab, dict):
            lgbm_std = lgbm_ab.get("full_std")
            cb_std = cb_ab.get("full_std")
            if _is_nonneg_finite_num(lgbm_std) and _is_nonneg_finite_num(cb_std):
                if float(lgbm_std) != float(cb_std):
                    winner = "catboost" if float(cb_std) < float(lgbm_std) else "lightgbm"
                    return (
                        winner,
                        f"tie-break seed std ({float(lgbm_std):.6f} vs {float(cb_std):.6f})",
                    )

    if cb_score != lgbm_score:
        winner = "catboost" if cb_score < lgbm_score else "lightgbm"
        return winner, f"lower {metric_key} ({lgbm_score:.6f} vs {cb_score:.6f})"

    lgbm_fit = lgbm_raw.get("fit_seconds")
    cb_fit = cb_raw.get("fit_seconds")
    if _is_nonneg_finite_num(lgbm_fit) and _is_nonneg_finite_num(cb_fit) and float(cb_fit) != float(lgbm_fit):
        winner = "catboost" if float(cb_fit) < float(lgbm_fit) else "lightgbm"
        return winner, f"exact tie; faster fit_seconds ({float(lgbm_fit):.2f}s vs {float(cb_fit):.2f}s)"

    return "lightgbm", f"exact tie on {metric_key} ({lgbm_score:.6f})"


def _resolve_selected_feature_set(
    champion_model: str,
    champion_raw: dict[str, Any],
    ablation: dict[str, Any],
) -> str:
    """Resolve `selected_feature_set` objectively without hardcoding `X_full` or cross-model guessing."""
    explicit = _extract_feature_set_name(champion_raw)
    if explicit is not None:
        return explicit

    is_v2 = champion_raw.get("feature_version") == "v2" or champion_raw.get("milestone") in (
        "m2_feature_v2",
        "m3_tuned",
    )
    if champion_model == "catboost":
        # CatBoost M0/M1/M2 runs on X_full / X_full_v2; never infer it from LightGBM's ablation.
        return "X_full_v2" if is_v2 else "X_full"

    base_label = "X_base_v2" if is_v2 else "X_base"
    full_label = "X_full_v2" if is_v2 else "X_full"
    # Only prefer X_full if it strictly beats X_base (Occam's Razor on ties).
    if float(ablation["full_mean"]) < float(ablation["base_mean"]):
        return full_label
    return base_label


def _build_quantile_milestone_record(
    raw_q: dict[str, Any], milestone: str, source: str
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "milestone": milestone,
        "model_name": "quantile",
        "pinball_p10": raw_q.get("pinball_p10"),
        "pinball_p50": raw_q.get("pinball_p50"),
        "pinball_p90": raw_q.get("pinball_p90"),
        "empirical_coverage_pct": raw_q.get("empirical_coverage_pct"),
        "source": source,
    }
    for field in ("below_p10_pct", "above_p90_pct", "coverage_pct", "q_lo", "q_hi", "cqr_mode"):
        if field in raw_q and raw_q[field] is not None:
            rec[field] = raw_q[field]
    return rec


def _collect_milestone_comparison(
    tuning_dir: Path | None,
    m0_backup_dir: Path | None,
    models: dict[str, dict[str, Any]],
    raw_quantile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered quantitative `Mốc 0 -> 1 -> 2 -> 3` comparison records from available files."""
    records: list[dict[str, Any]] = []

    if m0_backup_dir is not None and m0_backup_dir.is_dir():
        for model_name in MODEL_KEYS:
            p = m0_backup_dir / f"{model_name}.json"
            if p.is_file():
                d = _load_json(p)
                rec: dict[str, Any] = {
                    "milestone": "m0_v4",
                    "model_name": model_name,
                    "cv_mean_rmsle": d.get("val_mean_rmsle", d.get("mean_val_rmsle")),
                    "test_rmsle": d.get("test_rmsle"),
                    "test_mae": d.get("test_mae"),
                    "source": str(p.name),
                }
                fs_name = _extract_feature_set_name(d)
                if fs_name is not None:
                    rec["selected_feature_set"] = fs_name
                records.append(rec)
        q_m0 = m0_backup_dir / "quantile.json"
        if q_m0.is_file():
            records.append(_build_quantile_milestone_record(_load_json(q_m0), "m0_v4", q_m0.name))

    if tuning_dir is not None and tuning_dir.is_dir():
        for path in sorted(tuning_dir.glob("*.json")):
            if path.name in SKIPPED_TUNING_FILES or path.name.endswith("_diagnostic.json"):
                continue
            d = _load_json(path)
            if "milestone" in d and "model_name" in d:
                model_name = str(d["model_name"])
                metric_name = d.get("metric_name")
                is_pinball = model_name.startswith("quantile_") or (
                    isinstance(metric_name, str) and metric_name.startswith("pinball_loss")
                )
                rec = {
                    "milestone": str(d["milestone"]),
                    "model_name": model_name,
                    "zero_truncation_verified": d.get("zero_truncation_verified"),
                    "source": path.name,
                }
                if isinstance(metric_name, str) and metric_name.strip():
                    rec["metric_name"] = metric_name.strip()
                if is_pinball:
                    # train_quantile.py stores pinball loss in `cv_mean_rmsle`; map it accurately.
                    rec["cv_mean_pinball"] = d.get("cv_mean_pinball", d.get("cv_mean_rmsle"))
                    rec["cv_std_pinball"] = d.get("cv_std_pinball", d.get("cv_std_rmsle"))
                else:
                    rec["cv_mean_rmsle"] = d.get("cv_mean_rmsle")
                    rec["cv_std_rmsle"] = d.get("cv_std_rmsle")
                fs_name = _extract_feature_set_name(d)
                if fs_name is not None:
                    rec["selected_feature_set"] = fs_name
                if isinstance(d.get("feature_version"), str):
                    rec["feature_version"] = d["feature_version"]
                if "local_test_rmsle" in d:
                    rec["test_rmsle"] = d["local_test_rmsle"]
                if "local_test_mae" in d:
                    rec["test_mae"] = d["local_test_mae"]
                records.append(rec)

    if not records:
        for model_name, entry in models.items():
            rec = {
                "milestone": _extract_milestone_label(entry),
                "model_name": model_name,
                "cv_mean_rmsle": entry.get("cv_5fold_mean_rmsle", entry["val_mean_rmsle"]),
                "test_rmsle": entry["test_rmsle"],
                "test_mae": entry["test_mae"],
                "source": f"{model_name}.json",
            }
            fs_name = _extract_feature_set_name(entry)
            if fs_name is not None:
                rec["selected_feature_set"] = fs_name
            records.append(rec)

    if raw_quantile is not None:
        q_ms = _extract_milestone_label(raw_quantile)
        has_q_for_ms = any(
            r.get("model_name") == "quantile" and r.get("milestone") == q_ms for r in records
        )
        if not has_q_for_ms:
            records.append(_build_quantile_milestone_record(raw_quantile, q_ms, "quantile.json"))

    records.sort(
        key=lambda r: (
            MILESTONE_ORDER.get(str(r.get("milestone")), 99),
            str(r.get("model_name")),
            str(r.get("source", "")),
        )
    )
    return records


def merge_metrics(
    metrics_dir: str | Path = DEFAULT_METRICS_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    tuning_dir: str | Path | None = DEFAULT_TUNING_DIR,
    m0_backup_dir: str | Path | None = DEFAULT_M0_BACKUP_DIR,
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

    input_milestones = {key: _extract_milestone_label(raw_by_key[key]) for key in REQUIRED_FILES}
    unique_milestones = sorted(set(input_milestones.values()))
    mixed_milestones = len(unique_milestones) > 1
    if mixed_milestones:
        print(
            f"[DS-12 merge_metrics WARNING] Mixed milestones detected across inputs: {input_milestones}"
        )

    champion_model, champion_reason = _select_champion(
        raw_by_key["lightgbm"], raw_by_key["catboost"]
    )

    raw_ablation = raw_by_key["lightgbm"].get("ablation_multiseed")
    if not isinstance(raw_ablation, dict):
        raise ValueError("lightgbm.json is missing required 'ablation_multiseed' object")
    for field in REQUIRED_ABLATION_NUM_FIELDS:
        if not _is_nonneg_finite_num(raw_ablation.get(field)):
            raise ValueError(
                f"lightgbm.json ablation_multiseed missing or invalid '{field}': {raw_ablation.get(field)!r}"
            )
    raw_seeds = raw_ablation.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds or any(type(s) is not int for s in raw_seeds):
        raise ValueError(f"lightgbm.json invalid ablation_multiseed.seeds: {raw_seeds!r}")
    ablation: dict[str, Any] = {
        "base_mean": float(raw_ablation["base_mean"]),
        "base_std": float(raw_ablation["base_std"]),
        "full_mean": float(raw_ablation["full_mean"]),
        "full_std": float(raw_ablation["full_std"]),
        "seeds": [int(s) for s in raw_seeds],
    }
    raw_delta = raw_ablation.get("delta_val_mean_rmsle")
    if _is_finite_num(raw_delta):
        ablation["delta_val_mean_rmsle"] = float(raw_delta)

    raw_q = raw_by_key["quantile"]
    for field in REQUIRED_QUANTILE_FIELDS:
        if not _is_nonneg_finite_num(raw_q.get(field)):
            raise ValueError(f"quantile.json missing or invalid '{field}': {raw_q.get(field)!r}")
    quantile: dict[str, Any] = {
        "pinball_p10": float(raw_q["pinball_p10"]),
        "pinball_p50": float(raw_q["pinball_p50"]),
        "pinball_p90": float(raw_q["pinball_p90"]),
        "empirical_coverage_pct": float(raw_q["empirical_coverage_pct"]),
    }
    for field in OPTIONAL_QUANTILE_EXT_FIELDS:
        if field in raw_q and raw_q[field] is not None:
            quantile[field] = raw_q[field]

    selected_feature_set = _resolve_selected_feature_set(
        champion_model, raw_by_key[champion_model], ablation
    )
    t_dir = Path(tuning_dir) if tuning_dir is not None else None
    b_dir = Path(m0_backup_dir) if m0_backup_dir is not None else None
    milestone_comparison = _collect_milestone_comparison(
        t_dir, b_dir, models, raw_quantile=raw_q
    )

    summary: dict[str, Any] = {
        "champion_model": champion_model,
        "champion_selection_reason": champion_reason,
        "selected_feature_set": selected_feature_set,
        "input_milestones": input_milestones,
        "mixed_milestones": mixed_milestones,
        "models": models,
        "ablation_multiseed": ablation,
        "quantile": quantile,
        "milestone_comparison": milestone_comparison,
    }
    validate_metrics_summary(summary)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[DS-12 merge_metrics] champion={champion_model} ({champion_reason}) | "
        f"selected_feature_set={selected_feature_set} | milestones={len(milestone_comparison)}"
    )
    print(f"Saved merged metrics: {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DS-12 (T015/T034): Merge per-model metrics JSON")
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--tuning-dir", type=Path, default=DEFAULT_TUNING_DIR)
    parser.add_argument("--m0-backup-dir", type=Path, default=DEFAULT_M0_BACKUP_DIR)
    args = parser.parse_args()
    merge_metrics(
        metrics_dir=args.metrics_dir,
        output_path=args.output,
        tuning_dir=args.tuning_dir,
        m0_backup_dir=args.m0_backup_dir,
    )


if __name__ == "__main__":
    main()
