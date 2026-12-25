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
    "val_f1_mae",
    "val_f2_mae",
    "val_mean_mae",
    "milestone",
    "best_alpha",
    "selected_feature_version",
    "selected_feature_set",
)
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


def _is_nonneg_finite_num(value: Any) -> bool:
    return type(value) in (int, float) and bool(np.isfinite(value)) and float(value) >= 0.0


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
        return winner, f"lower {metric_key} ({lgbm_score:.6f} vs {cb_score:.6f})"

    # Tie-break within 0.0005 using val_mean_mae (or test_mae), then std.
    lgbm_mae = lgbm_raw.get("val_mean_mae", lgbm_raw.get("test_mae"))
    cb_mae = cb_raw.get("val_mean_mae", cb_raw.get("test_mae"))
    if _is_nonneg_finite_num(lgbm_mae) and _is_nonneg_finite_num(cb_mae):
        if float(lgbm_mae) != float(cb_mae):
            winner = "catboost" if float(cb_mae) < float(lgbm_mae) else "lightgbm"
            return (
                winner,
                f"tie-break MAE ({float(lgbm_mae):.4f} vs {float(cb_mae):.4f}; "
                f"{metric_key} delta={abs(diff):.6f} < {TIE_BREAK_DELTA})",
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
    # Only prefer X_full if it strictly beats X_base (Occam's Razor on ties).
    if float(ablation["full_mean"]) < float(ablation["base_mean"]):
        return full_label
    return base_label


def _collect_milestone_comparison(
    tuning_dir: Path | None,
    m0_backup_dir: Path | None,
    models: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build quantitative `Mốc 0 -> 1 -> 2 -> 3` comparison records from available files."""
    records: list[dict[str, Any]] = []

    if m0_backup_dir is not None and m0_backup_dir.is_dir():
        for model_name in ("ridge", "lightgbm", "catboost"):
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
                        "source": str(p.name),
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
                    "source": str(q_m0.name),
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
                    "source": path.name,
                }
                if "local_test_rmsle" in d:
                    rec["test_rmsle"] = d["local_test_rmsle"]
                if "local_test_mae" in d:
                    rec["test_mae"] = d["local_test_mae"]
                records.append(rec)

    if not records:
        for model_name, entry in models.items():
            records.append(
                {
                    "milestone": entry.get("milestone", "m0_v4"),
                    "model_name": model_name,
                    "cv_mean_rmsle": entry.get("cv_5fold_mean_rmsle", entry["val_mean_rmsle"]),
                    "test_rmsle": entry["test_rmsle"],
                    "test_mae": entry["test_mae"],
                    "source": f"{model_name}.json",
                }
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
    if "delta_val_mean_rmsle" in raw_ablation and np.isfinite(raw_ablation["delta_val_mean_rmsle"]):
        ablation["delta_val_mean_rmsle"] = float(raw_ablation["delta_val_mean_rmsle"])

    raw_q = raw_by_key["quantile"]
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
        raw_by_key[champion_model], raw_by_key["lightgbm"], ablation
    )
    t_dir = Path(tuning_dir) if tuning_dir is not None else None
    b_dir = Path(m0_backup_dir) if m0_backup_dir is not None else None
    milestone_comparison = _collect_milestone_comparison(t_dir, b_dir, models)

    summary: dict[str, Any] = {
        "champion_model": champion_model,
        "champion_selection_reason": champion_reason,
        "selected_feature_set": selected_feature_set,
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
