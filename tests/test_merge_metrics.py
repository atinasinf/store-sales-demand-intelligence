"""Unit tests for DS-12 (T015 / T034) `src/models/merge_metrics.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dashboard.common.forecast import validate_metrics_schema
from src.models.merge_metrics import (
    _resolve_selected_feature_set,
    _select_champion,
    merge_metrics,
    validate_metrics_summary,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_fixture_tree(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    metrics_dir = tmp_path / "artifacts" / "metrics"
    tuning_dir = tmp_path / "artifacts" / "tuning"
    m0_dir = tmp_path / "artifacts_m0_v4" / "metrics"
    out_path = tmp_path / "artifacts" / "metrics.json"

    _write_json(
        metrics_dir / "seasonal_naive.json",
        {
            "val_f1_rmsle": 0.5176,
            "val_f2_rmsle": 0.5212,
            "val_mean_rmsle": 0.5194,
            "test_rmsle": 0.6170,
            "test_mae": 96.54,
            "fit_seconds": 5.2,
        },
    )
    _write_json(
        metrics_dir / "ridge.json",
        {
            "val_f1_rmsle": 0.4224,
            "val_f2_rmsle": 0.4397,
            "val_mean_rmsle": 0.4310,
            "test_rmsle": 0.5207,
            "test_mae": 95.94,
            "fit_seconds": 267.6,
            "cv_5fold_mean_rmsle": 0.4527,
            "cv_5fold_std_rmsle": 0.0218,
            "milestone": "m3_tuned",
            "best_alpha": 100000.0,
            "selected_feature_version": "v4",
            "selected_feature_set": "X_base",
        },
    )
    _write_json(
        metrics_dir / "lightgbm.json",
        {
            "val_f1_rmsle": 0.3728,
            "val_f2_rmsle": 0.4018,
            "val_mean_rmsle": 0.3873,
            "test_rmsle": 0.3858,
            "test_mae": 57.00,
            "fit_seconds": 496.78,
            "val_mean_mae": 55.59,
            "cv_5fold_mean_rmsle": 0.39651,
            "cv_5fold_std_rmsle": 0.000197,
            "cv_5fold_mean_mae": 55.59,
            "milestone": "m3_tuned",
            "selected_feature_version": "v2",
            "selected_feature_set": "X_base_v2",
            "zero_truncation_verified": True,
            "ablation_multiseed": {
                "base_mean": 0.39651,
                "base_std": 0.000197,
                "full_mean": 0.396381,
                "full_std": 0.000516,
                "delta_cv5_mean_rmsle": 0.00013,
                "delta_val_mean_rmsle": 0.00013,
                "seeds": [42, 100, 2026],
                "metric_scope": "cv_5fold_mean_rmsle",
            },
            "feature_set_selection": {
                "selected_feature_set": "X_base_v2",
                "decision_reason": "Selected X_base_v2 by Dual Occam's Razor",
            },
        },
    )
    _write_json(
        metrics_dir / "catboost.json",
        {
            "val_f1_rmsle": 0.3782,
            "val_f2_rmsle": 0.4088,
            "val_mean_rmsle": 0.3935,
            "val_mean_mae": 58.72,
            "test_rmsle": 0.3882,
            "test_mae": 60.30,
            "fit_seconds": 1704.5,
            "cv_5fold_mean_rmsle": 0.399422,
            "cv_5fold_std_rmsle": 0.000192,
            "cv_5fold_mean_mae": 58.58,
            "milestone": "m3_tuned",
            "selected_feature_version": "v2",
            "selected_feature_set": "X_base_v2",
            "champion_model": "lightgbm",
            "zero_truncation_verified": True,
        },
    )
    _write_json(
        metrics_dir / "quantile.json",
        {
            "milestone": "m3_tuned",
            "feature_set_name": "X_full_v2",
            "cqr_mode": "groupwise",
            "cqr_selection_reason": "lower CV tail pinball",
            "pinball_p10": 31.4422,
            "pinball_p50": 77.1247,
            "pinball_p90": 47.3952,
            "empirical_coverage_pct": 78.66,
            "coverage_pct": 78.66,
            "below_p10_pct": 14.87,
            "above_p90_pct": 6.47,
            "q_lo": 0.00536,
            "q_hi": 0.027079,
            "q_lo_hi_scope": "global_reference",
            "zero_truncation_verified": True,
            "splits": {
                "local_test": {
                    "raw_before_cqr": {
                        "pinball_p10": 31.9656,
                        "pinball_p50": 77.1029,
                        "pinball_p90": 45.3232,
                        "below_p10_pct": 16.02,
                        "above_p90_pct": 8.4,
                        "coverage_pct": 75.58,
                    }
                }
            },
        },
    )
    _write_json(
        m0_dir / "quantile.json",
        {
            "pinball_p10": 42.0972,
            "pinball_p50": 94.3027,
            "pinball_p90": 55.8474,
            "empirical_coverage_pct": 73.15,
        },
    )
    _write_json(
        tuning_dir / "lightgbm_best_params.json",
        {
            "model_name": "lightgbm",
            "milestone": "m3_tuned",
            "cv_mean_rmsle": 0.39651,
            "cv_std_rmsle": 0.000197,
            "local_test_rmsle": 0.385849,
            "local_test_mae": 57.0012,
            "zero_truncation_verified": True,
        },
    )
    _write_json(
        tuning_dir / "quantile_p10_best_params.json",
        {
            "model_name": "quantile_p10",
            "milestone": "m3_tuned",
            "cv_mean_rmsle": 30.9551,
            "cv_std_rmsle": 2.8813,
            "cv_mean_pinball": 30.9551,
            "cv_std_pinball": 2.8813,
            "metric_name": "pinball_loss_alpha_0.10",
            "zero_truncation_verified": True,
        },
    )
    return metrics_dir, tuning_dir, m0_dir, out_path


def test_merge_metrics_produces_dashboard_and_v41_compliant_json(tmp_path: Path) -> None:
    metrics_dir, tuning_dir, m0_dir, out_path = _build_fixture_tree(tmp_path)
    summary = merge_metrics(
        metrics_dir=metrics_dir,
        output_path=out_path,
        tuning_dir=tuning_dir,
        m0_backup_dir=m0_dir,
    )
    assert out_path.is_file()
    validate_metrics_summary(summary)
    validate_metrics_schema(summary)

    assert summary["champion_model"] == "lightgbm"
    assert summary["selected_feature_set"] == "X_base_v2"
    assert summary["ablation_multiseed"]["selected_feature_set"] == "X_base_v2"
    assert summary["quantile"]["cqr_mode"] == "groupwise"
    assert summary["quantile"]["below_p10_pct"] == 14.87
    assert summary["quantile"]["above_p90_pct"] == 6.47
    assert summary["quantile"]["raw_before_cqr"]["coverage_pct"] == 75.58

    # Milestone comparison includes both M0 and M3 aggregate quantile records, sorted M0 -> M3.
    q_records = [r for r in summary["milestone_comparison"] if r["model_name"] == "quantile"]
    assert [r["milestone"] for r in q_records] == ["m0_v4", "m3_tuned"]
    assert summary["audit_metadata"]["zero_truncation_verified_all"] is True
    assert summary["audit_metadata"]["champion_agreement_with_catboost_artifact"] is True


def test_select_champion_uses_5fold_mae_on_tiebreak() -> None:
    # RMSLE diff = 0.0002 < 0.0005 -> tie-break MUST use cv_5fold_mean_mae (not 2-fold val_mean_mae).
    lgb = {
        "cv_5fold_mean_rmsle": 0.3965,
        "cv_5fold_mean_mae": 56.0,
        "val_mean_mae": 56.0,
        "cv_5fold_std_rmsle": 0.0003,
    }
    cb = {
        "cv_5fold_mean_rmsle": 0.3967,
        "cv_5fold_mean_mae": 55.2,  # Better 5-fold MAE than LightGBM!
        "val_mean_mae": 58.9,       # Worse 2-fold MAE — must NOT override 5-fold MAE!
        "cv_5fold_std_rmsle": 0.0002,
    }
    winner, reason = _select_champion(lgb, cb)
    assert winner == "catboost"
    assert "tie-break MAE" in reason


def test_resolve_selected_feature_set_never_hardcodes_x_full() -> None:
    # Tiny gain below Occam's Razor threshold -> must keep X_base_v2.
    ablation = {
        "base_mean": 0.39651,
        "base_std": 0.00020,
        "full_mean": 0.39638,
        "full_std": 0.00052,
    }
    assert _resolve_selected_feature_set({"milestone": "m3_tuned"}, {}, ablation) == "X_base_v2"

    # Strong gain exceeding max(0.0005, max_std) -> selects X_full_v2.
    ablation_strong = {
        "base_mean": 0.4000,
        "base_std": 0.0002,
        "full_mean": 0.3980,
        "full_std": 0.0003,
    }
    assert _resolve_selected_feature_set({"milestone": "m3_tuned"}, {}, ablation_strong) == "X_full_v2"


def test_merge_metrics_raises_on_missing_required_file(tmp_path: Path) -> None:
    metrics_dir, tuning_dir, m0_dir, out_path = _build_fixture_tree(tmp_path)
    (metrics_dir / "catboost.json").unlink()
    with pytest.raises(FileNotFoundError, match="catboost.json"):
        merge_metrics(
            metrics_dir=metrics_dir,
            output_path=out_path,
            tuning_dir=tuning_dir,
            m0_backup_dir=m0_dir,
        )


def test_negative_cqr_offset_is_valid(tmp_path: Path) -> None:
    metrics_dir, tuning_dir, m0_dir, out_path = _build_fixture_tree(tmp_path)
    q_path = metrics_dir / "quantile.json"
    q_data = json.loads(q_path.read_text(encoding="utf-8"))
    q_data["q_lo"] = -0.004368  # Negative offset is mathematically valid in Asymmetric CQR
    _write_json(q_path, q_data)

    summary = merge_metrics(
        metrics_dir=metrics_dir,
        output_path=out_path,
        tuning_dir=tuning_dir,
        m0_backup_dir=m0_dir,
    )
    assert summary["quantile"]["q_lo"] == -0.004368
    validate_metrics_schema(summary)
