"""Unit tests for DS-12 (T015 / T034) `src/models/merge_metrics.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DASHBOARD_DIR = REPO_ROOT / "dashboard"
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from common.forecast import validate_metrics_schema  # noqa: E402
from src.models.merge_metrics import (  # noqa: E402
    merge_metrics,
    validate_metrics_summary,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _base_m0_files(metrics_dir: Path) -> None:
    _write_json(
        metrics_dir / "seasonal_naive.json",
        {
            "val_f1_rmsle": 0.61,
            "val_f2_rmsle": 0.59,
            "val_mean_rmsle": 0.60,
            "test_rmsle": 0.605,
            "test_mae": 72.0,
            "fit_seconds": 0.8,
            "val_f1_mae": 70.0,
            "val_f2_mae": 71.0,
        },
    )
    _write_json(
        metrics_dir / "ridge.json",
        {
            "model": "ridge",
            "val_f1_rmsle": 0.45,
            "val_f2_rmsle": 0.47,
            "val_mean_rmsle": 0.46,
            "test_rmsle": 0.52,
            "test_mae": 96.0,
            "fit_seconds": 40.0,
            "val_f1_mae": 102.0,
            "val_f2_mae": 104.0,
            "best_alpha": 100.0,
        },
    )
    # Mirrors real DS-07 Mốc 0 output: no `val_mean_mae`, has `primary_variant: "X_full"`.
    _write_json(
        metrics_dir / "lightgbm.json",
        {
            "val_f1_rmsle": 0.388,
            "val_f2_rmsle": 0.408,
            "val_mean_rmsle": 0.398,
            "test_rmsle": 0.4286,
            "test_mae": 73.98,
            "fit_seconds": 55.0,
            "val_f1_mae": 55.17,
            "val_f2_mae": 64.24,
            "primary_variant": "X_full",
            "ablation_multiseed": {
                "base_mean": 0.3975,
                "base_std": 0.0012,
                "full_mean": 0.3980,
                "full_std": 0.0015,
                "delta_val_mean_rmsle": None,
                "seeds": [42, 100, 2026],
            },
        },
    )
    # Mirrors real T014 `catboost.json` artifact supplied for Mốc 0.
    _write_json(
        metrics_dir / "catboost.json",
        {
            "model": "catboost",
            "random_seed": 42,
            "early_stopping_protocol": "in_train_last_16d_no_missing_day",
            "val_f1_rmsle": 0.389954,
            "val_f2_rmsle": 0.430177,
            "val_mean_rmsle": 0.410065,
            "val_f1_mae": 59.75365,
            "val_f2_mae": 76.686495,
            "val_mean_mae": 68.220073,
            "test_rmsle": 0.428433,
            "test_mae": 80.749118,
            "fit_seconds": 3776.8804,
        },
    )
    _write_json(
        metrics_dir / "quantile.json",
        {
            "pinball_p10": 42.0972,
            "pinball_p50": 94.3027,
            "pinball_p90": 55.8474,
            "empirical_coverage_pct": 73.15,
        },
    )


def test_merge_m0_matches_dashboard_and_uses_primary_variant(tmp_path: Path) -> None:
    m_dir = tmp_path / "metrics"
    out_path = tmp_path / "metrics.json"
    _base_m0_files(m_dir)

    summary = merge_metrics(
        metrics_dir=m_dir,
        output_path=out_path,
        tuning_dir=tmp_path / "missing_tuning",
        m0_backup_dir=tmp_path / "missing_backup",
    )

    validate_metrics_schema(summary)
    validate_metrics_summary(summary)
    assert out_path.is_file()
    assert summary["champion_model"] == "lightgbm"
    # Even though ablation base_mean < full_mean, M0 predictions/lightgbm.parquet is X_full.
    assert summary["selected_feature_set"] == "X_full"
    assert summary["mixed_milestones"] is False
    # `delta_val_mean_rmsle: None` must not crash and must be omitted cleanly.
    assert "delta_val_mean_rmsle" not in summary["ablation_multiseed"]
    # Derived val_mean_mae from (55.17 + 64.24) / 2.
    assert summary["models"]["lightgbm"]["val_mean_mae"] == pytest.approx(59.705)
    assert summary["models"]["catboost"]["test_rmsle"] == pytest.approx(0.428433)
    assert {r["model_name"] for r in summary["milestone_comparison"]} == {
        "seasonal_naive",
        "ridge",
        "lightgbm",
        "catboost",
        "quantile",
    }


def test_tie_break_never_falls_back_to_test_mae(tmp_path: Path) -> None:
    m_dir = tmp_path / "metrics"
    _base_m0_files(m_dir)
    lgbm_path = m_dir / "lightgbm.json"
    cb_path = m_dir / "catboost.json"

    # Within TIE_BREAK_DELTA (0.0002 < 0.0005):
    # LightGBM has worse test_mae (999.0) but BETTER val MAE ((50 + 52)/2 = 51 < 68.22).
    lgbm = json.loads(lgbm_path.read_text(encoding="utf-8"))
    lgbm["val_mean_rmsle"] = 0.4102
    lgbm["val_f1_mae"] = 50.0
    lgbm["val_f2_mae"] = 52.0
    lgbm["test_mae"] = 999.0
    lgbm.pop("val_mean_mae", None)
    _write_json(lgbm_path, lgbm)

    cb = json.loads(cb_path.read_text(encoding="utf-8"))
    cb["val_mean_rmsle"] = 0.4100
    cb["val_mean_mae"] = 68.22
    cb["test_mae"] = 10.0
    _write_json(cb_path, cb)

    summary = merge_metrics(
        metrics_dir=m_dir,
        output_path=tmp_path / "metrics.json",
        tuning_dir=None,
        m0_backup_dir=None,
    )
    assert summary["champion_model"] == "lightgbm"
    assert "val_mean_mae" in summary["champion_selection_reason"]
    assert "test_mae" not in summary["champion_selection_reason"]


def test_catboost_winner_does_not_borrow_lgbm_ablation_feature_set(tmp_path: Path) -> None:
    m_dir = tmp_path / "metrics"
    _base_m0_files(m_dir)
    cb = json.loads((m_dir / "catboost.json").read_text(encoding="utf-8"))
    cb["val_mean_rmsle"] = 0.3900
    _write_json(m_dir / "catboost.json", cb)

    summary = merge_metrics(
        metrics_dir=m_dir,
        output_path=tmp_path / "metrics.json",
        tuning_dir=None,
        m0_backup_dir=None,
    )
    assert summary["champion_model"] == "catboost"
    assert summary["selected_feature_set"] == "X_full"


def test_m3_milestone_comparison_maps_quantile_pinball_and_orders_milestones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m_dir = tmp_path / "metrics"
    t_dir = tmp_path / "tuning"
    b_dir = tmp_path / "m0_backup"
    _base_m0_files(m_dir)
    _base_m0_files(b_dir)

    # Mark ridge as m3_tuned while others remain m0_v4 to verify mixed-milestone warning.
    ridge = json.loads((m_dir / "ridge.json").read_text(encoding="utf-8"))
    ridge["milestone"] = "m3_tuned"
    _write_json(m_dir / "ridge.json", ridge)

    # Update quantile with Asymmetric CQR (negative q_hi is mathematically valid in v4.1).
    _write_json(
        m_dir / "quantile.json",
        {
            "milestone": "m3_tuned",
            "cqr_mode": "global",
            "pinball_p10": 38.0,
            "pinball_p50": 88.0,
            "pinball_p90": 51.0,
            "empirical_coverage_pct": 80.4,
            "coverage_pct": 80.4,
            "below_p10_pct": 10.1,
            "above_p90_pct": 9.5,
            "q_lo": 0.145,
            "q_hi": -0.025,
        },
    )

    _write_json(t_dir / "kmeans_best_params.json", {"model_name": "kmeans", "milestone": "m3_tuned"})
    _write_json(
        t_dir / "isolation_forest_best_params.json",
        {"model_name": "isolation_forest", "milestone": "m3_tuned"},
    )
    _write_json(
        t_dir / "catboost_m1_protocol_diagnostic.json",
        {"model_name": "catboost", "milestone": "m1_protocol"},
    )
    _write_json(
        t_dir / "lightgbm_m1_protocol.json",
        {
            "model_name": "lightgbm",
            "milestone": "m1_protocol",
            "selected_feature_set": "X_base",
            "cv_mean_rmsle": 0.391,
            "cv_std_rmsle": 0.012,
            "zero_truncation_verified": True,
        },
    )
    _write_json(
        t_dir / "quantile_p10_best_params.json",
        {
            "model_name": "quantile_p10",
            "milestone": "m3_tuned",
            "metric_name": "pinball_loss_alpha_0.10",
            "cv_mean_rmsle": 34.56,
            "cv_std_rmsle": 2.1,
            "zero_truncation_verified": True,
        },
    )

    summary = merge_metrics(
        metrics_dir=m_dir,
        output_path=tmp_path / "metrics.json",
        tuning_dir=t_dir,
        m0_backup_dir=b_dir,
    )
    captured = capsys.readouterr()
    assert summary["mixed_milestones"] is True
    assert "Mixed milestones detected" in captured.out
    assert summary["quantile"]["q_hi"] == pytest.approx(-0.025)

    recs = summary["milestone_comparison"]
    sources = {r["source"] for r in recs}
    assert "kmeans_best_params.json" not in sources
    assert "isolation_forest_best_params.json" not in sources
    assert "catboost_m1_protocol_diagnostic.json" not in sources

    # Sorted m0_v4 -> m1_protocol -> m3_tuned.
    order_ranks = [
        {"m0_v4": 0, "m1_protocol": 1, "m2_feature_v2": 2, "m3_tuned": 3}[r["milestone"]]
        for r in recs
    ]
    assert order_ranks == sorted(order_ranks)

    q_p10 = next(r for r in recs if r["model_name"] == "quantile_p10")
    assert "cv_mean_rmsle" not in q_p10
    assert q_p10["cv_mean_pinball"] == pytest.approx(34.56)
    assert q_p10["metric_name"] == "pinball_loss_alpha_0.10"

    q_m3 = next(r for r in recs if r["model_name"] == "quantile" and r["milestone"] == "m3_tuned")
    assert q_m3["below_p10_pct"] == pytest.approx(10.1)


def test_validation_rejects_invalid_champion_feature_set_and_missing_files(tmp_path: Path) -> None:
    m_dir = tmp_path / "metrics"
    _base_m0_files(m_dir)
    summary = merge_metrics(
        metrics_dir=m_dir,
        output_path=tmp_path / "metrics.json",
        tuning_dir=None,
        m0_backup_dir=None,
    )

    bad_champ = dict(summary, champion_model="ridge")
    with pytest.raises(ValueError, match="champion_model"):
        validate_metrics_summary(bad_champ)

    bad_fs = dict(summary, selected_feature_set="X_invalid")
    with pytest.raises(ValueError, match="selected_feature_set"):
        validate_metrics_summary(bad_fs)

    bad_q = dict(summary, quantile={**summary["quantile"], "below_p10_pct": 105.0})
    with pytest.raises(ValueError, match="below_p10_pct"):
        validate_metrics_summary(bad_q)

    (m_dir / "catboost.json").unlink()
    with pytest.raises(FileNotFoundError, match="catboost.json"):
        merge_metrics(metrics_dir=m_dir, output_path=tmp_path / "metrics.json")
