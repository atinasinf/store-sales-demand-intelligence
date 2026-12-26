"""Unit tests for T026 Isolation Forest sensitivity, cutoff isolation, events, and selection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.anomaly import (  # noqa: E402
    _aggregate_if_results,
    _build_if_candidates,
    _fit_if_candidate_flags,
    _load_if_checkpoint,
    _observed_store_daily,
    _save_if_checkpoint,
    _select_if_best_params,
    _summarize_anomaly_events,
    build_anomaly_feature_for_cutoff,
)
from src.models.validation import load_config  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
FOLD_NAMES = ["cv_season", "cv_recent_1", "cv_recent_2", "fold_1", "fold_2"]


def _make_synthetic_store_sales(n_days: int = 80, n_stores: int = 3) -> pd.DataFrame:
    dates = pd.date_range("2016-04-01", periods=n_days, freq="D")
    rng = np.random.default_rng(42)
    rows = []
    for store_nbr in range(1, n_stores + 1):
        for dt in dates:
            sales = float(1000.0 + rng.normal(0.0, 20.0))
            if dt == pd.Timestamp("2016-04-16") and store_nbr == 1:
                sales = 9000.0
            rows.append(
                {
                    "store_nbr": store_nbr,
                    "date": dt,
                    "sales": max(0.0, sales),
                    "onpromotion": int(rng.integers(0, 5)),
                    "is_missing_day": False,
                }
            )
    return pd.DataFrame(rows)


def _make_summary_df(scores: dict[tuple[float, int], tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for (contam, ms), (mean_r, std_r) in scores.items():
        rows.append(
            {
                "contamination": contam,
                "max_samples": ms,
                "cv_mean_rmsle": mean_r,
                "cv_std_rmsle": std_r,
                "cv_mean_mae": 50.0,
                "anomaly_rate": contam,
                "n_folds": 5,
                "zero_truncation_verified": True,
            }
        )
    return pd.DataFrame(rows)


def test_if_candidate_grid_matches_config() -> None:
    cfg = load_config(CONFIG_PATH)
    cands = _build_if_candidates(cfg)
    assert len(cands) == 8
    assert {c["contamination"] for c in cands} == {0.005, 0.01, 0.02, 0.03}
    assert {c["max_samples"] for c in cands} == {256, 512}
    assert all(c["n_estimators"] == 500 for c in cands)


def test_if_fit_cutoff_and_score_end_date_no_leakage() -> None:
    raw = _make_synthetic_store_sales(n_days=80, n_stores=3)
    fit_end = pd.Timestamp("2016-05-15")
    score_end = pd.Timestamp("2016-06-10")

    corrupted = raw.copy()
    corrupted.loc[corrupted["date"] > fit_end, "sales"] = 999999.0

    obs_orig = _observed_store_daily(raw)
    obs_bad = _observed_store_daily(corrupted)

    flags_orig = _fit_if_candidate_flags(
        obs_orig, fit_end, score_end, contamination=0.02, max_samples=256, n_estimators=500, random_state=42
    )
    flags_bad = _fit_if_candidate_flags(
        obs_bad, fit_end, score_end, contamination=0.02, max_samples=256, n_estimators=500, random_state=42
    )
    pd.testing.assert_frame_equal(
        flags_orig.loc[flags_orig["date"] <= fit_end].reset_index(drop=True),
        flags_bad.loc[flags_bad["date"] <= fit_end].reset_index(drop=True),
        check_exact=True,
    )

    # Verify compatibility with T017 API output (no future sales leak into eval block)
    f_orig = build_anomaly_feature_for_cutoff(
        raw, fit_end_date=fit_end, score_end_date=fit_end, contamination=0.02, max_samples=256, n_estimators=500, random_state=42
    )
    f_bad = build_anomaly_feature_for_cutoff(
        corrupted, fit_end_date=fit_end, score_end_date=fit_end, contamination=0.02, max_samples=256, n_estimators=500, random_state=42
    )
    pd.testing.assert_frame_equal(f_orig, f_bad, check_exact=True)
    assert f_orig["anomaly_cnt_28d"].notna().all()
    assert f_orig["anomaly_cnt_28d"].between(0, 28).all()


def test_if_event_statistics_no_double_count() -> None:
    df = pd.DataFrame(
        [
            {"store_nbr": 1, "date": pd.Timestamp("2016-04-15"), "is_anomaly_day": 0},
            {"store_nbr": 2, "date": pd.Timestamp("2016-04-15"), "is_anomaly_day": 0},
            {"store_nbr": 1, "date": pd.Timestamp("2016-04-16"), "is_anomaly_day": 1},
            {"store_nbr": 2, "date": pd.Timestamp("2016-04-16"), "is_anomaly_day": 1},
            {"store_nbr": 1, "date": pd.Timestamp("2016-04-17"), "is_anomaly_day": 0},
            {"store_nbr": 2, "date": pd.Timestamp("2016-04-17"), "is_anomaly_day": 0},
        ]
    )
    stats = _summarize_anomaly_events(df)
    assert stats["n_observed_store_days"] == 6
    assert stats["n_anomalies"] == 2
    assert stats["n_flagged_stores"] == 2
    assert stats["n_flagged_dates"] == 1
    assert np.isclose(stats["anomaly_rate"], 2.0 / 6.0)
    eq = stats["events"]["earthquake_2016_04_16"]
    assert eq["store_days"] == 2
    assert eq["flagged_store_days"] == 2
    assert eq["flagged_stores"] == 2
    assert eq["anomaly_rate"] == 1.0


@pytest.mark.parametrize(
    ("alt_score", "expected_contam", "expected_ms"),
    [
        (0.400100, 0.01, 512),  # delta = 0.0004 < 0.0005 -> keep baseline
        (0.400000, 0.02, 256),  # delta = 0.0005 == 0.0005 -> switch
        (0.399700, 0.02, 256),  # delta = 0.0008 > 0.0005 -> switch
    ],
)
def test_if_selection_threshold_rule(
    alt_score: float, expected_contam: float, expected_ms: int
) -> None:
    summary = _make_summary_df(
        {
            (0.005, 256): (0.402000, 0.01),
            (0.005, 512): (0.401800, 0.01),
            (0.010, 256): (0.400700, 0.01),
            (0.010, 512): (0.400500, 0.01),
            (0.020, 256): (alt_score, 0.01),
            (0.020, 512): (alt_score + 0.0002, 0.01),
            (0.030, 256): (0.403000, 0.01),
            (0.030, 512): (0.403100, 0.01),
        }
    )
    selected, _, _, _, reason = _select_if_best_params(summary, baseline_contamination=0.01, threshold=0.0005)
    assert np.isclose(float(selected["contamination"]), expected_contam)
    assert int(selected["max_samples"]) == expected_ms
    assert isinstance(reason, str) and len(reason) > 0


def test_if_aggregate_rejects_incomplete_duplicate_or_truncated() -> None:
    cfg = load_config(CONFIG_PATH)
    cands = _build_if_candidates(cfg)
    rows = []
    for f in FOLD_NAMES:
        for c in cands:
            rows.append(
                {
                    "fold_name": f,
                    "contamination": c["contamination"],
                    "max_samples": c["max_samples"],
                    "rmsle": 0.40 + c["contamination"],
                    "mae": 55.0,
                    "anomaly_rate": c["contamination"],
                    "earthquake_window_flagged_stores": 10,
                    "earthquake_window_event_lift": 5.0,
                    "terremoto_event_lift": 2.0,
                    "zero_truncation_verified": True,
                }
            )
    summary = _aggregate_if_results(rows, cands, FOLD_NAMES)
    assert len(summary) == 8

    with pytest.raises(ValueError):
        _aggregate_if_results(rows[:-1], cands, FOLD_NAMES)

    dup_rows = [*rows[:-1], dict(rows[0])]
    with pytest.raises(ValueError):
        _aggregate_if_results(dup_rows, cands, FOLD_NAMES)

    trunc_rows = [dict(r) for r in rows]
    trunc_rows[0]["zero_truncation_verified"] = False
    with pytest.raises(RuntimeError):
        _aggregate_if_results(trunc_rows, cands, FOLD_NAMES)


def test_if_checkpoint_save_resume_and_signature_guard(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints" / "if_progress.json"
    rows = [
        {"fold_name": "cv_season", "contamination": 0.01, "max_samples": 256, "zero_truncation_verified": True},
        {"fold_name": "fold_1", "contamination": 0.01, "max_samples": 256, "zero_truncation_verified": False},
    ]
    _save_if_checkpoint(ckpt, signature="sig-123", results=rows, status="running", total_evaluations=40)
    loaded = _load_if_checkpoint(ckpt, signature="sig-123")
    assert len(loaded) == 1
    assert loaded[0]["fold_name"] == "cv_season"

    with pytest.raises(ValueError):
        _load_if_checkpoint(ckpt, signature="sig-other")
