"""Unit tests for DS-09 / T031 LightGBM Quantile Regression & Asymmetric CQR.

Owner: TV3 | Reviewer: TV1 (QA-17)
Run: pytest tests/test_quantile_cqr.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest

from src.features.features_full import FULL_FEATURE_COLUMNS_V2
from src.models import train_quantile as tq
from src.models.tuning_utils import (
    StopOnPlateau,
    apply_asymmetric_cqr_log,
    calibrate_asymmetric_cqr_log,
)
from src.models.validation import load_config


def _minimal_cfg() -> dict[str, Any]:
    return {
        "unsupervised": {"isolation_forest": {"contamination": 0.01}},
        "v41": {
            "unsupervised_v41": {
                "isolation_forest": {"n_estimators": 500},
                "kmeans": {"n_init": 100},
            }
        },
    }


def test_quantile_feature_schema_bans_promo_lead_1_and_forbidden_cols() -> None:
    """X_full_v2 must have 42 cols, include is_event_clean, exclude is_event & promo_lead_1."""
    cols = list(FULL_FEATURE_COLUMNS_V2)
    assert len(cols) == 42
    assert len(set(cols)) == 42
    assert "is_event_clean" in cols
    assert "is_event" not in cols
    assert "promo_lead_1" not in cols
    assert "promo_lead_1" in tq.FORBIDDEN_FEATURES
    assert tq.FORBIDDEN_FEATURES.isdisjoint(cols)
    for cat_col in tq.CATEGORICAL_FEATURES:
        assert cat_col in cols


def test_quantile_if_params_loader_reads_t026_and_falls_back(tmp_path: Path) -> None:
    """Loader reads valid T026 JSON, rejects invalid bounds, and falls back when absent."""
    cfg = _minimal_cfg()

    # Fallback when file is missing
    missing = tmp_path / "missing_if.json"
    fb = tq._resolve_quantile_if_params(cfg, if_tuning_path=missing)
    assert fb["from_t026_artifact"] is False
    assert fb["source"] == "config_default_fallback"
    assert fb["contamination"] == 0.01
    assert fb["max_samples"] == 256
    assert fb["n_estimators"] == 500
    assert fb["n_init_km"] == 100

    # Valid T026 artifact
    good = tmp_path / "isolation_forest_best_params.json"
    good.write_text(
        json.dumps(
            {
                "model_name": "isolation_forest",
                "milestone": "m3_tuned",
                "best_params": {
                    "contamination": 0.03,
                    "max_samples": 512,
                    "n_estimators": 500,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = tq._resolve_quantile_if_params(cfg, if_tuning_path=good)
    assert loaded["from_t026_artifact"] is True
    assert loaded["source"] == "isolation_forest_best_params.json"
    assert loaded["contamination"] == 0.03
    assert loaded["max_samples"] == 512
    assert loaded["n_estimators"] == 500

    # Reject out-of-range contamination
    bad_contam = tmp_path / "bad_contam.json"
    bad_contam.write_text(
        json.dumps({"best_params": {"contamination": 0.75, "max_samples": 256}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contamination"):
        tq._resolve_quantile_if_params(cfg, if_tuning_path=bad_contam)

    # Reject invalid max_samples
    bad_ms = tmp_path / "bad_ms.json"
    bad_ms.write_text(
        json.dumps({"best_params": {"contamination": 0.02, "max_samples": -10}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_samples"):
        tq._resolve_quantile_if_params(cfg, if_tuning_path=bad_ms)


def test_store_level_pre_opening_filter_keeps_zero_positive_stores() -> None:
    """Compute first_positive_sale_date across all families & keep zero-positive stores (Store 52)."""
    dates = pd.to_datetime(["2016-06-25", "2016-06-26", "2016-06-27", "2016-06-28"])
    rows: list[dict[str, Any]] = []
    # Store 1: positive sale on 2016-06-26 in NON-CORE family ("BOOKS"),
    #          and positive sale on 2016-06-28 in CORE family ("GROCERY I").
    # Store-level first_positive_sale_date must be 2016-06-26 (so 06-26 & 06-27 GROCERY I are KEPT).
    # Store 52: 0 positive sales across ALL families -> must retain ALL rows in CategoricalDtype.
    for d in dates:
        rows.append(
            {
                "date": d,
                "store_nbr": 1,
                "family": "BOOKS",
                "sales": 5.0 if d == pd.Timestamp("2016-06-26") else 0.0,
                "is_missing_day": False,
                "city": "Quito",
                "state": "Pichincha",
                "store_type": "A",
                "ml_cluster_id": 0,
            }
        )
        rows.append(
            {
                "date": d,
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": 10.0 if d == pd.Timestamp("2016-06-28") else 0.0,
                "is_missing_day": False,
                "city": "Quito",
                "state": "Pichincha",
                "store_type": "A",
                "ml_cluster_id": 0,
            }
        )
        rows.append(
            {
                "date": d,
                "store_nbr": 52,
                "family": "GROCERY I",
                "sales": 0.0,
                "is_missing_day": False,
                "city": "Manta",
                "state": "Manabi",
                "store_type": "A",
                "ml_cluster_id": 1,
            }
        )
    df = pd.DataFrame(rows)
    dates_arr = pd.to_datetime(df["date"]).dt.normalize()
    is_missing_arr = df["is_missing_day"].to_numpy(dtype=bool)
    core_arr = (df["family"] == "GROCERY I").to_numpy(dtype=bool)

    filtered = tq._filter_core_train_store_level(
        full_df=df,
        dates_arr=dates_arr,
        is_missing_arr=is_missing_arr,
        core_arr=core_arr,
        cutoff_date="2016-06-28",
    )

    # Store 1 GROCERY I: 2016-06-25 dropped (pre-opening), 06-26..06-28 kept (3 rows)
    s1_dates = sorted(filtered.loc[filtered["store_nbr"] == 1, "date"].tolist())
    assert s1_dates == [
        pd.Timestamp("2016-06-26"),
        pd.Timestamp("2016-06-27"),
        pd.Timestamp("2016-06-28"),
    ]
    # Store 52: 0 positive sales -> all 4 rows preserved so store_nbr stays in CategoricalDtype
    assert len(filtered.loc[filtered["store_nbr"] == 52]) == 4
    enc_tr, _ = tq._encode_categoricals(filtered[list(tq.CATEGORICAL_FEATURES)], ())
    assert 52 in set(enc_tr["store_nbr"].cat.categories)


def test_asymmetric_cqr_allows_positive_and_negative_offsets_and_prevents_crossing() -> None:
    """Asymmetric CQR handles both under-covered (q > 0) and over-covered (q < 0) tails cleanly."""
    rng = np.random.default_rng(42)
    n = 1000
    y_true = rng.uniform(50.0, 200.0, size=n)

    # Deliberately under-cover P10 (P10 too high -> q_lo > 0)
    # and over-cover P90 (P90 way too high -> q_hi < 0).
    p10_raw = y_true * 1.15
    p50_raw = y_true * 1.00
    p90_raw = y_true * 2.50

    q_lo, q_hi = calibrate_asymmetric_cqr_log(
        y_true_oof=y_true, p10_oof=p10_raw, p90_oof=p90_raw, alpha_low=0.10, alpha_high=0.10
    )
    assert q_lo > 0.0
    assert q_hi < 0.0

    # Also test deliberate raw crossing to confirm np.sort enforces 0 <= P10 <= P50 <= P90
    p10_c, p50_c, p90_c = apply_asymmetric_cqr_log(
        p10_raw=np.array([120.0, 0.0, 50.0]),
        p50_raw=np.array([80.0, 10.0, 60.0]),
        p90_raw=np.array([40.0, 20.0, 30.0]),
        q_lo=q_lo,
        q_hi=q_hi,
    )
    assert bool((p10_c >= 0.0).all())
    assert bool((p10_c <= p50_c).all())
    assert bool((p50_c <= p90_c).all())


def test_groupwise_vs_global_cqr_selection_ignores_local_test() -> None:
    """Selection between global and groupwise CQR must depend ONLY on fold_1 & fold_2."""
    global_m = {
        "fold_1": {"pinball_p10": 35.0, "pinball_p90": 50.0, "coverage_pct": 80.5},
        "fold_2": {"pinball_p10": 36.0, "pinball_p90": 51.0, "coverage_pct": 79.5},
        "local_test": {"pinball_p10": 1.0, "pinball_p90": 1.0, "coverage_pct": 80.0},
    }
    group_m = {
        "fold_1": {"pinball_p10": 32.0, "pinball_p90": 48.0, "coverage_pct": 80.2},
        "fold_2": {"pinball_p10": 33.0, "pinball_p90": 49.0, "coverage_pct": 79.8},
        "local_test": {"pinball_p10": 9999.0, "pinball_p90": 9999.0, "coverage_pct": 1.0},
    }
    mode_a, _ = tq._choose_cqr_mode_from_cv(global_m, group_m)
    assert mode_a == "groupwise"

    # Perturb local_test wildly in the opposite direction -> decision must stay identical
    global_m["local_test"] = {"pinball_p10": 9999.0, "pinball_p90": 9999.0, "coverage_pct": 0.0}
    group_m["local_test"] = {"pinball_p10": 0.1, "pinball_p90": 0.1, "coverage_pct": 80.0}
    mode_b, _ = tq._choose_cqr_mode_from_cv(global_m, group_m)
    assert mode_b == mode_a


def test_cqr_calib_sources_strictly_causal() -> None:
    """No evaluation split may calibrate on itself or any future fold."""
    fold_order = ["cv_season", "cv_recent_1", "cv_recent_2", "fold_1", "fold_2", "local_test"]
    rank = {name: idx for idx, name in enumerate(fold_order)}
    sources = tq._get_cqr_calib_sources()

    assert set(sources.keys()) == {"fold_1", "fold_2", "local_test"}
    for target_split, calib_folds in sources.items():
        assert len(calib_folds) >= 3
        assert target_split not in calib_folds
        assert "local_test" not in calib_folds
        for src in calib_folds:
            assert rank[src] < rank[target_split], f"Future leakage: {src} used to calibrate {target_split}"


def test_zero_truncation_guard_blocks_official_publish() -> None:
    """Official mode must refuse to pick a trial when zero_truncation_verified=False."""
    study = optuna.create_study(direction="minimize")

    def obj(trial: optuna.Trial) -> float:
        trial.suggest_float("x", 0.0, 1.0)
        trial.set_user_attr("zero_truncation_verified", False)
        return 42.0

    study.optimize(obj, n_trials=2)

    with pytest.raises(RuntimeError, match="zero_truncation_verified=True"):
        tq._load_best_complete_trial(study, require_zero_truncation=True)

    # Dry-run mode permits selecting best complete trial even with tiny tree budget
    dry_best = tq._load_best_complete_trial(study, require_zero_truncation=False)
    assert dry_best.state == optuna.trial.TrialState.COMPLETE


def test_complete_only_best_trial_and_resume_signature(tmp_path: Path) -> None:
    """Verify PRUNED/FAIL trials are ignored by StopOnPlateau/best_trial and signature catches drift."""
    db_path = tmp_path / "quantile_p10_optuna.db"
    url = tq._make_optuna_sqlite_url(db_path)
    study = optuna.create_study(direction="minimize", study_name="test_resume_sig", storage=url)

    # Trial 0: COMPLETE, verified, value=45.0
    t0 = study.ask()
    t0.suggest_float("lr", 0.015, 0.08)
    t0.set_user_attr("zero_truncation_verified", True)
    study.tell(t0, 45.0)

    # Trial 1: PRUNED (must be ignored by StopOnPlateau and best_trial)
    t1 = study.ask()
    t1.suggest_float("lr", 0.015, 0.08)
    study.tell(t1, state=optuna.trial.TrialState.PRUNED)

    # Trial 2: COMPLETE, unverified, lower value=40.0 (must be skipped when require_zero_truncation=True)
    t2 = study.ask()
    t2.suggest_float("lr", 0.015, 0.08)
    t2.set_user_attr("zero_truncation_verified", False)
    study.tell(t2, 40.0)

    # Trial 3: COMPLETE, verified, value=44.99 (improvement 0.01 < min_delta=0.05 -> stale++)
    t3 = study.ask()
    t3.suggest_float("lr", 0.015, 0.08)
    t3.set_user_attr("zero_truncation_verified", True)
    study.tell(t3, 44.99)

    best = tq._load_best_complete_trial(study, require_zero_truncation=True)
    assert best.number == 3
    assert best.value == 44.99

    cb = StopOnPlateau(patience=3, min_delta=0.05)
    hit = tq._replay_stop_on_plateau(study, cb)
    # T0 sets best=45.0 (stale=0); T1 PRUNED ignored; T2 sets best=40.0 (stale=0); T3 44.99 (stale=1)
    assert hit is False
    assert cb.stale == 1

    # Signature detects config drift (e.g. changing contamination 0.01 -> 0.03)
    cfg = load_config()
    cv_folds = tq.get_cv_folds_v41(cfg)
    core_fams = tq.load_core_families(tq.REPO_ROOT / cfg["quantiles"]["scope_file"])
    sig_a = tq._build_quantile_run_signature(
        feature_cols=FULL_FEATURE_COLUMNS_V2,
        cv_folds=cv_folds,
        if_params={"contamination": 0.01, "max_samples": 256, "n_estimators": 500, "n_init_km": 100},
        core_families=core_fams,
        seed=42,
        n_trials=35,
        init_trees=5000,
        max_trees_cap=20000,
        early_stop=100,
        plateau_patience=12,
        plateau_min_delta=0.05,
    )
    sig_b = tq._build_quantile_run_signature(
        feature_cols=FULL_FEATURE_COLUMNS_V2,
        cv_folds=cv_folds,
        if_params={"contamination": 0.03, "max_samples": 256, "n_estimators": 500, "n_init_km": 100},
        core_families=core_fams,
        seed=42,
        n_trials=35,
        init_trees=5000,
        max_trees_cap=20000,
        early_stop=100,
        plateau_patience=12,
        plateau_min_delta=0.05,
    )
    assert sig_a != sig_b
    assert len(sig_a) == 24
