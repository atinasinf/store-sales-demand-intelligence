"""Unit tests for T030 CatBoost Mốc 3 (GPU/CPU search space, cache, reuse, Champion, export)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd
import pytest

from src.models import model_catboost as cb
from src.models.tuning_utils import StopOnPlateau, compute_local_test_refit_trees


def _fake_folds() -> list[dict[str, str]]:
    return [
        {"fold_name": "cv_season"},
        {"fold_name": "cv_recent_1"},
        {"fold_name": "cv_recent_2"},
        {"fold_name": "fold_1"},
        {"fold_name": "fold_2"},
    ]


def _fake_cv_cfg() -> dict[str, int]:
    return {"init_trees": 5000, "max_trees_cap": 20000, "early_stopping_rounds": 100}


def _make_fixed_trial(params: dict) -> optuna.trial.FixedTrial:
    return optuna.trial.FixedTrial(params)


def test_suggest_params_bayesian_bernoulli_and_device_rsm() -> None:
    base = {
        "learning_rate": 0.04,
        "depth": 6,
        "l2_leaf_reg": 5.0,
        "random_strength": 1.0,
        "border_count": 128,
        "one_hot_max_size": 10,
    }

    p_bayes_gpu = cb._suggest_catboost_m3_params(
        _make_fixed_trial({**base, "bootstrap_type": "Bayesian", "bagging_temperature": 0.8}),
        device="gpu",
    )
    assert p_bayes_gpu["loss_function"] == "RMSE"
    assert "bagging_temperature" in p_bayes_gpu
    assert "subsample" not in p_bayes_gpu
    assert "rsm" not in p_bayes_gpu

    p_bern_gpu = cb._suggest_catboost_m3_params(
        _make_fixed_trial({**base, "bootstrap_type": "Bernoulli", "subsample": 0.85}),
        device="gpu",
    )
    assert "subsample" in p_bern_gpu
    assert "bagging_temperature" not in p_bern_gpu
    assert "rsm" not in p_bern_gpu

    p_cpu = cb._suggest_catboost_m3_params(
        _make_fixed_trial(
            {**base, "bootstrap_type": "Bernoulli", "subsample": 0.85, "rsm": 0.75}
        ),
        device="cpu",
    )
    assert p_cpu["rsm"] == pytest.approx(0.75)


def test_m3_columns_base_40_and_full_42() -> None:
    base_cols, base_cats = cb._m3_columns("X_base_v2")
    full_cols, full_cats = cb._m3_columns("X_full_v2")

    assert len(base_cols) == 40
    assert len(base_cats) == 5
    assert "ml_cluster_id" not in base_cols
    assert "anomaly_cnt_28d" not in base_cols

    assert len(full_cols) == 42
    assert len(full_cats) == 6
    assert "ml_cluster_id" in full_cols and "ml_cluster_id" in full_cats
    assert "anomaly_cnt_28d" in full_cols
    assert "is_event_clean" in full_cols and "is_event" not in full_cols
    assert "promo_lead_1" not in full_cols


def test_reusable_es_accepts_exact_match_and_rejects_mismatches() -> None:
    folds = _fake_folds()
    cv_cfg = _fake_cv_cfg()
    params = {
        "loss_function": "RMSE",
        "learning_rate": 0.05,
        "depth": 6,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.5,
    }
    iters = {
        "cv_season": 1200,
        "cv_recent_1": 1500,
        "cv_recent_2": 1800,
        "fold_1": 1900,
        "fold_2": 1400,
    }
    caps = {k: 5000 for k in iters}
    scores = [0.43, 0.40, 0.39, 0.38, 0.41]

    def _make_trial(**override):
        attrs = {
            "zero_truncation_verified": True,
            "variant": "X_full_v2",
            "model_seed": 42,
            "run_signature": "sig123",
            "fit_params": dict(params),
            "best_iterations_per_fold": dict(iters),
            "tree_budgets": dict(caps),
            "fold_scores": list(scores),
        }
        attrs.update(override)
        return SimpleNamespace(
            state=optuna.trial.TrialState.COMPLETE,
            value=float(np.mean(scores)),
            user_attrs=attrs,
        )

    ok = cb._reusable_es(_make_trial(), params, "sig123", folds, cv_cfg, "X_full_v2", 42)
    assert ok is not None and ok[0] == iters and ok[1] == caps

    # Reject wrong seed, variant, signature, cap, truncated iteration, missing fold.
    assert cb._reusable_es(_make_trial(), params, "sig123", folds, cv_cfg, "X_full_v2", 100) is None
    assert cb._reusable_es(_make_trial(), params, "sig123", folds, cv_cfg, "X_base_v2", 42) is None
    assert cb._reusable_es(_make_trial(), params, "other", folds, cv_cfg, "X_full_v2", 42) is None
    assert (
        cb._reusable_es(
            _make_trial(tree_budgets={**caps, "fold_1": 7500}),
            params,
            "sig123",
            folds,
            cv_cfg,
            "X_full_v2",
            42,
        )
        is None
    )
    assert (
        cb._reusable_es(
            _make_trial(best_iterations_per_fold={**iters, "fold_1": 4950}),
            params,
            "sig123",
            folds,
            cv_cfg,
            "X_full_v2",
            42,
        )
        is None
    )
    bad_iters = dict(iters)
    del bad_iters["fold_2"]
    assert (
        cb._reusable_es(
            _make_trial(best_iterations_per_fold=bad_iters),
            params,
            "sig123",
            folds,
            cv_cfg,
            "X_full_v2",
            42,
        )
        is None
    )


def test_replay_stop_on_plateau_ignores_pruned_trials() -> None:
    study = optuna.create_study(direction="minimize")
    # Trial 0: complete 0.4100 (best=0.4100, stale=0)
    t0 = optuna.trial.create_trial(
        params={}, distributions={}, value=0.4100, state=optuna.trial.TrialState.COMPLETE
    )
    # Trial 1: pruned (must NOT affect stale)
    t1 = optuna.trial.create_trial(
        params={}, distributions={}, value=None, state=optuna.trial.TrialState.PRUNED
    )
    # Trial 2: complete 0.4097 (delta=0.0003 < 0.0005 => stale=1)
    t2 = optuna.trial.create_trial(
        params={}, distributions={}, value=0.4097, state=optuna.trial.TrialState.COMPLETE
    )
    study.add_trials([t0, t1, t2])

    plateau = StopOnPlateau(patience=2, min_delta=0.0005)
    assert cb._replay_stop_on_plateau(study, plateau) is False
    assert plateau.best == pytest.approx(0.4100)
    assert plateau.stale == 1

    # One more non-improving COMPLETE trial triggers plateau stop.
    t3 = optuna.trial.create_trial(
        params={}, distributions={}, value=0.4098, state=optuna.trial.TrialState.COMPLETE
    )
    study.add_trial(t3)
    assert cb._replay_stop_on_plateau(study, plateau) is True
    assert plateau.stale == 2


def test_feature_set_selection_dual_occams_razor() -> None:
    def _mk(base_mean, base_std, full_mean, full_std):
        return {
            "seeds": [42, 100, 2026],
            "summary": {
                "X_base_v2": {"cv_5fold_mean_rmsle": base_mean, "cv_5fold_std_rmsle": base_std},
                "X_full_v2": {"cv_5fold_mean_rmsle": full_mean, "cv_5fold_std_rmsle": full_std},
            },
        }

    # Tiny gain (< 0.0005) keeps simpler X_base_v2.
    assert cb._select_m3_feature_set(_mk(0.3965, 0.0002, 0.3963, 0.0002))["selected_feature_set"] == "X_base_v2"
    # Gain >= max(0.0005, base_std, full_std) selects X_full_v2.
    assert cb._select_m3_feature_set(_mk(0.3970, 0.0002, 0.3963, 0.0002))["selected_feature_set"] == "X_full_v2"
    # Gain >= 0.0005 but < max_std keeps X_base_v2.
    assert cb._select_m3_feature_set(_mk(0.3970, 0.0002, 0.3963, 0.0010))["selected_feature_set"] == "X_base_v2"


def test_select_champion_v41_hierarchy_and_ignores_test_score() -> None:
    def _lgb(rmsle, mae, std, test_rmsle=0.10):
        return {
            "milestone": "m3_tuned",
            "cv_5fold_mean_rmsle": rmsle,
            "cv_mean_mae": mae,
            "cv_5fold_std_rmsle": std,
            "test_rmsle": test_rmsle,
        }

    # RMSLE gap >= 0.0005 picks lower RMSLE regardless of test score.
    res = cb._select_champion_v41(
        {"cv_5fold_mean_rmsle": 0.3958, "cv_mean_mae": 60.0, "cv_5fold_std_rmsle": 0.01},
        _lgb(0.3965, 50.0, 0.0001, test_rmsle=0.01),
    )
    assert res["champion_model"] == "catboost"

    # RMSLE gap < 0.0005 tie-breaks on cv_mean_mae.
    res_mae = cb._select_champion_v41(
        {"cv_5fold_mean_rmsle": 0.3963, "cv_mean_mae": 56.0, "cv_5fold_std_rmsle": 0.0001},
        _lgb(0.3965, 55.5, 0.0020),
    )
    assert res_mae["champion_model"] == "lightgbm"

    # RMSLE & MAE tied -> tie-break on lower cv_5fold_std_rmsle.
    res_std = cb._select_champion_v41(
        {"cv_5fold_mean_rmsle": 0.3965, "cv_mean_mae": 55.5, "cv_5fold_std_rmsle": 0.0001},
        _lgb(0.3965, 55.5, 0.0004),
    )
    assert res_std["champion_model"] == "catboost"

    # Exact tie.
    res_tie = cb._select_champion_v41(
        {"cv_5fold_mean_rmsle": 0.3965, "cv_mean_mae": 55.5, "cv_5fold_std_rmsle": 0.0002},
        _lgb(0.3965, 55.5, 0.0002),
    )
    assert res_tie["champion_model"] == "tie"


def test_local_test_trees_uses_three_2017_folds_only() -> None:
    best_iters = {
        "cv_season": 100,
        "cv_recent_1": 100,
        "cv_recent_2": 1200,
        "fold_1": 1350,
        "fold_2": 1000,
    }
    assert compute_local_test_refit_trees(best_iters, ["cv_recent_2", "fold_1", "fold_2"]) == 1184


def test_load_m3_unsupervised_params_strict_no_silent_fallback(tmp_path: Path) -> None:
    cfg = cb.load_config(cb.DEFAULT_CONFIG_PATH)
    with pytest.raises(FileNotFoundError):
        cb._load_m3_unsupervised_params(
            cfg,
            if_tuning_path=tmp_path / "missing_if.json",
            km_tuning_path=None,
            require_t026=True,
        )

    bad = tmp_path / "bad_if.json"
    bad.write_text(
        json.dumps(
            {
                "model_name": "isolation_forest",
                "best_params": {"contamination": 0.99, "max_samples": 256, "n_estimators": 500},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contamination"):
        cb._load_m3_unsupervised_params(
            cfg, if_tuning_path=bad, km_tuning_path=None, require_t026=True
        )


def test_official_budget_guard_rejects_out_of_range(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="40, 50"):
        cb.run_catboost_m3_tuned(
            output_root=tmp_path,
            n_trials=10,
            dry_run=False,
            smoke_test=False,
        )


def test_evaluate_cv_reuses_es_counts_for_full_seed42_and_runs_30_refits(tmp_path: Path) -> None:
    cfg = cb.load_config(cb.DEFAULT_CONFIG_PATH)
    folds = cb.get_cv_folds_v41(cfg)
    params = {
        "loss_function": "RMSE",
        "learning_rate": 0.05,
        "depth": 6,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.5,
    }
    iters = {f["fold_name"]: 1200 + i * 50 for i, f in enumerate(folds)}
    caps = {f["fold_name"]: 5000 for f in folds}
    best_trial = SimpleNamespace(
        number=7,
        state=optuna.trial.TrialState.COMPLETE,
        value=0.40,
        user_attrs={
            "zero_truncation_verified": True,
            "variant": "X_full_v2",
            "model_seed": 42,
            "run_signature": "sig_test",
            "fit_params": dict(params),
            "best_iterations_per_fold": dict(iters),
            "tree_budgets": dict(caps),
            "fold_scores": [0.43, 0.40, 0.39, 0.38, 0.41],
        },
    )

    dummy_base = pd.DataFrame(
        {
            "store_nbr": [1, 1],
            "family": ["AUTOMOTIVE", "AUTOMOTIVE"],
            "date": pd.to_datetime(["2017-07-01", "2017-07-02"]),
            "sales": [10.0, 20.0],
        }
    )
    fold_caches = {
        f["fold_name"]: {
            "fold_name": f["fold_name"],
            "inner_train_idx": np.array([0]),
            "inner_val_idx": np.array([1]),
            "refit_train_idx": np.array([0]),
            "outer_val_idx": np.array([1]),
            "n_refit_after": 1,
            "n_outer_val": 1,
            "cluster": np.array([0, 0]),
            "anomaly": np.array([0.0, 0.0]),
        }
        for f in folds
    }
    paths = cb._resolve_m3_paths(tmp_path)

    es_calls = []
    refit_calls = []

    class _FakeModel:
        def get_param(self, name: str):
            return 5000 if name == "iterations" else None

    def _fake_fit_es(**kwargs):
        es_calls.append(kwargs)
        return _FakeModel(), 1100

    def _fake_refit(**kwargs):
        refit_calls.append(kwargs)
        return _FakeModel()

    def _fake_pred(model, eval_df, split_name, feature_version="v4", variant=None, compact_6col=False):
        df = pd.DataFrame(
            {
                "split_name": [split_name],
                "date": pd.to_datetime(eval_df["date"]).to_numpy(),
                "store_nbr": [1],
                "family": ["AUTOMOTIVE"],
                "y_true": [20.0],
                "y_pred": [19.0],
            }
        )
        return df, 0.39, 1.0

    with (
        patch("src.models.tuning_utils.fit_catboost_no_truncation", side_effect=_fake_fit_es),
        patch("src.models.tuning_utils.is_zero_truncation_verified", return_value=True),
        patch.object(cb, "_make_m3_es_pools", return_value=("tp", "vp", dummy_base)),
        patch.object(cb, "_make_catboost_pool", return_value="rfp"),
        patch.object(cb, "_fit_catboost_refit", side_effect=_fake_refit),
        patch.object(cb, "_predict_and_score", side_effect=_fake_pred),
        patch.object(cb, "_run_catboost_local_test_v41", side_effect=AssertionError("Must not call local_test!")),
    ):
        res = cb._evaluate_catboost_m3_cv(
            base_df=dummy_base,
            fold_caches=fold_caches,
            folds=folds,
            cfg=cfg,
            paths=paths,
            params=params,
            best_trial=best_trial,
            run_signature="sig_test",
            device="gpu",
            smoke_test=False,
        )

    assert len(es_calls) == 25
    assert len(refit_calls) == 30
    assert res["total_es_new_this_session"] == 25
    assert res["total_refits_done_this_session"] == 30
    assert all(
        v.startswith("best_trial_7")
        for v in res["per_seed"]["X_full_v2"]["42"]["es_sources_per_fold"].values()
    )
    assert all(
        v == "fresh_es"
        for v in res["per_seed"]["X_base_v2"]["42"]["es_sources_per_fold"].values()
    )
