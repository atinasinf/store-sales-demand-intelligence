# Tasks: Store Sales ML v4.1 — Tuning, Feature v2 & Handoff

**Input**: Design documents from `specs/001-ml-v41-tuning/` (`spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/ml-pipeline-contracts.md`, `quickstart.md`)  
**Source of Truth**: `dac_ta_chon_sieu_tham_so_v4.1_chot.md`, `DacTa_Va_HuongDan_DuAn_StoreSales-v4.1.docx`, và phân công sở hữu file 1-1 gốc `PhanCong_TienDo_DuAn_StoreSales-v4.xlsx`  
**Timeline**: `24/12/2026 → 04/01/2027` (Mốc 0 khóa `26/12/2026`; Code freeze `02/01/2027`; Nộp bài `04/01/2027`)

---

## Bảng Tổng hợp Phân công 3 Thành viên (TV1 – TV2 – TV3) — Sở hữu file 1-1

| Thành viên | File mã nguồn & tài liệu sở hữu 1-1 (khớp `PhanCong_TienDo_DuAn_StoreSales-v4.xlsx`) | Mã task gốc ánh xạ | Peer Reviewer chính | Nhiệm vụ chính từ `24/12/2026 → 04/01/2027` |
|---|---|---|---|---|
| **TV1** | `config/config.yaml`, `requirements-tuning.txt` *(new)*, `docs/feature_hypotheses.md`, `src/models/validation.py`, `src/models/tuning_utils.py` *(new)*, `tests/test_no_leakage.py`, `src/models/baseline_naive.py`, `src/models/model_lgbm.py`, `src/models/explain_shap.py`, `dashboard/pages/3_DuBao_ML_SafetyStock.py`, báo cáo cuối kỳ (`INT-04`) | `DE-01`, `DA-04`, `DS-01`, `DS-04`, `DS-07`, `DS-10`, `INT-01`, `INT-04` | **TV2** (`DS-01/07/INT-01`), **TV3** (`DA-04/DS-04/10/INT-04`) | Khóa `Python 3.11` & `requirements-tuning.txt`, viết `tuning_utils.py`, nâng cấp `validation.py` (5-fold CV 3 vai trò), Perturbation Test `X_full` & `v2`, `model_lgbm.py` (Mốc 0 → 3, Optuna 60 trials, chọn `X_base`/`X_full` theo CV), `explain_shap.py`, Trang 3 Dashboard, Báo cáo cuối kỳ |
| **TV2** | `src/features/anomaly.py`, `src/features/features_base.py`, `src/models/model_catboost.py`, `src/models/error_analysis.py`, `docs/error_analysis_report.md`, biên bản `INT-02`, bộ Slide (`INT-05`) | `DS-02`, `DS-05a`, `DS-08`, `DS-11`, `INT-02`, `INT-05` | **TV3** (`DS-02/08/INT-02`), **TV1** (`DS-05a/11/INT-05`) | Chốt PR #30 (`DS-11`), nâng cấp `anomaly.py` (fit `inner_train`, `n_estimators=500`), nâng cấp `features_base.py` (`Feature v2` nhân quả, cấm `promo_lead_1`, mask `pre-opening` từng fold Train, `sample_weight`), `model_catboost.py` (Mốc 0 → 3, Optuna 40–50 trials, lưu `.cbm` & `champion_model`), chạy lại Error Analysis Champion cuối, tổng kiểm `QA-01..QA-22`, làm Slide |
| **TV3** | `tests/test_data_quality.py`, `src/features/clustering.py`, `src/features/features_full.py`, `src/models/baseline_ridge.py`, `src/models/train_quantile.py`, `src/models/merge_metrics.py`, `README.md`, biên bản `QA-23`/`INT-06` | `DE-09`, `DS-03`, `DS-05b`, `DS-06`, `DS-09`, `DS-12`, `INT-03`, `INT-06` | **TV1** (`DE-09/DS-03/09/INT-03`), **TV2** (`DS-05b/06/12/INT-06`) | Bổ sung assert `test_data_quality.py`, nâng cấp `clustering.py` (fit `inner_train`, `n_init=100`), sửa rò nội bộ `features_full.py`, nâng cấp `baseline_ridge.py` (lưới `logspace(-2,5,15)`, xử lý `NaN` 2013), `train_quantile.py` (tách Optuna `P10/P50/P90` + `Asymmetric CQR` OOF), viết `merge_metrics.py` (gộp `Mốc 0 → 3`), `README.md`, chốt `QA-23`/`QA-24`, cập nhật Excel & gắn tag release |

> **Cam kết 1-1**: Không có bất kỳ file mã nguồn nào bị giao cho 2 thành viên khác nhau. Riêng `tests/test_no_leakage.py` do **TV1** giữ, `tests/test_data_quality.py` do **TV3** giữ, các module `features_base`/`anomaly` do **TV2** giữ và `features_full`/`clustering` do **TV3** giữ.

---

## Format: `[TaskID] [P?] [Story?] [TVx · Mã gốc] Description with file path`

- **[P]**: Có thể chạy song song (khác file, không phụ thuộc task chưa hoàn tất).
- **[Story]**: `US1` (Mốc 0 `v4` baseline), `US2` (Mốc 1 Protocol & Mốc 2 `Feature v2`), `US3` (Mốc 3 Optuna & `Asymmetric CQR`), `US4` (Hậu phân tích Champion, Dashboard & Bàn giao).

---

## Phase 1: Setup (Shared Infrastructure — Ngày `24/12/2026`)

**Purpose**: Đồng bộ môi trường `Python 3.11`, tách thư viện `optuna`, khóa cấu hình `v4.1` và cập nhật tài liệu giả thuyết đặc trưng.

- [ ] T001 [P] [TV1 · DE-01] Create `requirements-tuning.txt` containing pinned `optuna` (keeping `requirements.txt` untouched for Stage 1) and document `Python 3.11` verification step in `config/config.yaml`
- [ ] T002 [P] [TV1 · DE-01] Update `config/config.yaml` with `v4.1` milestone flags, `5-fold` Expanding CV boundaries (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`, `local_test`), `horizon_days`, and `inner_val_days` per `data-model.md` (`FoldSplitV41.fold_name`, `FoldSplitV41.horizon_days`, `FoldSplitV41.inner_val_days`)
- [ ] T003 [P] [TV1 · DA-04] Append `Feature v2` addendum (`sales_lag_364/365`, holiday bridge flags, `Terremoto Manabi` removal, causal promo features with explicit ban on `promo_lead_1`, and post-error-analysis honesty statement) to `docs/feature_hypotheses.md`
- [ ] T004 [P] [TV3 · DE-09] Add missing data-quality assertions (`silver.oil_clean` no-`bfill`, `gold.dim_date.is_payday_cycle` formula, `transferred=TRUE` exclusion and 3 separated holiday flags) to `tests/test_data_quality.py`

---

## Phase 2: Foundational (Blocking Prerequisites — `24/12 → 26/12/2026`)

**Purpose**: Tạo lõi kiểm định 5-fold tách 3 vai trò và bộ tiện ích `tuning_utils.py` dùng chung trước khi chạy Mốc 1–3.

**⚠️ CRITICAL**: Không bắt đầu `US2` / `US3` trước khi `T005` và `T006` hoàn tất.

- [ ] T005 [TV1 · DS-01] Implement `get_cv_folds_v41(config)` and `get_local_test_split(config)` in `src/models/validation.py` enforcing non-overlapping 1-day gaps per `data-model.md` (`FoldSplitV41.inner_train_end`, `FoldSplitV41.inner_val_start`, `FoldSplitV41.inner_val_end`, `FoldSplitV41.outer_val_start`, `FoldSplitV41.outer_val_end`)
- [ ] T006 [TV1 · DS-07] Create shared utility module `src/models/tuning_utils.py` implementing `StopOnPlateau` (`COMPLETE` trials only), `fit_lgbm_no_truncation` (with `fit_params` deduplication, `random_state`, `sample_weight`, cap `5000→20000`), `fit_catboost_no_truncation`, `report_and_maybe_prune` (`running_mean` cumulative across fixed fold order `0..k`), `calibrate_asymmetric_cqr_log` (accepting positive/negative `q_lo`, `q_hi`), `apply_asymmetric_cqr_log` (`np.sort` non-crossing), and `save_tuning_artifact` matching `data-model.md` (`TuningStudyArtifact.best_params`, `TuningStudyArtifact.zero_truncation_verified`, `QuantileCQRArtifact.q_lo`, `QuantileCQRArtifact.q_hi`)

**Checkpoint**: Nền tảng kiểm định & tiện ích dùng chung sẵn sàng cho Mốc 1–3; song song chốt Mốc 0 (`US1`) bên dưới.

---

## Phase 3: User Story 1 — Khóa an toàn Mốc 0 (`v4` gốc) (Priority: P1) 🎯 MVP — `24/12 → 26/12/2026`

**Goal**: Chốt đủ 100% mã nguồn, artifact và kiểm thử của bản `v4` gốc trước khi chuyển sang nâng cấp `v4.1`.

**Independent Test**: Chạy `pytest tests/ -v` pass toàn bộ (gồm Perturbation Test `X_base` & `X_full`), xác nhận đủ 6 artifact nền + `data/artifacts/metrics.json` và mở Trang 3 Dashboard không lỗi `ValueError`.

- [ ] T007 [P] [US1] [TV1 · DS-10] Clean `.gitignore` leftover lines, review `wf_holiday` flag overlap in `src/models/explain_shap.py`, verify SHAP outputs (`docs/figures/shap_*.png`, `data/artifacts/shap_summary.json`), and commit/open PR for `DS-10`
- [ ] T008 [P] [US1] [TV2 · DS-11] Review feedback and merge open PR #30 (`tv2-gd3`: `src/models/error_analysis.py`, `docs/error_analysis_report.md`, `docs/figures/error_*.png`) into `main`
- [ ] T009 [P] [US1] [TV1 · DS-01] Add full Perturbation Test for `build_full_features` (`X_full` bit-for-bit invariance under Val/Test sales corruption) in `tests/test_no_leakage.py`
- [ ] T010 [P] [US1] [TV1 · DS-04] Run and verify Mốc 0 baseline artifacts `data/artifacts/predictions/seasonal_naive.parquet` and `data/artifacts/metrics/seasonal_naive.json` from `src/models/baseline_naive.py` on `Python 3.11` matching `data-model.md` (`PredictionArtifact.split_name`, `PredictionArtifact.y_pred`)
- [ ] T011 [P] [US1] [TV3 · DS-06] Run and verify Mốc 0 artifacts `data/artifacts/predictions/ridge.parquet` and `data/artifacts/metrics/ridge.json` from `src/models/baseline_ridge.py` on `Python 3.11` matching `data-model.md` (`PredictionArtifact.y_true`, `PredictionArtifact.y_pred`)
- [ ] T012 [P] [US1] [TV3 · DS-09] Run and verify Mốc 0 `data/artifacts/quantile_predictions.parquet` and `data/artifacts/metrics/quantile.json` from `src/models/train_quantile.py` and `store_clusters_per_fold.parquet` from `src/features/clustering.py` on `Python 3.11`
- [ ] T013 [US1] [TV1 · DS-07] Run and verify Mốc 0 `data/artifacts/predictions/lightgbm.parquet`, `data/artifacts/metrics/lightgbm.json`, and `data/artifacts/models/lightgbm_models.joblib` from `src/models/model_lgbm.py` on `Python 3.11` (depends on T009, T010)
- [ ] T014 [P] [US1] [TV2 · DS-08] Run and verify Mốc 0 `data/artifacts/predictions/catboost.parquet` and `data/artifacts/metrics/catboost.json` from `src/models/model_catboost.py` on `Python 3.11`
- [ ] T015 [US1] [TV3 · DS-12] Implement `src/models/merge_metrics.py` aggregating the 5 JSON files in `data/artifacts/metrics/*.json` into `data/artifacts/metrics.json` matching `data-model.md` (`MetricsSummary.champion_model`, `MetricsSummary.models`, `MetricsSummary.ablation_multiseed`, `MetricsSummary.quantile`, `MetricsSummary.milestone_comparison`) (depends on T010, T011, T012, T013, T014)
- [ ] T016 [US1] [TV1 · INT-01] Verify `dashboard/pages/3_DuBao_ML_SafetyStock.py` loads Mốc 0 `data/artifacts/metrics.json` without `ValueError` and run full `pytest tests/ -v` (depends on T004, T009, T015)

**Checkpoint (`26/12/2026`)**: Nhóm nắm chắc **Mốc 0 (`v4` gốc)** sạch lỗi, đủ artifact, `pytest` xanh 100%.

---

## Phase 4: User Story 2 — Giao thức CV mới (`Mốc 1`) & `Feature v2` nhân quả (`Mốc 2`) (Priority: P2) — `27/12 → 28/12/2026`

**Goal**: Vá dứt điểm rò rỉ nội bộ `features_full.py`, sửa early stopping/Refit (`Mốc 1`), rồi thêm `Feature v2` nhân quả (`Mốc 2`, tham số mặc định) để đo tách bạch tác động từng bước.

**Independent Test**: `pytest tests/test_no_leakage.py -v` pass cho `X_base`, `X_full`, `X_base_v2`, `X_full_v2`; xác nhận `0` cột `promo_lead_1`; `outer_val` và `local_test` giữ nguyên `28.512` dòng; `zero_truncation_verified = true` ở Mốc 1 & Mốc 2.

- [ ] T017 [P] [US2] [TV2 · DS-02] Update `src/features/anomaly.py` with `build_anomaly_feature_for_cutoff(..., fit_end_date, n_estimators=500, max_samples=256)` fitting `IsolationForest` strictly on `df["date"] <= fit_end_date` (`inner_train`) per `contracts/ml-pipeline-contracts.md`
- [ ] T018 [P] [US2] [TV3 · DS-03] Update `src/features/clustering.py` with `fit_store_clusters_for_cutoff(..., fit_end_date, n_init=100)` fitting `StandardScaler` and `KMeans` strictly on `df["date"] <= fit_end_date` (`inner_train`) and returning Ward ARI stability metadata
- [ ] T019 [US2] [TV3 · DS-05b] Refactor `src/features/features_full.py` to accept `fit_end_date` and `feature_version`, forwarding `fit_end_date` to both `anomaly.py` and `clustering.py` (fixing internal `inner_val` leakage) (depends on T017, T018)
- [ ] T020 [US2] [TV1 · DS-07] Implement **Mốc 1** run mode (`milestone="m1_protocol"`, `feature_version="v4"`) in `src/models/model_lgbm.py` using `get_cv_folds_v41`, `fit_lgbm_no_truncation`, and exact per-fold Refit (`inner_val` of own fold for CV folds; `ceil(mean(cv_recent_2, fold_1, fold_2))` for `local_test`) saving `data/artifacts/tuning/lightgbm_m1_protocol.json` (depends on T005, T006, T019)
- [ ] T021 [P] [US2] [TV2 · DS-08] Implement **Mốc 1** run mode (`milestone="m1_protocol"`, `feature_version="v4"`) in `src/models/model_catboost.py` using `fit_catboost_no_truncation` and exact per-fold Refit saving `data/artifacts/tuning/catboost_m1_protocol.json` (depends on T005, T006, T019)
- [ ] T022 [US2] [TV2 · DS-05a] Implement `feature_version="v2"` and `build_train_filter_and_weights` in `src/features/features_base.py` covering every constrained field in `data-model.md` (`FeatureMatrixV2.feature_version`, `FeatureMatrixV2.sales_lag_364`, `FeatureMatrixV2.sales_lag_365`, `FeatureMatrixV2.sales_lag_364_roll_mean_14`, `FeatureMatrixV2.day_of_year`, `FeatureMatrixV2.is_day_before_holiday`, `FeatureMatrixV2.is_day_after_holiday`, `FeatureMatrixV2.is_holiday_weekend`, `FeatureMatrixV2.is_event_clean`, `FeatureMatrixV2.promo_roll_mean_7`, `FeatureMatrixV2.promo_roll_mean_28`, `FeatureMatrixV2.promo_ratio_28d`, `FeatureMatrixV2.promo_lag_1`, `FeatureMatrixV2.promo_lag_7`, `FeatureMatrixV2.first_positive_sale_date`, `FeatureMatrixV2.sample_weight`); keep stores with 0 positive sales in fold Train; NEVER filter Val/Test; explicitly prohibit `promo_lead_1`
- [ ] T023 [US2] [TV1 · DS-01] Extend `tests/test_no_leakage.py` with Perturbation Tests for `X_base_v2` and `X_full_v2`, assert `promo_lead_1` absent, assert `first_positive_sale_date` computed on Train only and keeps Store 52 in `cv_season`, and assert `outer_val`/`local_test` row count equals `28.512` (depends on T019, T022)
- [ ] T024 [US2] [TV1 · DS-07] Run **Mốc 2** (`milestone="m2_feature_v2"`, default params, comparing with and without `sample_weight` downweighting `2013-01-01..2014-03-31`) in `src/models/model_lgbm.py` and record CV metrics at `data/artifacts/tuning/lightgbm_m2_feature_v2.json` (depends on T020, T022, T023)
- [ ] T025 [P] [US2] [TV2 · DS-08] Run **Mốc 2** (`milestone="m2_feature_v2"`, default params) in `src/models/model_catboost.py` and record CV metrics at `data/artifacts/tuning/catboost_m2_feature_v2.json` (depends on T021, T022, T023)

**Checkpoint (`28/12/2026`)**: Có bằng chứng định lượng tách bạch `Mốc 0 → Mốc 1 → Mốc 2`; `0` leakage trên `Feature v2`.

---

## Phase 5: User Story 3 — Full `Optuna TPE`, `Asymmetric CQR` & Ablation 3 seeds (`Mốc 3`) (Priority: P3) — `29/12 → 31/12/2026`

**Goal**: Chạy tối ưu siêu tham số khoa học cho cả 7 mô hình, chốt `X_base` vs `X_full` và Champion khách quan, và sửa triệt để độ phủ `Quantile` bằng `Asymmetric CQR` out-of-fold.

**Independent Test**: Toàn bộ tệp `data/artifacts/tuning/*_best_params.json` đạt `zero_truncation_verified = true`; Quantile đạt `0%` crossing và báo cáo đủ `below_p10_pct`, `above_p90_pct`, `coverage_pct`.

- [ ] T026 [P] [US3] [TV2 · DS-02] Run Isolation Forest sensitivity check (`contamination ∈ {0.005, 0.01, 0.02, 0.03}`, `n_estimators=500`, `max_samples ∈ {256, 512}`) in `src/features/anomaly.py` and log results to `data/artifacts/tuning/isolation_forest_best_params.json` (`TuningStudyArtifact.model_name`, `TuningStudyArtifact.best_params`) (depends on T017)
- [ ] T027 [P] [US3] [TV3 · DS-03] Run K-Means stability & `Silhouette` check (`K ∈ {3, 4, 5, 6}`, `n_init=100`, Ward ARI & cross-fold ARI) in `src/features/clustering.py` and log to `data/artifacts/tuning/kmeans_best_params.json` (`TuningStudyArtifact.model_name`, `TuningStudyArtifact.best_params`) (depends on T018)
- [ ] T028 [P] [US3] [TV3 · DS-06] Upgrade `src/models/baseline_ridge.py` to log-scale grid `np.logspace(-2, 5, 15)` (check non-boundary `best_alpha`), keep Ridge on `X_base` (no `sales_lag_364`) OR filter Train from `2014-01-01` for `v2`, and save `data/artifacts/tuning/ridge_best_params.json`, `predictions/ridge.parquet`, `metrics/ridge.json` (depends on T005, T022)
- [ ] T029 [P] [US3] [TV1 · DS-07] Run LightGBM Optuna TPE (`60` trials, `TPESampler(seed=42, multivariate=True)`, `MedianPruner` with `report_and_maybe_prune`, `StopOnPlateau(COMPLETE only, patience=15, min_delta=0.0005)`), 3-seed Ablation `[42, 100, 2026]` (`X_base` vs `X_full`), select feature set by `CV Mean RMSLE` (DO NOT hardcode `X_full`), Refit 100% Train, evaluate `local_test` once, and save `data/artifacts/tuning/lightgbm_best_params.json`, `predictions/lightgbm.parquet`, `metrics/lightgbm.json`, `models/lightgbm_models.joblib` per `data-model.md` (`TuningStudyArtifact.seed`, `TuningStudyArtifact.best_iterations_per_fold`, `TuningStudyArtifact.refit_n_estimators`, `TuningStudyArtifact.cv_mean_rmsle`, `TuningStudyArtifact.cv_std_rmsle`, `TuningStudyArtifact.param_importances`, `TuningStudyArtifact.zero_truncation_verified`) (depends on T024, T026, T027)
- [ ] T030 [P] [US3] [TV2 · DS-08] Run CatBoost Optuna TPE (`40–50` trials, `TPESampler(seed=42)`, `MedianPruner` with `report_and_maybe_prune`, `StopOnPlateau(patience=12, min_delta=0.0005)`), 3-seed check `[42, 100, 2026]`, Refit 100% Train, evaluate `local_test` once, persist `.cbm` model if Champion, write `champion_model` key into `metrics/catboost.json`, and save `data/artifacts/tuning/catboost_best_params.json`, `predictions/catboost.parquet` (depends on T025, T026, T027)
- [ ] T031 [P] [US3] [TV3 · DS-09] Upgrade `src/models/train_quantile.py` to run separate Optuna TPE studies for `P10`, `P50`, `P90` (`35` trials each, `min_child_samples ∈ [50, 400]` for tails), Refit 100% Train, compute **Asymmetric CQR** `(q_lo, q_hi)` on **out-of-fold** predictions (and compare optional Group-wise per-family Top 10), apply `apply_asymmetric_cqr_log` (`np.sort` non-crossing), and save `data/artifacts/quantile_predictions.parquet`, `data/artifacts/metrics/quantile.json`, and `data/artifacts/tuning/quantile_{p10,p50,p90}_best_params.json` per `data-model.md` (`QuantileCQRArtifact.p10`, `QuantileCQRArtifact.p50`, `QuantileCQRArtifact.p90`, `QuantileCQRArtifact.q_lo`, `QuantileCQRArtifact.q_hi`, `QuantileCQRArtifact.below_p10_pct`, `QuantileCQRArtifact.above_p90_pct`, `QuantileCQRArtifact.coverage_pct`) (depends on T006, T022)

**Checkpoint (`31/12/2026`)**: Đủ kết quả `Mốc 0 → 1 → 2 → 3`, chọn Champion & `selected_feature_set` khách quan.

---

## Phase 6: User Story 4 — Hậu phân tích Champion, Gộp metrics & Tích hợp Dashboard (Priority: P4) — `01/01 → 02/01/2027`

**Goal**: Chạy lại hậu phân tích trên Champion cuối cùng, gộp `metrics.json` tổng hợp và nối số thật vào Trang 3 Dashboard trước khi đóng băng code cuối ngày `02/01/2027`.

**Independent Test**: `pytest tests/ -v` pass 100%, Dashboard 3 trang chạy mượt với số thật `Mốc 3` (hiển thị đúng `Asymmetric CQR`, `Champion` và bảng `Mốc 0 → 3`).

- [ ] T032 [P] [US4] [TV1 · DS-10] Re-run `src/models/explain_shap.py` on the final selected Champion model (`lightgbm` or `catboost` + selected feature set) and regenerate `docs/figures/shap_*.png` and `data/artifacts/shap_summary.json` (depends on T029, T030)
- [ ] T033 [P] [US4] [TV2 · DS-11] Re-run `src/models/error_analysis.py` on final `predictions/<champion>.parquet` and update `docs/error_analysis_report.md` and `docs/figures/error_*.png` quantifying improvements on `SCHOOL AND OFFICE SUPPLIES`, holiday weekend `12–13/08`, and `CLEANING` (depends on T029, T030)
- [ ] T034 [US4] [TV3 · DS-12] Update and run `src/models/merge_metrics.py` producing final `data/artifacts/metrics.json` with `milestone_comparison` (`Mốc 0 → 1 → 2 → 3`) and `selected_feature_set` per `data-model.md` (`MetricsSummary.champion_model`, `MetricsSummary.selected_feature_set`, `MetricsSummary.milestone_comparison`) (depends on T028, T029, T030, T031, T032, T033)
- [ ] T035 [US4] [TV1 · INT-01] Integrate final `metrics.json` and `Asymmetric CQR` tail metrics (`below_p10_pct`, `above_p90_pct`, `coverage_pct`) into `dashboard/pages/3_DuBao_ML_SafetyStock.py`, verify `< 2s` load, and capture crisp screenshots for README/Slide (depends on T034)

**Checkpoint (`02/01/2027` tối — CODE FREEZE)**: Đóng băng toàn bộ mã nguồn và artifact; 2 ngày cuối chỉ viết/QA/phản biện.

---

## Phase 7: Polish, Báo cáo, Slide, QA Độc lập & Release — `03/01 → 04/01/2027`

**Purpose**: Hoàn thiện bàn giao chuẩn học thuật & CV, kiểm chứng độc lập `QA-01..QA-24`, đồng bộ số liệu 5 nguồn và gắn tag release.

- [ ] T036 [P] [TV2 · INT-02] Execute independent technical audit (`QA-01..QA-22`) from clean clone on `Python 3.11` running `quickstart.md` validation and `pytest tests/ -v`, logging results in `docs/qa_report_int02.md`
- [ ] T037 [P] [TV3 · INT-03] Write portfolio-grade `README.md` (architecture, Star Schema, `Mốc 0 → 3` results table, honest post-error-analysis note, Dashboard screenshots, run commands for `requirements.txt` & `requirements-tuning.txt`, Stage 2 roadmap)
- [ ] T038 [P] [TV1 · INT-04] Complete final academic report (theory, 5-fold CV 3-role design, `Mốc 0 → 3`, 3-seed Ablation, SHAP, Error Analysis, `Asymmetric CQR`, explicit honest caveats: `cv_season`, 2013 `0%` promo, oil trend, *"ngày đầu có bán dương"*) in `docs/final_report.md` (exported to Word/PDF)
- [ ] T039 [P] [TV2 · INT-05] Build 12–15 concise presentation slides covering DE → DA → ML `Mốc 0 → 3` → SHAP & Error → `Asymmetric CQR` → Dashboard demo → Stage 2, splitting speaking time evenly across TV1/TV2/TV3 (`docs/slides_outline.md` + slide deck)
- [ ] T040 [TV3 · INT-06] Morning `04/01/2027`: sign off `QA-23` cross-checking 100% numeric consistency across `metrics.json`, Dashboard, Report, Slides, and `README.md`; Afternoon `04/01/2027`: rehearse 10 defense questions (`QA-24`), update `PhanCong_TienDo_DuAn_StoreSales-v4.xlsx`, and push final release tag `v1.0-chang1` (`docs/qa23_reconciliation_and_release.md`) (depends on T035, T036, T037, T038, T039)

---

## Dependencies & Execution Order

- **Phase 1 (Setup)** → chạy song song ngay `24/12` (`T001..T004`).
- **Phase 2 (Foundational)** → `T005`, `T006` (TV1) chặn `US2`/`US3`, nhưng KHÔNG chặn công việc chốt Mốc 0 (`T007..T015`).
- **Phase 3 (`US1` — Mốc 0 MVP)** → khóa xong tối `26/12/2026` (`T016`).
- **Phase 4 (`US2` — Mốc 1 & 2)** → bắt đầu `27/12`: `T017` (TV2) & `T018` (TV3) song song → `T019` (TV3) → `T020` (TV1) & `T021` (TV2) song song; song song `T022` (TV2) → `T023` (TV1) → `T024` (TV1) & `T025` (TV2).
- **Phase 5 (`US3` — Mốc 3)** → `T026..T031` chạy **song song tối đa** trên 3 máy (`29/12 → 31/12`).
- **Phase 6 (`US4` — Hậu phân tích & UI)** → `T032` (TV1) & `T033` (TV2) song song → `T034` (TV3) → `T035` (TV1). **Code freeze tối `02/01/2027`.**
- **Phase 7 (Polish & Release)** → `T036..T039` song song `03/01` → `T040` chốt nộp `04/01/2027`.

## Parallel Team Strategy (TV1 / TV2 / TV3)

```text
24–26/12 (Mốc 0 + Foundation):
  TV1: T001, T002, T003 -> T005, T006 -> T007, T009, T010, T013, T016
  TV2: T008 (merge PR #30), T014 (CatBoost Mốc 0)
  TV3: T004, T011 (Ridge Mốc 0), T012 (Quantile/Cluster Mốc 0) -> T015 (merge_metrics Mốc 0)

27–28/12 (Mốc 1 & Mốc 2):
  TV1: T020 (LGBM Mốc 1) -> T023 (Perturbation Test v2) -> T024 (LGBM Mốc 2)
  TV2: T017 (IF inner_train) -> T021 (CB Mốc 1) & T022 (Feature v2) -> T025 (CB Mốc 2)
  TV3: T018 (K-Means inner_train) -> T019 (features_full fix)

29–31/12 (Mốc 3 Optuna + Asymmetric CQR):
  TV1: T029 (LGBM Optuna 60 trials + 3 seeds + Ablation)
  TV2: T026 (IF sensitivity) + T030 (CatBoost Optuna 40–50 trials + 3 seeds)
  TV3: T027 (K-Means n_init=100) + T028 (Ridge logspace) + T031 (Quantile P10/P50/P90 + Asymmetric CQR)

01–02/01 (Hậu phân tích + Code Freeze):
  TV1: T032 (SHAP) -> T035 (Dashboard Trang 3)
  TV2: T033 (Error Analysis)
  TV3: T034 (merge_metrics final)

03–04/01 (Báo cáo, Slide, QA & Nộp bài):
  TV1: T038 (Báo cáo)
  TV2: T036 (INT-02 QA-01..22) + T039 (Slide)
  TV3: T037 (README) -> T040 (QA-23/24 & Release tag v1.0-chang1)
```

## Implementation Strategy

- **MVP First (`US1` — Mốc 0)**: Chốt sạch bản `v4` gốc vào `26/12/2026` để triệt tiêu hoàn toàn rủi ro trễ hạn nộp.
- **Incremental Delivery (`US2 → US3 → US4`)**: Mỗi mốc lưu riêng tag `milestone` trong `data/artifacts/tuning/` và tổng hợp thành `milestone_comparison` (`Mốc 0 → 1 → 2 → 3`), giúp hội đồng thấy rõ đóng góp định lượng của từng cải tiến.
