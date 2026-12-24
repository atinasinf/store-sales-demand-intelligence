# Data Model & Constrained Entities — ML v4.1 (`001-ml-v41-tuning`)

Đây là nguồn chân lý chuẩn cho các ràng buộc trường dữ liệu (`Entity.field`) được trích dẫn trực tiếp trong `tasks.md`.

---

## 1. `FoldSplitV41`
Mô tả 1 fold trong chiến lược **5-Fold Expanding Window CV** (`src/models/validation.py`, `config/config.yaml`).

| Field | Type / Constraint | Rule |
|---|---|---|
| `fold_name` | `enum("cv_season", "cv_recent_1", "cv_recent_2", "fold_1", "fold_2", "local_test")` | Thứ tự cố định `0..4` cho CV; `local_test` khóa cuối |
| `inner_train_end` | `DATE` | Ngày cuối của `inner_train`; `inner_train_end < inner_val_start` (hở đúng `1` ngày) |
| `inner_val_start` | `DATE` | Ngày bắt đầu `inner_val` (`inner_val_days = 32` cho mọi CV fold) |
| `inner_val_end` | `DATE` | Ngày cuối `inner_val`; `inner_val_end < outer_val_start` (hở đúng `1` ngày) |
| `outer_val_start` | `DATE` | Ngày bắt đầu `outer_val` (`horizon_days = 16`) |
| `outer_val_end` | `DATE` | Ngày cuối `outer_val` (`28.512` dòng đầy đủ; `8.640` dòng cho Top 10) |
| `horizon_days` | `INT = 16` | Khóa cứng khớp `test.csv` Kaggle |
| `inner_val_days` | `INT = 32` | Khóa chuẩn `v4.1` cho `early_stopping(100)` |

---

## 2. `FeatureMatrixV2`
Ma trận đặc trưng `X_base_v2` / `X_full_v2` (`src/features/features_base.py`, `src/features/features_full.py`).

| Field | Type / Constraint | Rule |
|---|---|---|
| `feature_version` | `enum("v4", "v2")` | `"v4"` cho Mốc 0 & Mốc 1; `"v2"` cho Mốc 2 & Mốc 3 |
| `sales_lag_364` | `DOUBLE`, nullable (năm 2013) | `sales.shift(364)` trong `(store_nbr, family)`; `364 >= 16` |
| `sales_lag_365` | `DOUBLE`, nullable (năm 2013) | `sales.shift(365)` trong `(store_nbr, family)` |
| `sales_lag_364_roll_mean_14` | `DOUBLE`, nullable (năm 2013) | `rolling(14, min_periods=1).mean()` trên `sales.shift(364)` |
| `day_of_year` | `INT [1..366]` | Trích xuất trực tiếp từ `date` |
| `is_day_before_holiday` | `INT {0, 1}` | Bật khi ngày `d+1` là `is_holiday_off = 1` của cùng cửa hàng (lịch lễ biết trước) |
| `is_day_after_holiday` | `INT {0, 1}` | Bật khi ngày `d-1` là `is_holiday_off = 1` của cùng cửa hàng |
| `is_holiday_weekend` | `INT {0, 1}` | Bật cho Thứ Bảy/Chủ Nhật liền sau Thứ Sáu nghỉ lễ hoặc liền trước Thứ Hai nghỉ lễ |
| `is_event_clean` | `INT {0, 1}` | Từ `is_event`, đã loại 31 ngày động đất `Terremoto Manabi` (`2016-04-16..2016-05-16`) |
| `promo_roll_mean_7` | `DOUBLE >= 0` | `rolling(7, min_periods=1).mean()` trên `onpromotion` nhân quả đến ngày `d` |
| `promo_roll_mean_28` | `DOUBLE >= 0` | `rolling(28, min_periods=1).mean()` trên `onpromotion` nhân quả đến ngày `d` |
| `promo_ratio_28d` | `DOUBLE >= 0` | `onpromotion / (promo_roll_mean_28 + 1e-6)` |
| `promo_lag_1` | `DOUBLE >= 0` | `onpromotion.shift(1)` trong `(store_nbr, family)` (cấm `promo_lead_1`) |
| `promo_lag_7` | `DOUBLE >= 0` | `onpromotion.shift(7)` trong `(store_nbr, family)` |
| `first_positive_sale_date` | `DATE`, nullable | Tính **CHỈ** trong Train của từng fold; nếu NULL (cửa hàng 0 bán dương trong fold) → giữ lại 100% dòng của cửa hàng |
| `sample_weight` | `DOUBLE > 0` | Trọng số huấn luyện (mặc định `1.0`; thử nghiệm giảm trọng số `2013-01-01..2014-03-31` ở Mốc 2) |

---

## 3. `TuningStudyArtifact`
Tệp `data/artifacts/tuning/<model>_best_params.json` (`src/models/tuning_utils.py` và các script model).

| Field | Type / Constraint | Rule |
|---|---|---|
| `model_name` | `enum("isolation_forest", "kmeans", "ridge", "lightgbm", "catboost", "quantile_p10", "quantile_p50", "quantile_p90")` | Định danh duy nhất |
| `milestone` | `enum("m0_v4", "m1_protocol", "m2_feature_v2", "m3_tuned")` | Phải tách riêng từng mốc, không ghi đè |
| `seed` | `INT = 42` | Cố định seed của Optuna sampler |
| `best_params` | `OBJECT` | Bộ siêu tham số tốt nhất (không chứa `n_estimators` trùng lặp với `fit_lgbm_no_truncation`) |
| `best_iterations_per_fold` | `MAP[fold_name -> INT]` | Số cây tối ưu của `inner_val` từng fold |
| `refit_n_estimators` | `INT > 0` | Fold CV dùng `inner_val` chính fold đó; `local_test` dùng `ceil(mean(cv_recent_2, fold_1, fold_2))` |
| `cv_mean_rmsle` | `DOUBLE >= 0` | Trung bình trên 5 `outer_val` (hoặc `cv_mean_pinball` cho Quantile) |
| `cv_std_rmsle` | `DOUBLE >= 0` | Độ lệch chuẩn giữa các fold / seeds |
| `param_importances` | `MAP[param -> DOUBLE]` | Từ `optuna.importance.get_param_importances` (nếu áp dụng) |
| `zero_truncation_verified` | `BOOL = true` | Bắt buộc `best_iteration < n_estimators - 100` ở 100% fold |

---

## 4. `PredictionArtifact`
Tệp `data/artifacts/predictions/<model>.parquet` (4 model điểm: `seasonal_naive`, `ridge`, `lightgbm`, `catboost`).

| Field | Type / Constraint | Rule |
|---|---|---|
| `split_name` | `enum("fold_1", "fold_2", "local_test")` | Khóa chuẩn hợp đồng Dashboard Trang 3 |
| `date` | `DATE` | Đủ 16 ngày/khối |
| `store_nbr` | `INT [1..54]` | Đủ 54 cửa hàng |
| `family` | `STR` | Đủ 33 ngành hàng |
| `y_true` | `DOUBLE >= 0` | Khớp 100% `ml_base_dataset.parquet` |
| `y_pred` | `DOUBLE >= 0`, not NaN | Chuyển ngược `clip(expm1(z), 0, None)` |

---

## 5. `QuantileCQRArtifact`
Tệp `data/artifacts/quantile_predictions.parquet` & `data/artifacts/metrics/quantile.json` (`src/models/train_quantile.py`).

| Field | Type / Constraint | Rule |
|---|---|---|
| `split_name` | `enum("fold_1", "fold_2", "local_test")` | Đủ 3 khối |
| `date`, `store_nbr`, `family` | `DATE, INT, STR` | Lọc đúng Top 10 trong `config/core_families.json` (`8.640` dòng/khối) |
| `y_true`, `p10`, `p50`, `p90` | `DOUBLE >= 0`, not NaN | Bắt buộc `0 <= p10 <= p50 <= p90` (`0%` crossing sau `np.sort`) |
| `q_lo`, `q_hi` | `DOUBLE` (âm hoặc dương) | Tính trên dự báo **out-of-fold** thang `log1p`, không dùng `local_test` |
| `below_p10_pct`, `above_p90_pct` | `DOUBLE [0..100]` | Mục tiêu ~`10%` mỗi đuôi |
| `coverage_pct` | `DOUBLE [0..100]` | Tỷ lệ `p10 <= y_true <= p90`, mục tiêu ~`80%` |

---

## 6. `MetricsSummary`
Tệp `data/artifacts/metrics.json` (`src/models/merge_metrics.py`, đọc bởi `dashboard/pages/3_DuBao_ML_SafetyStock.py`).

| Field | Type / Constraint | Rule |
|---|---|---|
| `champion_model` | `enum("lightgbm", "catboost")` | Chọn theo `CV Mean RMSLE` thấp nhất (tie-break: `MAE` & `std` 3 seeds) |
| `selected_feature_set` | `enum("X_base", "X_full", "X_base_v2", "X_full_v2")` | Chọn theo kết quả Ablation trên CV, **không hardcode `X_full`** |
| `models` | `MAP[model_name -> OBJECT]` | Đủ 4 model (`seasonal_naive`, `ridge`, `lightgbm`, `catboost`) |
| `ablation_multiseed` | `OBJECT` | Chứa `base_mean`, `base_std`, `full_mean`, `full_std`, `seeds = [42, 100, 2026]` |
| `quantile` | `OBJECT` | Pinball P10/P50/P90, `empirical_coverage_pct`, `below_p10_pct`, `above_p90_pct`, `q_lo`, `q_hi` |
| `milestone_comparison` | `LIST[OBJECT]` | Bảng định lượng `Mốc 0 → Mốc 1 → Mốc 2 → Mốc 3` phục vụ Báo cáo/Slide/Dashboard |
