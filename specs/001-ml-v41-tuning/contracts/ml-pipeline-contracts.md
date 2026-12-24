# Interface Contracts — ML v4.1 Pipeline (TV1 ↔ TV2 ↔ TV3)

Mỗi interface dưới đây khóa cứng tên hàm, tham số chống rò rỉ và schema bàn giao giữa **TV1, TV2, TV3** để 3 thành viên code song song **0 xung đột Git**.

---

## 1. TV1 cung cấp → TV2 & TV3 tiêu thụ

### `src/models/validation.py`
```python
get_cv_folds_v41(config: dict) -> list[dict]
# Trả về đúng 5 fold CV theo thứ tự cố định 0..4:
#   cv_season, cv_recent_1, cv_recent_2, fold_1, fold_2
# Mỗi dict gồm: fold_name, inner_train_end, inner_val_start, inner_val_end (32d),
#               outer_val_start, outer_val_end (16d).

get_local_test_split(config: dict) -> dict
# train_end = 2017-07-30, test_start = 2017-07-31, test_end = 2017-08-15 (16d).
```

### `src/models/tuning_utils.py`
```python
class StopOnPlateau:
    def __init__(self, patience: int = 15, min_delta: float = 0.0005): ...
    def __call__(self, study, trial) -> None: ...  # Chỉ đếm TrialState.COMPLETE

def fit_lgbm_no_truncation(
    params, X_inner_tr, y_inner_tr_log, X_inner_va, y_inner_va_log,
    sample_weight_tr=None, init_trees=5000, max_trees_cap=20000,
    early_stop=100, random_state=42,
) -> tuple[model, int]: ...  # Tự lọc trùng key fit_params

def fit_catboost_no_truncation(
    params, train_pool, eval_pool,
    init_trees=5000, max_trees_cap=20000, early_stop=100, random_seed=42,
) -> tuple[model, int]: ...

def report_and_maybe_prune(trial, fold_scores: list[float], fold_idx: int) -> float: ...
# Báo cáo running_mean tích lũy 0..k và raise optuna.TrialPruned() nếu cần

def calibrate_asymmetric_cqr_log(
    y_true_oof, p10_oof, p90_oof, alpha_low=0.10, alpha_high=0.10,
) -> tuple[float, float]: ...  # Trả về (q_lo, q_hi); âm hoặc dương đều hợp lệ

def apply_asymmetric_cqr_log(
    p10_raw, p50_raw, p90_raw, q_lo: float, q_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...  # Đã np.sort 0 <= P10 <= P50 <= P90

def save_tuning_artifact(path, payload: dict) -> None: ...
# Ghi data/artifacts/tuning/<model>_best_params.json khớp TuningStudyArtifact
```

---

## 2. TV2 cung cấp → TV3 & TV1 tiêu thụ

### `src/features/anomaly.py`
```python
build_anomaly_feature_for_cutoff(
    df: pd.DataFrame, fit_end_date, horizon: int = 16, window: int = 28,
    contamination: float = 0.01, n_estimators: int = 500, max_samples=256,
    random_state: int = 42,
) -> pd.DataFrame
# BẮT BUỘC fit IsolationForest CHỈ trên df[df["date"] <= fit_end_date] (tức inner_train_end).
# Trả về ['store_nbr', 'date', 'anomaly_cnt_28d'] với 0 NaN trên inner_val/outer_val/test.
```

### `src/features/features_base.py`
```python
build_base_features(
    df: pd.DataFrame, config: dict, feature_version: str = "v4",
) -> pd.DataFrame
# feature_version == "v4": giữ nguyên 28 cột gốc (Mốc 0 & Mốc 1).
# feature_version == "v2": thêm sales_lag_364/365, sales_lag_364_roll_mean_14, day_of_year,
#   is_day_before_holiday, is_day_after_holiday, is_holiday_weekend, is_event_clean (loại Manabi),
#   promo_roll_mean_7, promo_roll_mean_28, promo_ratio_28d, promo_lag_1, promo_lag_7 (CẤM promo_lead_1).

build_train_filter_and_weights(
    train_df: pd.DataFrame, filter_pre_opening: bool = True,
    use_time_decay: bool = False, early_weight: float = 0.4,
) -> tuple[pd.Series, np.ndarray]
# Tính first_positive_sale_date CHỈ trong train_df của từng fold.
# Giữ nguyên 100% dòng cho cửa hàng có 0 ngày bán dương trong train_df.
# KHÔNG ĐƯỢC GỌI trên inner_val, outer_val hay local_test!
```

---

## 3. TV3 cung cấp → TV1 & TV2 tiêu thụ

### `src/features/clustering.py`
```python
fit_store_clusters_for_cutoff(
    df: pd.DataFrame, fit_end_date, k_candidates=(3, 4, 5, 6),
    n_init: int = 100, min_cluster_size: int = 4, random_state: int = 42,
) -> tuple[pd.DataFrame, dict]
# BẮT BUỘC fit StandardScaler + KMeans CHỈ trên df[df["date"] <= fit_end_date].
# Trả về ['store_nbr', 'ml_cluster_id'] và metadata (best_k, silhouette, ward_ari).
```

### `src/features/features_full.py`
```python
build_full_features(
    df: pd.DataFrame, fit_end_date, config: dict,
    feature_version: str = "v4", contamination: float = 0.01,
    n_estimators_if: int = 500, n_init_km: int = 100,
) -> pd.DataFrame
# Gọi build_base_features(..., feature_version) + anomaly(fit_end_date) + clustering(fit_end_date).
# Bắt buộc pass Perturbation Test cho cả v4 và v2.
```

---

## 4. Hợp đồng Artifact đầu ra → Dashboard & Báo cáo

- `data/artifacts/predictions/<model>.parquet` (4 file: `seasonal_naive`, `ridge`, `lightgbm`, `catboost`) tuân thủ `PredictionArtifact`.
- `data/artifacts/quantile_predictions.parquet` & `data/artifacts/metrics/quantile.json` tuân thủ `QuantileCQRArtifact`.
- `data/artifacts/tuning/<model>_best_params.json` tuân thủ `TuningStudyArtifact`.
- `data/artifacts/metrics.json` (do TV3 `src/models/merge_metrics.py` sinh) tuân thủ `MetricsSummary`, giữ tương thích ngược với `dashboard/common/forecast.py` và `dashboard/pages/3_DuBao_ML_SafetyStock.py` (TV1).
