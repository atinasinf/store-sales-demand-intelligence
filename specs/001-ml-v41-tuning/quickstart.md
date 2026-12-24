# Quickstart & Validation Guide — ML v4.1 (`001-ml-v41-tuning`)

Hướng dẫn kiểm chứng chạy từng mốc trên **`Python 3.11`** (xem hợp đồng chi tiết tại [data-model.md](./data-model.md) và [contracts/ml-pipeline-contracts.md](./contracts/ml-pipeline-contracts.md)).

## 1. Prerequisites & Environment

```powershell
# Cả 3 máy dùng chung Python 3.11
python --version
# Cài dependencies Chặng 1 (giữ sạch requirements.txt) + dependencies tuning tách riêng
pip install -r requirements.txt
pip install -r requirements-tuning.txt
```

Đảm bảo `data/warehouse/store_sales.duckdb` và `data/artifacts/ml_base_dataset.parquet` đã sẵn sàng (từ GATE-2).

## 2. Validate Mốc 0 (`v4` baseline — trước `26/12/2026`)

```powershell
# Chạy đủ các artifact v4 còn thiếu trên cùng Python 3.11
python src/models/baseline_naive.py
python src/models/baseline_ridge.py
python src/models/model_lgbm.py
python src/models/model_catboost.py
python src/models/train_quantile.py
python src/models/explain_shap.py
python src/models/error_analysis.py
python src/models/merge_metrics.py

# Kiểm thử chất lượng dữ liệu, chống rò rỉ (gồm X_full) và Dashboard
pytest tests/ -v
streamlit run dashboard/app.py
```

**Expected**: `pytest` pass **24/24** (hoặc hơn khi thêm test mới); `data/artifacts/metrics.json` tồn tại; Trang 3 Dashboard hiển thị số thật, **0 lỗi `ValueError`**.

## 3. Validate Mốc 1 & Mốc 2 (Protocol mới & `Feature v2` — `27/12 → 28/12`)

```powershell
# Kiểm tra chống rò rỉ cho cả X_base, X_full, X_base_v2, X_full_v2
pytest tests/test_no_leakage.py -v

# Xác nhận chạy sạch Mốc 1 (v4 features + 5-fold inner_train/inner_val/outer_val + Refit)
# và Mốc 2 (Feature v2 nhân quả, tham số mặc định) lưu riêng tag milestone trong tuning/ & metrics/
```

**Expected**:
- `promo_lead_1` không xuất hiện trong danh sách cột của bất kỳ feature set nào.
- `first_positive_sale_date` chỉ tính trên Train từng fold; cửa hàng `0` bán dương ở `cv_season` (như `CH #52`) vẫn giữ đủ mã trong `CategoricalDtype`.
- `outer_val` (`28.512` dòng) và `local_test` (`28.512` dòng) không bị lọc dòng nào.
- `zero_truncation_verified == true` ở 100% fold.

## 4. Validate Mốc 3 (`Optuna TPE` + `Asymmetric CQR` — `29/12 → 31/12`)

- Kiểm tra đủ log tại `data/artifacts/tuning/*_best_params.json` (`seed = 42`, `cv_mean ± cv_std`, `param_importances`, `zero_truncation_verified = true`).
- Kiểm tra `data/artifacts/metrics/quantile.json`: báo cáo đủ `below_p10_pct`, `above_p90_pct`, `coverage_pct`, `q_lo`, `q_hi`, và `0%` Quantile Crossing.
- Kiểm tra `data/artifacts/metrics.json`: có đủ `milestone_comparison` (`Mốc 0 → Mốc 1 → Mốc 2 → Mốc 3`), `champion_model`, `selected_feature_set`, `ablation_multiseed` qua `[42, 100, 2026]`.

## 5. Final Handoff Validation (`01/01 → 04/01/2027`)

- Chạy lại `explain_shap.py`, `error_analysis.py`, `merge_metrics.py` trên Champion cuối.
- Chạy `pytest tests/ -v` và kiểm thử trực tiếp 3 trang `streamlit run dashboard/app.py`.
- Đối chiếu chéo 5 nguồn (`metrics.json` ↔ Dashboard ↔ Báo cáo ↔ Slide ↔ `README.md`) khớp 100%.
