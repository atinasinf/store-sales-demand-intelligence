# Implementation Plan: Store Sales ML v4.1 — Tuning, Feature v2 & Handoff

**Branch**: `001-ml-v41-tuning` | **Date**: `2026-12-24` | **Spec**: [spec.md](./spec.md)

## Summary

Triển khai toàn bộ lộ trình **`SS-TSF-2026-V4.1`** từ `24/12/2026` đến hạn nộp **`04/01/2027`** theo chiến lược **4 mốc bậc thang tách bạch tác động**:
- **Mốc 0 (`v4` gốc — khóa trước `26/12/2026`):** Hoàn tất `DS-10`, merge PR #30 (`DS-11`), viết `DS-12` (`merge_metrics.py`), chạy đủ 6 artifact nền, bổ sung Perturbation Test cho `features_full.py` và sửa lỗi `ValueError` Trang 3.
- **Mốc 1 (Protocol mới):** Mở rộng 5-Fold Expanding CV (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`), tách rạch ròi 3 vai trò (`inner_train` → `inner_val` `32d` → `outer_val` `16d`), vá rò nội bộ `features_full.py`, đặt trần `5000` cây tự nhân đôi (`ES=100`) và `Refit` 100% Train đúng luật từng fold.
- **Mốc 2 (`Feature v2` nhân quả, tham số mặc định):** Lọc `pre-opening zeros` theo `first_positive_sale_date` từng fold CHỈ ở Train (giữ cửa hàng 0 bán dương); thêm `sales_lag_364/365`, `sales_lag_364_roll_mean_14`, `day_of_year`; cờ quanh lễ; loại 31 ngày `Terremoto Manabi`; thêm biến promo nhân quả (`promo_roll_mean_7/28`, `promo_ratio_28d`, `promo_lag_1`, `promo_lag_7`, **bỏ `promo_lead_1`**); thử `sample_weight` giảm trọng số `2013–đầu 2014`.
- **Mốc 3 (`Optuna TPE` + `Asymmetric CQR` + Ablation 3 seeds):** Chạy Ridge lưới rộng (`np.logspace(-2, 5, 15)` xử lý `NaN` 2013), LightGBM `60` trials, CatBoost `40–50` trials, Quantile tách riêng `P10/P50/P90` (`35` trials/phân vị) + `Asymmetric CQR` trên dự báo **out-of-fold**, chọn `X_base` vs `X_full` và Champion khách quan theo `CV Mean RMSLE`, hoàn tất hậu phân tích, Dashboard, Báo cáo, Slide, `README.md` và `QA-01..QA-24`.

Toàn bộ công việc tuân thủ tuyệt đối nguyên tắc **sở hữu file mã nguồn 1-1** của **TV1, TV2, TV3** khớp bảng phân công gốc `PhanCong_TienDo_DuAn_StoreSales-v4.xlsx`.

## Technical Context

**Language/Version**: Python `3.11` (khóa chung trên cả 3 máy; khắc phục lệch `3.13.1` vs `3.11`)

**Primary Dependencies**: `duckdb`, `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `catboost`, `shap`, `streamlit`, `plotly`, `joblib` *(giữ nguyên `requirements.txt` Chặng 1)*; **`optuna`** *(tách riêng vào `requirements-tuning.txt`)*

**Storage**: `data/warehouse/store_sales.duckdb` (Bronze → Silver → Gold đã khóa sau GATE-2), Parquet artifacts tại `data/artifacts/`, JSON metrics/tuning logs tại `data/artifacts/metrics/` & `data/artifacts/tuning/`

**Testing**: `pytest` (`tests/test_data_quality.py`, `tests/test_no_leakage.py`, `tests/test_dashboard.py`)

**Target Platform**: Local workstation (Windows/Linux/macOS) chạy `Python 3.11` — không phụ thuộc cloud trả phí

**Project Type**: Modular ML & Data Analytics Pipeline + Streamlit Dashboard 3 trang

**Performance Goals**: `0` lượt chạm trần số cây (`best_iteration < n_estimators - 100`), `0%` Quantile Crossing, Dashboard lọc `< 2s`, tái lập 100% qua `random_state=42` và 3 seeds `[42, 100, 2026]`

**Constraints**: `horizon = 16` ngày; `0` leakage; cấm `promo_lead_1`; giữ nguyên DE/DA đã qua GATE-2; trung thực báo cáo `v4.1` được thiết kế sau phân tích lỗi `v4`; hạn nộp `2027-01-04` (code freeze `2027-01-02`)

**Scale/Scope**: `3.008.016` dòng lưới đầy đủ (`54` cửa hàng × `33` ngành × `1.688` ngày); `28.512` dòng/khối đánh giá (`8.640` dòng/khối cho Top 10 Core Families); 3 thành viên đồng vai (`TV1`, `TV2`, `TV3`)

## Constitution Check

*Lưu ý: `.specify/memory/constitution.md` hiện là file mẫu chưa điền. Các cổng dưới đây được kiểm tra trực tiếp từ Hiến pháp kỹ thuật của dự án (`AGENTS.md`, `DacTa_Va_HuongDan_DuAn_StoreSales-v4.1.docx` và `dac_ta_chon_sieu_tham_so_v4.1_chot.md`).*

| Gate | Nguyên tắc | Trạng thái (Pre-Design) | Trạng thái (Post-Design) |
|---|---|---|---|
| G1 | **Zero Data Leakage (`horizon = 16`)**: lag `>= 16`, rolling sau `shift(16)`, cấm `transactions(d)` / `is_anomaly_day(d)` / `promo_lead_1` | PASS (đã chốt trong Spec v4.1) | PASS (khóa trong `research.md`, `data-model.md`, `contracts/`) |
| G2 | **Strict 3-Role CV Separation**: `inner_train` (fit IF/K-Means/Scaler/OHE/Cat) → `inner_val` (`32d` ES) → `outer_val` (`16d` Optuna) → OOF (`Asymmetric CQR`) | PASS | PASS |
| G3 | **1-to-1 File Ownership**: không có 2 thành viên cùng sửa 1 file mã nguồn | PASS | PASS (kiểm chứng ở `tasks.md`) |
| G4 | **Reproducibility & Scope Isolation**: `Python 3.11`, `requirements.txt` sạch, `optuna` ở `requirements-tuning.txt`, fixed `random_state=42` | PASS | PASS |
| G5 | **Academic Honesty & Fair Reporting**: báo cáo `Mốc 0 → 1 → 2 → 3`, 3 seeds `mean ± std`, không hardcode `X_full`, công bố hậu phân tích lỗi `v4` | PASS | PASS |
| G6 | **DE/DA Locked**: không đập lại `dim_product_family`, `mart_*`, `ml_base_dataset.parquet`, giá dầu `2013-01-01` | PASS | PASS |

## Project Structure

### Documentation (this feature)

```text
specs/001-ml-v41-tuning/
├── spec.md                              # Đặc tả yêu cầu & 4 User Stories (US1..US4)
├── plan.md                              # File này
├── research.md                          # Quyết định kỹ thuật & lý do chọn/bác bỏ
├── data-model.md                        # Hợp đồng Entity.field cho Fold/Feature/Tuning/CQR/Metrics
├── quickstart.md                        # Kịch bản kiểm chứng chạy từng mốc Mốc 0 -> 3
├── contracts/
│   └── ml-pipeline-contracts.md         # Hợp đồng hàm & JSON/Parquet giữa TV1, TV2, TV3
└── tasks.md                             # Danh sách task & bảng phân công TV1/TV2/TV3
```

### Source Code (repository root — ánh xạ sở hữu 1-1 từ file phân công gốc)

```text
store-sales-demand-intelligence/
├── config/
│   ├── config.yaml                      # TV1: thêm cấu hình v4.1 (5-fold CV, tuning params, milestone flags)
│   └── core_families.json               # Locked (DA-02, TV2): Top 10 ngành (2016-06-29..2017-06-28)
├── requirements.txt                     # Locked Chặng 1 (Python 3.11 — không nhồi optuna)
├── requirements-tuning.txt              # [NEW] TV1: cô lập thư viện optuna cho Mốc 3
├── README.md                            # TV3 (INT-03): hoàn thiện tài liệu chuẩn CV + bảng Mốc 0 -> 3
├── docs/
│   ├── feature_hypotheses.md            # TV1 (DA-04): phụ lục Feature v2 & tuyên bố hậu phân tích lỗi v4
│   ├── error_analysis_report.md         # TV2 (DS-11, PR #30 -> cập nhật cho Champion v4.1)
│   └── figures/                         # TV1 (shap_*.png), TV2 (error_*.png), TV3 (ds03_*.png)
├── src/
│   ├── features/
│   │   ├── anomaly.py                   # TV2 (DS-02): fit trên inner_train, n_estimators=500, sensitivity
│   │   ├── clustering.py                # TV3 (DS-03): fit trên inner_train, n_init=100, ARI check
│   │   ├── features_base.py             # TV2 (DS-05a): Feature v2 nhân quả, mask pre-opening Train & sample_weight
│   │   └── features_full.py             # TV3 (DS-05b): truyền fit_end_date (inner_train) vào IF & K-Means
│   └── models/
│       ├── validation.py                # TV1 (DS-01): 5-Fold Expanding CV tách inner_train/inner_val/outer_val
│       ├── tuning_utils.py              # [NEW] TV1: StopOnPlateau, fit_lgbm_no_truncation, report_and_maybe_prune, Asymmetric CQR
│       ├── baseline_naive.py            # TV1 (DS-04): xuất artifact chuẩn cho mọi mốc
│       ├── baseline_ridge.py            # TV3 (DS-06): lưới alpha logspace(-2,5,15), xử lý NaN lag_364 năm 2013
│       ├── model_lgbm.py                # TV1 (DS-07): Refit đúng luật, Optuna 60 trials, chọn X_base/X_full theo CV
│       ├── model_catboost.py            # TV2 (DS-08): Refit đúng luật, Optuna 40–50 trials, lưu model .cbm & champion_model
│       ├── train_quantile.py            # TV3 (DS-09): Optuna tách P10/P50/P90 + Refit + Asymmetric CQR OOF
│       ├── explain_shap.py              # TV1 (DS-10): chạy Mốc 0 & chạy lại trên Champion cuối
│       ├── error_analysis.py            # TV2 (DS-11): merge PR #30 + chạy lại trên Champion cuối
│       └── merge_metrics.py             # TV3 (DS-12): gộp metrics/*.json + bảng Mốc 0 -> 3 vào metrics.json
├── dashboard/
│   └── pages/
│       └── 3_DuBao_ML_SafetyStock.py    # TV1 (INT-01): nối số thật & hiển thị dải Asymmetric CQR
├── tests/
│   ├── test_data_quality.py             # TV3 (DE-09): bổ sung assert oil no-bfill, is_payday_cycle, transferred=TRUE
│   ├── test_no_leakage.py               # TV1 (DS-01): Perturbation Test cho X_base, X_full, X_base_v2, X_full_v2
│   └── test_dashboard.py                # Existing: kiểm thử hợp đồng Trang 3
└── data/artifacts/                      # Gitignored (chạy sinh lại cục bộ)
    ├── metrics/                         # *.json từng model (theo milestone)
    ├── predictions/                     # *.parquet từng model
    ├── tuning/                          # [NEW] <model>_best_params.json, trial history, param_importances
    ├── models/                          # lightgbm_models.joblib, catboost_model.cbm (nếu CatBoost thắng)
    ├── quantile_predictions.parquet     # Đã hậu xử lý Asymmetric CQR + np.sort
    └── metrics.json                     # DS-12 gộp từ metrics/*.json
```

**Structure Decision**: Giữ nguyên bố cục single-project gốc của repo và chỉ thêm đúng **2 file code/config mới tối thiểu** (`requirements-tuning.txt` và `src/models/tuning_utils.py`, đều thuộc **TV1** — không xâm phạm quyền sở hữu file của TV2 hay TV3).

## Complexity Tracking

| Violation / Addition | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| Thêm `src/models/tuning_utils.py` (TV1) | Tái sử dụng chung `StopOnPlateau`, `fit_lgbm_no_truncation`, `report_and_maybe_prune`, `calibrate_asymmetric_cqr_log` cho cả TV1 (`model_lgbm.py`), TV2 (`model_catboost.py`) và TV3 (`train_quantile.py`) | Sao chép hàm vào 3 file riêng dễ gây lệch logic `MedianPruner`, `fit_params` hoặc CQR giữa 3 thành viên |
| Thêm `requirements-tuning.txt` | Tách `optuna` khỏi `requirements.txt` Chặng 1 | Thêm thẳng `optuna` vào `requirements.txt` làm bẩn danh sách thư viện đã khóa của v4 |
| Mở rộng 2 fold → 5 fold CV tách 3 vai trò | Khắc phục nhiễu `inner_val` 16d (bị dừng sớm `143–195` cây) và tránh dùng chung `outer_val` cho ES/Optuna/CQR | Giữ 2 fold cũ gây validation overfitting vào 32 ngày tháng 6–7/2017 và rò rỉ lạc quan |
| `Asymmetric CQR` thay vì CQR đối xứng | Lỗi thật lệch 1 bên (`18.03% < P10` vs `8.82% > P90`) | CQR đối xứng kéo phình `P90` làm tăng chi phí tồn kho an toàn không cần thiết |
