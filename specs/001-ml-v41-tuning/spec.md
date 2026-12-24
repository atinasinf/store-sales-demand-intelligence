# Feature Specification: Store Sales ML v4.1 — Tuning, Feature v2 & Handoff

**Feature Branch**: `001-ml-v41-tuning`  
**Created**: `2026-12-24`  
**Status**: Ready for Planning  
**Source Contract**: `dac_ta_chon_sieu_tham_so_v4.1_chot.md` & `DacTa_Va_HuongDan_DuAn_StoreSales-v4.1.docx` (`SS-TSF-2026-V4.1`)  
**Deadline**: `2027-01-04` (Mốc 0 `v4` baseline freeze: `2026-12-26`; Code freeze: `2027-01-02`)  
**Environment**: `Python 3.11` (keep `requirements.txt` clean for Stage 1; isolate `optuna` in `requirements-tuning.txt`)

## Scope & Guardrails

- **In Scope**: Khóa an toàn Mốc 0 (`v4` gốc), nâng cấp quy trình huấn luyện/CV (`Mốc 1`), nâng cấp đặc trưng nhân quả `Feature v2` (`Mốc 2`), chạy `Optuna TPE` + `Asymmetric CQR` + kiểm chứng đa seed (`Mốc 3`), hoàn tất hậu phân tích Champion (`DS-10`, `DS-11`, `DS-12`), tích hợp Dashboard Trang 3, kiểm định chéo `QA-01..QA-24`, Báo cáo, Slide, `README.md` và gắn tag phát hành.
- **Out of Scope (Locked after GATE-2)**: Không sửa/đập lại `gold.dim_product_family`, `gold.mart_kpi_daily`, `gold.mart_promo_impact`, `ml_base_dataset.parquet` (`transactions_day`), giá dầu ngày `2013-01-01`, không thử blend 50/50 LightGBM+CatBoost và không dùng luật 21 ngày toàn 0.
- **Academic Honesty**: Nhánh nâng cấp (`Mốc 1 → 3` / `Feature v2`) được thiết kế **sau khi phân tích lỗi của Mốc 0 (`v4` gốc)** (gồm phát hiện trên `local_test` của v4 như mùa tựu trường tháng 8 của `SCHOOL AND OFFICE SUPPLIES`, cú tụt cầu lễ `12–13/08/2017` và `CLEANING` `60.19%`). Kết quả `local_test` của nhánh v4.1 phải được báo cáo trung thực là *kiểm chứng sau phân tích lỗi*, không tuyên bố là tập mù lần đầu mở.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Khóa an toàn Mốc 0 (`v4` gốc) & đủ artifact nền (Priority: P1) 🎯 MVP

Nhóm 3 thành viên (TV1, TV2, TV3) hoàn tất và khóa sạch bản đồ án chuẩn Đặc tả `v4` gốc trước ngày `26/12/2026` để luôn có sản phẩm an toàn, chạy đầy đủ 4 mô hình, Quantile, SHAP, Error Analysis, `metrics.json`, Dashboard 3 trang không lỗi `ValueError` và `pytest` pass 24/24.

**Why this priority**: Bảo vệ tuyệt đối mốc đồ án nền tảng trước khi chạy nâng cấp; giải quyết ngay các thiếu sót trung bình của `v4` (`DS-10`, `DS-11`, `DS-12`, Perturbation Test `X_full`, lỗi Trang 3).

**Independent Test**: Chạy `pytest tests/ -v` đạt 24/24 (gồm Perturbation Test cho cả `features_base.py` và `features_full.py`); kiểm tra đủ 6 file kết quả trong `data/artifacts/` và mở Trang 3 Dashboard không lỗi `ValueError`.

**Acceptance Scenarios**:
1. **Given** repo sau PR #29 (`2cf1248`), **When** hoàn tất commit/PR `DS-10`, merge PR #30 (`DS-11`) và chạy `DS-12` (`merge_metrics.py`), **Then** `data/artifacts/metrics.json` chứa đủ số liệu thật của `seasonal_naive`, `ridge`, `lightgbm`, `catboost`, `quantile` trên cùng `Python 3.11`.
2. **Given** `tests/test_no_leakage.py` được mở rộng cho `features_full.py`, **When** làm nhiễu doanh số tương lai trong khối Val/Test, **Then** cả `X_base` lẫn `X_full` giữ nguyên từng bit.

---

### User Story 2 - Sửa giao thức CV tách 3 vai trò (`Mốc 1`) & thêm `Feature v2` nhân quả (`Mốc 2`) (Priority: P2)

Nhóm tách biệt tác động của việc sửa rò rỉ nội bộ/early stopping (`Mốc 1`) khỏi tác động của bộ đặc trưng nhân quả mới (`Mốc 2`) bằng tham số mặc định trên 5-Fold Expanding Window CV.

**Why this priority**: Giải quyết trực tiếp các lỗi gốc nặng nhất đã tìm thấy (`local_test` bị cắt cụt 143–195 cây, Quantile đụng trần 600, rò nội bộ `features_full.py ↔ inner_val`, thiếu chu kỳ năm `lag_364`, cú sụt cầu lễ `12–13/08`, `Terremoto Manabi`, `pre-opening zeros`).

**Independent Test**: Chạy riêng `Mốc 1` (28/30 cột v4 + protocol mới) và `Mốc 2` (`Feature v2` + tham số mặc định) trên cả 5 fold; `pytest tests/test_no_leakage.py` pass cho cả `X_base_v2` và `X_full_v2`; `best_iteration < n_estimators - 100` ở 100% fold.

**Acceptance Scenarios**:
1. **Given** từng fold trong 5-Fold Expanding CV (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`), **When** khởi tạo `IsolationForest`, `KMeans`, `StandardScaler`, `OneHotEncoder`, `CategoricalDtype`, **Then** 100% chỉ `fit` trên `inner_train` trước `inner_val` (32 ngày).
2. **Given** `Feature v2`, **When** tính `first_positive_sale_date` trong từng fold Train, **Then** lọc `pre-opening zeros` CHỈ ở Train (giữ nguyên cửa hàng 0 bán dương như `CH #52` ở `cv_season`, tuyệt đối không lọc Val/Test).
3. **Given** đặc trưng khuyến mãi `onpromotion`, **When** sinh feature, **Then** CHỈ dùng các biến nhân quả (`promo_roll_mean_7`, `promo_roll_mean_28`, `promo_ratio_28d`, `promo_lag_1`, `promo_lag_7`), **tuyệt đối không có `promo_lead_1`**.

---

### User Story 3 - Chạy `Optuna TPE`, `Asymmetric CQR` & Ablation đa seed (`Mốc 3`) (Priority: P3)

Nhóm chạy quy trình chọn siêu tham số có kiểm soát cho toàn bộ 7 mô hình (Isolation Forest, K-Means, Seasonal Naive, Ridge lưới rộng, LightGBM 60 trials, CatBoost 40–50 trials, Quantile tách riêng `P10/P50/P90` 35 trials/phân vị + `Asymmetric CQR` out-of-fold), kiểm chứng qua 3 seeds `[42, 100, 2026]` và chốt Champion khách quan.

**Why this priority**: Đo riêng lợi ích của tối ưu siêu tham số và hiệu chỉnh khoảng dự báo tồn kho an toàn `[P10, P90]` mà không bị validation overfitting hay chặn non.

**Independent Test**: Toàn bộ file log `data/artifacts/tuning/<model>_best_params.json` ghi nhận `zero_truncation_verified = true`, `random_state = 42`, `cv_mean ± cv_std`, `param_importances`; Quantile đạt 0% crossing (`0 <= P10 <= P50 <= P90`) và báo cáo riêng `% < P10`, `% > P90`, `coverage_pct`.

**Acceptance Scenarios**:
1. **Given** Ridge với `Feature v2` chứa `sales_lag_364`, **When** huấn luyện Ridge, **Then** Ridge chạy trên `X_base` chuẩn (không có `lag_364`) HOẶC chỉ fit từ `2014-01-01` để tránh `NaN` năm 2013 bị nhồi trung vị.
2. **Given** Optuna cho LightGBM / CatBoost, **When** chạy `MedianPruner`, **Then** báo cáo `running_mean` tích lũy theo thứ tự fold cố định `0..k` và dùng `StopOnPlateau` chỉ đếm trial `COMPLETE`.
3. **Given** Ablation `X_base` vs `X_full` qua 3 seeds, **When** chọn feature set cho Champion, **Then** chọn theo `CV Mean RMSLE` (không hardcode `X_full`).

---

### User Story 4 - Hậu phân tích Champion, Dashboard, QA Độc lập & Bàn giao `04/01/2027` (Priority: P4)

Nhóm chạy lại `DS-10` (SHAP), `DS-11` (Error Analysis), `DS-12` (`merge_metrics.py`) trên Champion cuối, tích hợp số liệu thật vào Trang 3 Dashboard (`INT-01`), hoàn tất `QA-01..QA-24`, `README.md`, Báo cáo, Slide, cập nhật Excel tiến độ và gắn tag phát hành.

**Why this priority**: Chuyển kết quả kỹ thuật thành sản phẩm hoàn chỉnh, minh bạch, khớp 100% số liệu giữa 5 nguồn trước hạn nộp `04/01/2027`.

**Independent Test**: Clone sạch chạy lại `pytest`, mở Dashboard 3 trang mượt với dữ liệu thật, xác nhận khớp 100% số liệu `metrics.json` ↔ Dashboard ↔ Báo cáo ↔ Slide ↔ `README.md`.

**Acceptance Scenarios**:
1. **Given** code freeze tối `02/01/2027`, **When** ký `QA-23` sáng `04/01/2027`, **Then** 5 nguồn tài liệu khớp 100% bảng `Mốc 0 → 1 → 2 → 3`, `Champion`, `Coverage %` từng đuôi và ghi chú trung thực hậu phân tích lỗi `v4`.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Giữ nguyên kiến trúc sở hữu file 1-1 (`TV1`, `TV2`, `TV3`) từ `PhanCong_TienDo_DuAn_StoreSales-v4.xlsx`, tránh 2 người sửa chung 1 file mã nguồn.
- **FR-002**: Tách `optuna` vào `requirements-tuning.txt` và đồng bộ `Python 3.11` trên cả 3 máy.
- **FR-003**: Cài đặt 5-Fold Expanding CV (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`) với `inner_val` = `32` ngày, `outer_val` = `16` ngày và khoảng hở 1 ngày (không chồng lấn).
- **FR-004**: Bắt buộc `fit` `IsolationForest`, `KMeans`, `StandardScaler`, `OneHotEncoder`, `CategoricalDtype` CHỈ trên `inner_train` khi chạy trong fold CV.
- **FR-005**: Cài đặt `fit_lgbm_no_truncation` (và bản tương đương CatBoost) có lọc trùng key `fit_params`, `random_state`, `sample_weight`, trần `5000` tự nhân đôi đến `20000`, `early_stopping = 100`.
- **FR-006**: Quy tắc `Refit` 100% Train: fold CV dùng `best_iteration` từ `inner_val` của CHÍNH fold đó; `local_test` dùng `ceil(mean(best_iteration))` của 3 fold gần nhất năm 2017 (`cv_recent_2`, `fold_1`, `fold_2`).
- **FR-007**: `Feature v2` gồm: lọc `pre-opening zeros` theo `first_positive_sale_date` từng fold CHỈ ở Train (giữ nguyên cửa hàng 0 bán dương); `sales_lag_364`, `sales_lag_365`, `sales_lag_364_roll_mean_14`, `day_of_year`; `is_day_before_holiday`, `is_day_after_holiday`, `is_holiday_weekend`; tách 31 ngày `Terremoto Manabi` khỏi `is_event`; biến promo nhân quả (`promo_roll_mean_7`, `promo_roll_mean_28`, `promo_ratio_28d`, `promo_lag_1`, `promo_lag_7`); thử nghiệm `sample_weight` giảm trọng số `2013–đầu 2014`.
- **FR-008**: Cấm tuyệt đối `promo_lead_1` ở mọi nhánh code và feature set.
- **FR-009**: Mở rộng `tests/test_no_leakage.py` chạy Perturbation Test cho `X_base`, `X_full`, `X_base_v2` và `X_full_v2`, đồng thời bổ sung các assert còn thiếu trong `tests/test_data_quality.py` (oil no-`bfill`, `is_payday_cycle`, `transferred=TRUE`).
- **FR-010**: Chạy Optuna TPE (`MedianPruner` với `running_mean` tích lũy + `StopOnPlateau` chỉ đếm trial `COMPLETE`) cho LightGBM (`60` trials), CatBoost (`40–50` trials), Quantile (`35` trials/phân vị tách riêng `P10/P50/P90`); Ridge lưới `np.logspace(-2, 5, 15)` xử lý `NaN` 2013; IF (`n_estimators=500`, sensitivity `contamination`); K-Means (`n_init=100`).
- **FR-011**: Bỏ hardcode `X_full` trong `model_lgbm.py`; chọn `X_base` vs `X_full` và Champion theo `CV Mean RMSLE` (tie-break: `MAE` & `std` 3 seeds), lưu file model của Champion (kể cả `.cbm` nếu CatBoost thắng) và ghi `champion_model` vào JSON.
- **FR-012**: Cài đặt `Asymmetric CQR` tách 2 đuôi (`q_lo` cho `P10`, `q_hi` cho `P90`, tính trên dự báo **out-of-fold**, chấp nhận số dương hoặc âm) + `np.sort` chống cắt chéo `0 <= P10 <= P50 <= P90`.

### Success Criteria

- **SC-001**: Mốc 0 (`v4` gốc) hoàn tất trước `2026-12-26` với `pytest` 24/24 pass và Trang 3 Dashboard chạy mượt trên dữ liệu thật.
- **SC-002**: `0` lượt bị chặn non (`best_iteration < n_estimators - 100`) trên 100% fold của LightGBM, CatBoost và Quantile ở Mốc 1–3.
- **SC-003**: `0` lỗi rò rỉ dữ liệu qua Perturbation Test cho cả `X_base`, `X_full`, `X_base_v2` và `X_full_v2`.
- **SC-004**: `0%` Quantile Crossing (`0 <= P10 <= P50 <= P90`) và báo cáo rõ tỷ lệ dưới `P10`, trên `P90`, độ phủ tổng trước & sau `Asymmetric CQR`.
- **SC-005**: Lưu đầy đủ bảng đối chiếu định lượng **`Mốc 0 → Mốc 1 → Mốc 2 → Mốc 3`** cùng `mean ± std` qua 3 seeds `[42, 100, 2026]` và log Optuna tại `data/artifacts/tuning/`.
- **SC-006**: `24/24` mục `QA-01..QA-24` đạt bởi đúng Peer Reviewer độc lập trước khi nộp bài `2027-01-04`.
