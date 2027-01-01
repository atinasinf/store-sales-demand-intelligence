# Báo cáo Kiểm định Kỹ thuật Độc lập — T036 (`INT-02`, `QA-01..QA-22`)

- **Dự án:** Store Sales Demand Intelligence (`SS-TSF-2026-V4.1`)
- **Task:** `T036` (`INT-02`) — Kiểm định kỹ thuật độc lập trước `T040` (`QA-23`, `QA-24`, release `v1.0-chang1`)
- **Người thực hiện:** `TV2`
- **Ngày kiểm định:** `2027-01-01`
- **Trạng thái repo:** Nhánh `tv2-gd3`, commit `ef8d419` (đã merge `main` tới PR #55 — `a03f0cb`)
- **Môi trường chạy kiểm định:** **Python `3.13.1`** (`.venv\Scripts\python.exe`), `pytest 9.2.0`, `duckdb 1.5.6`, `pandas 2.3.3`, `numpy 2.3.5`, `lightgbm 4.7.0`, `catboost 1.2.10`, `scikit-learn 1.9.1`, `shap 0.51.0`, `optuna 5.1.0`, `streamlit 1.68.0`

> **Ghi chú phạm vi trung thực:**
> 1. **Phiên bản Python:** Đặc tả `spec.md` / `quickstart.md` ghi `Python 3.11`, nhưng máy kiểm định hiện chỉ có `Python 3.13.1` — người dùng đã chấp thuận chạy `T036` trên `Python 3.13.1`. Ghi nhận là **Đạt có lưu ý môi trường** ở `QA-01`.
> 2. **Clean clone vs working copy:** Kiểm định chạy trên working copy hiện tại (không tạo clone rời) để tái sử dụng đầy đủ các artifact gitignored trong `data/` (gồm kết quả huấn luyện `T028–T032` và `data/warehouse/store_sales.duckdb`).
> 3. **Học thuật (Academic Honesty):** Nhánh `v4.1` (`Mốc 1 → 3`, `Feature v2`) được thiết kế sau phân tích lỗi `Mốc 0 (v4)`. Các chỉ số `local_test` phản ánh kiểm chứng sau phân tích lỗi, không tuyên bố là tập mù lần đầu mở.
> 4. **Ngoài phạm vi `T036`:** `QA-23` (đối chiếu chéo 5 nguồn cuối cùng) và `QA-24` (diễn tập 10 câu hỏi phản biện, tag `v1.0-chang1`) thuộc `T040` (`TV3`).

---

## 1. Tổng hợp Kiểm thử Tự động (`pytest tests/ -v`)

- **Lệnh:** `.\.venv\Scripts\python.exe -m pytest tests/ -v`
- **Kết quả:** **`162 passed, 4 warnings in 240.58s (0:04:00)`** — exit code `0` (`0` failed, `0` skipped)
- **Warnings (vô hại):** 4 cảnh báo `UserWarning: max_samples (256) is greater than the total number of samples (135)` từ `sklearn.ensemble._iforest` trong `tests/test_if_sensitivity.py` do fixture dữ liệu nhỏ.

| File kiểm thử | Số test PASS | Phạm vi chính |
|---|---:|---|
| `tests/test_catboost_m3.py` | `10` | Bayesian/Bernoulli/RSM, 40/42 cột, ES reuse, plateau, Dual Occam's Razor, Champion v4.1, refit 3 fold 2017 |
| `tests/test_dashboard.py` | `10` | Điều hướng, lịch sử, hợp đồng ML, refresh DuckDB/Parquet, kiểm tra input lỗi |
| `tests/test_dashboard_storytelling.py` | `20` | Load artifact thật, toggle CQR, SHAP additivity trên UI, không còn claim cũ, degradation |
| `tests/test_data_quality.py` | `10` | Grain duy nhất, không âm/null, bảo toàn Bronze→Silver→Gold, oil no-bfill, payday, holiday no-fanout |
| `tests/test_error_analysis.py` | `6` | Chế độ final `T033`, so sánh M0 vs M3, nhóm `SCHOOL AND OFFICE SUPPLIES`, lễ `12–13/08`, `CLEANING` |
| `tests/test_history_pages.py` | `16` | Trang lịch sử (`1_TongQuan.py`, `2_KhuyenMai_Le.py`) và bộ lọc |
| `tests/test_if_sensitivity.py` | `8` | 8 tổ hợp Isolation Forest, cutoff `inner_train`, chống rò rỉ `score_end_date` |
| `tests/test_learning_page.py` | `5` | Trang `4_MayHoc.py` |
| `tests/test_merge_metrics.py` | `5` | Schema `metrics.json`, gộp 4 mốc `M0→M3`, đồng bộ `champion_model` |
| `tests/test_no_leakage.py` | `24` | Perturbation Test cho `X_base`, `X_full`, `X_base_v2`, `X_full_v2`, cấm `promo_lead_1`, lọc pre-opening Train |
| `tests/test_quantile_cqr.py` | `8` | Schema `X_full_v2`, Asymmetric CQR không cắt chéo, groupwise vs global không dùng `local_test`, guard zero-truncation |
| `tests/test_store_manager_page.py` | `40` | Trang `5_QuanLyCuaHang.py`, tính lượng đặt hàng, ngày hết hàng, nhập liệu tiếng Việt, chịu lỗi thiếu model |
| **Tổng cộng** | **`162`** | **100% PASS** |

---

## 2. Bảng Kiểm định `QA-01..QA-22`

> Quy ước ánh xạ: Repo hiện chưa chứa bảng mô tả từng dòng chữ gốc `QA-01..QA-22`, do đó 22 mục kiểm định được ánh xạ có hệ thống từ `spec.md`, `plan.md`, `data-model.md`, `quickstart.md` và `contracts/ml-pipeline-contracts.md`.

| Mã | Hạng mục kiểm định | Bằng chứng đo thực tế | Kết luận |
|---|---|---|---|
| **QA-01** | Môi trường Python & cài đặt dependency | `Python 3.13.1` (khác spec `Python 3.11` theo phê duyệt của user); `pytest` & toàn bộ stack ML/Dashboard chạy sạch (`162/162` PASS) | **PASS *(lưu ý môi trường)*** |
| **QA-02** | Cô lập `requirements.txt` và `requirements-tuning.txt` | `optuna in requirements.txt` = `False`; `optuna in requirements-tuning.txt` = `True` (`optuna==5.1.0`) | **PASS** |
| **QA-03** | Kho dữ liệu DuckDB (`bronze`/`silver`/`gold`) & bảo toàn dòng | `bronze.train=3,000,888`, `bronze.test=28,512`, `silver.sales_clean=3,008,016`, `gold.fact_sales_daily=3,008,016`, `gold.mart_kpi_daily=3,008,016`, `gold.mart_store_profile=54`, `gold.mart_promo_impact=239,378`, `gold.dim_store=54`, `gold.dim_product_family=33`, `gold.dim_date=1,704`, `gold.dim_oil_daily=1,704`, `gold.dim_holiday_store_daily=9,139` | **PASS** |
| **QA-04** | Chất lượng dữ liệu (oil no-bfill, missing days, sales >= 0) | `gold.dim_oil_daily`: `0` null `dcoilwtico_ffill`; `is_missing_day`: `7,128` dòng / `4` ngày; `test_data_quality.py` `10/10` PASS | **PASS** |
| **QA-05** | Ma trận `ml_base_dataset.parquet` & `core_families.json` | Shape `(3,008,016, 26)`, `54` CH, `33` ngành, `1,688` ngày (`2013-01-01..2017-08-15`), `null_sales=0`, `neg_sales=0`; Top 10 `core_families.json` khóa đúng `2016-06-29..2017-06-28` | **PASS** |
| **QA-06** | Thiết kế 5-Fold Expanding CV (`v4.1`) | Cả 5 fold (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`) đạt `gap1=1d`, `inner_val=32d`, `gap2=1d`, `outer_val=16d`; `local_test=16d` (`2017-07-31..2017-08-15`) | **PASS** |
| **QA-07** | Chống rò rỉ dữ liệu & Perturbation Test (`v4` & `v2`) | `tests/test_no_leakage.py` `24/24` PASS; `tests/test_if_sensitivity.py` `8/8` PASS (IF chỉ fit trên `inner_train`) | **PASS** |
| **QA-08** | Cấm tuyệt đối `promo_lead_1` | Quét toàn bộ `src/`, `dashboard/`, `tests/`, `config/`: `promo_lead_1` **chỉ** xuất hiện trong danh sách cấm (`FORBIDDEN_COLUMNS`) và `assert`; `0` nơi tạo feature này | **PASS** |
| **QA-09** | `Isolation Forest` & `K-Means` tuning (`T026`, `T027`) | `isolation_forest_best_params.json`: `n_estimators=500, contamination=0.03, max_samples=256, cv=0.403858`; `kmeans_best_params.json`: `k=4, n_init=100, min_cluster_size=4, ztv=True` *(Ghi chú: `config/config.yaml` giữ baseline `0.01` cho M0/M1/M2; M3 đọc động `0.03`)* | **PASS** |
| **QA-10** | `Ridge` M3 lưới log-scale & kiểm tra biên (`T028`) | `ridge_best_params.json`: `X_base` (`v4`, 28 cột, từ `2013-01-01`), tự mở rộng biên 1 lần đến `1e6`, `best_alpha=100,000.0` (`0.452666`) tốt hơn cả 2 lân cận (`71,968.6 → 0.452839`, `268,270 → 0.455463`), `boundary_check_passed=True` | **PASS** |
| **QA-11** | `zero_truncation_verified` trên toàn bộ model/mốc | `True` trên 100% file trong `data/artifacts/tuning/*.json` (11/11 file) và `audit_metadata.zero_truncation_verified_all=True` | **PASS** |
| **QA-12** | Quy tắc Refit `local_test` (`ceil(mean(cv_recent_2, fold_1, fold_2))`) | Khớp chính xác tuyệt đối: LightGBM `(3829+1709+1443)/3 = 2327` (`2327`); CatBoost `(4720+7803+5041)/3 = 5854.67 → 5855` (`5855`); Quantile P10 `1743`, P50 `1995`, P90 `1244` | **PASS** |
| **QA-13** | Đầy đủ & toàn vẹn 4 file `predictions/*.parquet` | `seasonal_naive`, `ridge`, `lightgbm`, `catboost`: mỗi file đủ `85,536` dòng (`fold_1`, `fold_2`, `local_test` × `28,512`), đúng 6 cột hợp đồng, `nan=0`, `inf=0`, `neg=0`, `max |y_true - sales| = 0.000000` | **PASS** |
| **QA-14** | Khớp 100% số liệu tính lại từ Parquet ↔ `metrics.json` | Chênh lệch `local_test` RMSLE & MAE = **`0.000000` / `0.0000`** trên cả 4 model; `fold_1` và `fold_2` khớp tới chữ số thập phân cuối | **PASS** |
| **QA-15** | `Quantile` `Asymmetric CQR` & `0%` crossing (`T031`) | `quantile_predictions.parquet`: `25,920` dòng (`8,640` × 3 split), đúng 10 ngành `core_families.json`, `cross_10_50=0`, `cross_50_90=0`, `neg=0`, `nan=0`. `groupwise` CQR: `cov=78.66%`, `below_p10=14.87%`, `above_p90=6.47%` (raw: `75.58%`, `16.02%`, `8.40%`). Global ref: `q_lo=0.00536`, `q_hi=0.027079` *(lưu ý đuôi dưới còn `14.87%` vs mục tiêu ~`10%`)* | **PASS *(có lưu ý đuôi P10)*** |
| **QA-16** | Lựa chọn Champion khách quan & Dual Occam's Razor | `lightgbm` (`0.396510 ± 0.000197`) thắng `catboost` (`0.399422 ± 0.000192`, `|Δ|=0.002912 >= 0.0005`); cả 2 độc lập chọn `X_base_v2` (40 cột). `metrics/catboost.json` đồng thuận `champion_model="lightgbm"` (`champion_agreement_with_catboost_artifact=True`). Model Champion `models/lightgbm_models.joblib` (`44,241,747 B`) đã lưu | **PASS** |
| **QA-17** | Hậu phân tích SHAP trên Champion (`T032`) | `shap_summary.json` (`24,948 B`): `champion_model=lightgbm`, `milestone=m3_tuned`, `selected_feature_set=X_base_v2`, `n_features=40`, `validation_only=True` (`fold_1`, `fold_2`, `8,000` mẫu), `additivity_verified=True`, `prediction_parquet_verified=True`; đủ 4 biểu đồ `docs/figures/shap_*.png` | **PASS** |
| **QA-18** | Hậu phân tích lỗi trên Champion (`T033`) | `error_analysis.json` (`mode=final`, `champion_model=lightgbm`, `selected_feature_set=X_base_v2`): `SCHOOL AND OFFICE SUPPLIES` RMSLE `1.0000 → 0.6370` (`-36.30%`), lễ `12–13/08` `0.4509 → 0.3879` (`-13.97%`, MAE `-49.40%`), `CLEANING` point RMSLE `0.2958 → 0.2483` (`-16.05%`) và Quantile coverage `60.19% → 67.48%` (`+7.29 pp`); đủ 8 ảnh `error_*.png` | **PASS** |
| **QA-19** | `metrics.json` tổng hợp 4 mốc & ghi chú học thuật (`T034`) | `audit_metadata.milestones_present = ["m0_v4", "m1_protocol", "m2_feature_v2", "m3_tuned"]`, đủ `milestone_comparison`, `ablation_multiseed`, `quantile`, `academic_honesty_note` | **PASS** |
| **QA-20** | Dashboard 6 trang — không lỗi & tốc độ `< 2s` (`T035`) | `Streamlit AppTest` (`0` exception trên cả 6 trang): `app.py` warm `0.047s`, `1_TongQuan.py` `0.107s`, `2_KhuyenMai_Le.py` `0.090s`, `3_DuBao_ML_SafetyStock.py` `0.496s`, `4_MayHoc.py` `0.057s`, `5_QuanLyCuaHang.py` `0.098s` (cold `0.789s–7.323s`) | **PASS** |
| **QA-21** | Backup Mốc 0 (`v4`) an toàn & không commit `data/` | `git ls-files data/` rỗng (sạch); `data/artifacts_m0_v4/` giữ đủ `metrics.json`, 4 `metrics/*.json`, 3 `predictions/*.parquet` (`ridge`, `lightgbm`, `catboost`) và `quantile_predictions.parquet` | **PASS** |
| **QA-22** | Vệ sinh cây Git trước code freeze / release | **Phát hiện nhỏ cần dọn trước `T040`:** 4 ảnh `docs/figures/error_*.png` đang modified (chưa commit), một số ảnh mới chưa track, và rác cục bộ untracked (`colab/`, `pytest-of-minhk/`, `.vscode/`, `src/models/tune_catboost_gpu.py`, vài file tên ký tự lạ). **Không dùng `git add .`**. | **PASS *(cần dọn trước tag)*** |

---

## 3. Bảng Đối chiếu Số liệu Trọng tâm (đã xác minh Parquet ↔ `metrics.json`)

| Mô hình (Mốc 3) | Feature Set | `CV 5-fold Mean ± Std` | `fold_1` RMSLE | `fold_2` RMSLE | `local_test` RMSLE | `local_test` MAE |
|---|---|---:|---:|---:|---:|---:|
| `seasonal_naive` | Baseline | — | `0.517619` | `0.521169` | `0.617040` | `96.5354` |
| `ridge` (`alpha=100,000`) | `X_base` (`v4`, 28) | `0.452666 ± 0.021848` | `0.422355` | `0.439657` | `0.520712` | `95.9411` |
| **`lightgbm` (Champion)** | **`X_base_v2` (`v2`, 40)** | **`0.396510 ± 0.000197`** | **`0.372823`** | **`0.401794`** | **`0.385849`** | **`57.0012`** |
| `catboost` | `X_base_v2` (`v2`, 40) | `0.399422 ± 0.000192` | `0.378198` | `0.408761` | `0.388156` | `60.2993` |

*(Ghi chú: `ablation_multiseed` LightGBM 3 seeds `[42, 100, 2026]`: `X_base_v2` = `0.396510 ± 0.000197`, `X_full_v2` = `0.396381 ± 0.000516`, `Δ = +0.000130 < max(0.0005, 0.000516)` → chọn `X_base_v2` theo Dual Occam's Razor.)*

---

## 4. Kết luận & Khuyến nghị bàn giao sang `T040`

- **Kết luận `T036` (`INT-02`):** **ĐẠT (`22/22` mục kiểm định đạt; `162/162` pytest PASS; `0` rò rỉ dữ liệu; `0` chặn non; `0%` quantile crossing; 6/6 trang Dashboard ổn định `< 0.5s` warm).**
- **3 lưu ý nhỏ cần ghi vào Báo cáo/Slide & dọn trước tag `v1.0-chang1`:**
  1. Ghi trung thực môi trường kiểm định là **`Python 3.13.1`** (khác spec `3.11`).
  2. Ghi trung thực độ phủ đuôi dưới của Quantile (`below_p10 = 14.87%` toàn cục, `CLEANING` `25.58%` dù đã tăng coverage `60.19% → 67.48%`).
  3. Commit có chọn lọc 4 ảnh `docs/figures/error_*.png` đã cập nhật + ảnh thuyết trình cần thiết, và dọn/không commit các thư mục rác cục bộ (`pytest-of-minhk/`, file tên ký tự lạ, `colab/`, `.vscode/`, `src/models/tune_catboost_gpu.py`).
