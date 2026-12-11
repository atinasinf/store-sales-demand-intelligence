# Quy ước Kỹ thuật & Git — Dự án Store Sales Demand Intelligence (`SS-TSF-2026-V4`)

Tài liệu này khóa các quy ước dùng chung cho toàn bộ thành viên (**TV1, TV2, TV3**) xuyên suốt 4 giai đoạn (DE → DA → DS → App/QA).

---

## 1. Quy tắc Git & Sở hữu tệp 1-1

1. **Không push trực tiếp lên `main`:** Mọi thay đổi bắt buộc phát triển trên nhánh riêng theo thành viên/task (ví dụ `feature/tv1-*`, `tv2-gd1-*`, `VT3-GD1`) và gộp vào `main` qua Pull Request có Peer Review.
2. **Tuân thủ sở hữu tệp 1-1:** Mỗi tệp mã nguồn trong `data_pipeline/`, `src/features/`, `src/models/`, `tests/`, `docs/` chỉ do 1 thành viên phụ trách chính theo bảng phân công — tuyệt đối không ghi đè tệp của thành viên khác khi chưa thống nhất.
3. **Không commit dữ liệu nặng & môi trường ảo:** Thư mục `/data/` (`data/raw/*`, `data/warehouse/*.duckdb`, `data/artifacts/*.parquet`), `.venv/`, `.pytest_cache/`, `__pycache__/` phải được bỏ qua bởi `.gitignore`.

---

## 2. Quy ước Mã nguồn Python & SQL (Medallion Architecture)

- **Môi trường:** Python `3.11` với các phiên bản thư viện khóa cứng tại `requirements.txt` (không tự ý thêm stack Chặng 2 như Airflow, dbt, MLflow, PyTorch vào nhánh Chặng 1).
- **Kiến trúc 3 tầng trong DuckDB (`data/warehouse/store_sales.duckdb`):**
  - **Bronze (`bronze.*`):** Nạp nguyên trạng 1-1 từ 6 CSV (`train`, `test`, `stores`, `oil`, `holidays_events`, `transactions`), chỉ thêm `_ingested_at`; cấm lọc dòng hay sửa giá trị.
  - **Silver (`silver.*`):** Làm sạch kiểu dữ liệu (`DATE`, `INTEGER`, `DOUBLE`, `VARCHAR`), tạo lưới ngày liên tục (`generate_series`), kiểm tra khóa ngoại & ràng buộc miền giá trị.
  - **Gold (`gold.*`):** Tổ chức theo mô hình Star Schema (1 Fact `gold.fact_sales_daily` + 5 Dim), đảm bảo unique grain trước khi xuất `data/artifacts/ml_base_dataset.parquet` (nén `ZSTD`).
- **Tính lũy đẳng (Idempotency):** Toàn bộ script SQL/Python nạp kho phải dùng `CREATE OR REPLACE TABLE` / `CREATE SCHEMA IF NOT EXISTS` để chạy lại nhiều lần không trùng dòng.

---

## 3. Cấu hình Tập trung (`config/config.yaml`)

Mọi tham số lõi phải đọc từ `config/config.yaml`, không hard-code rải rác:
- `project.id`: `"SS-TSF-2026-V4"`
- `forecast.horizon`: `16` ngày
- `forecast.lags`: `[16, 21, 28, 35]`
- `forecast.rolling_windows`: `[7, 14, 28]` (tính trên `y.shift(16)`)
- `project.random_seed`: `42` (`ablation_seeds: [42, 100, 2026]`)
- `splits`: `fold_1`, `fold_2`, `local_test`, `kaggle_forecast` — mỗi khối đúng 16 ngày liên tiếp.

---

## 4. Kỷ luật Chống Rò rỉ Dữ liệu (Anti-Leakage Rules)

1. **Giá dầu (`oil`):** Chỉ dùng forward-fill (`ffill`) theo trục thời gian tăng dần; **cấm** dùng `bfill` ở phần thân chuỗi (trừ ngày đầu tiên nếu khởi đầu là `NULL`).
2. **Ngày lễ (`holidays_events`):** Loại bỏ `transferred = TRUE`, giữ `type = 'Transfer'`, map theo đúng cấp `National` / `Regional (state)` / `Local (city)` và gom về đúng grain `(date, store_nbr)` với 3 cờ độc lập (`is_holiday_off`, `is_work_day`, `is_event`).
3. **Biến bị cấm tại ngày dự báo `d`:** Cấm đưa `transactions_day(d)` và `is_anomaly_day(d)` làm feature đầu vào cho mô hình ML; cấm mọi `lag < 16` hoặc rolling không dịch tối thiểu `16` bước.
4. **Học không giám sát & chuẩn hóa theo từng fold:** `IsolationForest`, `KMeans` (`ml_cluster_id`), và các `Scaler` chỉ được fit trên tập `Train` của từng fold.

---

## 5. Kiểm thử & Cổng Chất lượng (Gates)

- **DE Gate (GATE-1):** Chạy `pytest -v tests/test_data_quality.py` phải đạt 100% `PASSED` (unique grain, `sales >= 0`, `0 NULL` giá dầu, bảo toàn `SUM(sales)` Bronze–Silver–Gold, 0 fan-out khi join lễ, khớp số dòng Parquet).
- **DS Anti-Leakage Gate:** Chạy `pytest -v tests/test_no_leakage.py` (bao gồm kiểm tra thứ tự ngày và Perturbation Test) trước khi chốt kết quả mô hình.
