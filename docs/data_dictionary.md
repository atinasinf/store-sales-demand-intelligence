# Data Dictionary — `ml_base_dataset.parquet` (DE-08)

- **Project:** Store Sales Demand Intelligence (`SS-TSF-2026-V4`)
- **Artifact Path:** `data/artifacts/ml_base_dataset.parquet`
- **Generator Script:** `data_pipeline/03b_export_ml_base.py`
- **Format & Compression:** Apache Parquet (`ZSTD`)
- **Size & Shape (Verified):** `3,008,016` rows × `26` columns | `7.38 MB` | `pandas.read_parquet()` ~`3.72s` (`< 5s`)
- **Grain:** `(date, store_nbr, family)` — 1 dòng duy nhất cho mỗi cặp `(cửa hàng, ngành hàng)` mỗi ngày (`1,688` ngày liên tục `2013-01-01`..`2017-08-15` × `54` cửa hàng × `33` ngành hàng).

---

## 1. Anti-Leakage Boundary Notes

1. **Không tính trước đặc trưng tổng hợp toàn tập:** File Parquet này chỉ chứa các cột gốc đã làm sạch và nối 1:N từ Star Schema tầng Gold (`gold.fact_sales_daily` + 5 bảng `gold.dim_*`). Không chứa giá trị trung bình nhóm, `StandardScaler`, nhãn cụm `K-Means`, hay điểm bất thường `Isolation Forest` — các bước này bắt buộc thực hiện theo từng fold Train ở GĐ3 (`src/features/`).
2. **Quy định bắt buộc đối với `transactions_day`:** Cột `transactions_day` được giữ lại ở tầng cơ sở để phục vụ đối chiếu và kiểm tra toàn vẹn dữ liệu, nhưng `transactions.csv` kết thúc tại ngày cuối `train.csv` (`2017-08-15`, không tồn tại ở `test.csv`). Do đó **cấm** dùng `transactions_day` tại ngày `d` làm biến đầu vào cho mô hình dự báo (bị loại bỏ trong `features_base.py`).
3. **Các cột ngày lễ:** Khi `LEFT JOIN gold.dim_holiday_store_daily`, mọi ngày không có sự kiện lễ được điền `0` bằng `COALESCE(..., 0)`, giữ tách biệt 3 nhóm tín hiệu (`is_holiday_off`, `is_work_day`, `is_event`).

---

## 2. Schema Definition (26 Columns)

| # | Column | DuckDB / Parquet Type | Source Table | Nullable | Description |
|---:|---|---|---|---|---|
| 1 | `date` | `DATE` | `gold.fact_sales_daily` | No | Ngày giao dịch (`date_key`, liên tục không khuyết ngày). |
| 2 | `store_nbr` | `INTEGER` | `gold.fact_sales_daily` | No | Mã định danh cửa hàng (`1..54`). |
| 3 | `family` | `VARCHAR` (STRING) | `gold.dim_product_family` | No | Tên nhóm ngành hàng (`family_name`, 33 ngành hàng). |
| 4 | `sales` | `DOUBLE` | `gold.fact_sales_daily` | No | Doanh số bán hàng (`>= 0.0`, giữ nguyên các ngày `0.0`). |
| 5 | `onpromotion` | `INTEGER` | `gold.fact_sales_daily` | No | Số lượng mặt hàng đang khuyến mãi trong nhóm tại cửa hàng vào ngày `date`. |
| 6 | `transactions_day` | `INTEGER` | `gold.fact_sales_daily` | Yes (`252,912` NULL) | Tổng lượt hóa đơn toàn cửa hàng trong ngày `date` (**CẤM dùng làm feature ML tại ngày `d`**). |
| 7 | `is_missing_day` | `BOOLEAN` | `gold.fact_sales_daily` | No | Cờ đánh dấu ngày được bổ sung khi tạo lưới lịch liên tục (vd: `25/12`). |
| 8 | `year` | `INTEGER` | `gold.dim_date` | No | Năm dương lịch của `date`. |
| 9 | `quarter` | `INTEGER` | `gold.dim_date` | No | Quý trong năm (`1..4`). |
| 10 | `month` | `INTEGER` | `gold.dim_date` | No | Tháng trong năm (`1..12`). |
| 11 | `day` | `INTEGER` | `gold.dim_date` | No | Ngày trong tháng (`1..31`). |
| 12 | `day_of_week` | `INTEGER` | `gold.dim_date` | No | Thứ trong tuần theo chuẩn ISO (`1` = Thứ Hai .. `7` = Chủ Nhật). |
| 13 | `is_weekend` | `INTEGER` | `gold.dim_date` | No | Cờ cuối tuần (`1` nếu Thứ Bảy hoặc Chủ Nhật, ngược lại `0`). |
| 14 | `day_of_year` | `INTEGER` | `gold.dim_date` | No | Số thứ tự ngày trong năm (`1..366`). |
| 15 | `is_payday_cycle` | `INTEGER` | `gold.dim_date` | No | Cờ chu kỳ trả lương tại Ecuador (`1` nếu ngày `15` hoặc ngày cuối tháng, ngược lại `0`). |
| 16 | `city` | `VARCHAR` (STRING) | `gold.dim_store` | No | Thành phố đặt cửa hàng (22 thành phố). |
| 17 | `state` | `VARCHAR` (STRING) | `gold.dim_store` | No | Bang/tỉnh đặt cửa hàng (16 bang). |
| 18 | `store_type` | `VARCHAR` (STRING) | `gold.dim_store` | No | Hạng cửa hàng theo phân loại gốc Kaggle (`A..E`). |
| 19 | `orig_cluster_kaggle` | `INTEGER` | `gold.dim_store` | No | Mã cụm cửa hàng có sẵn của Kaggle (`1..17`), tách biệt với `ml_cluster_id` ở GĐ3. |
| 20 | `dcoilwtico_ffill` | `DOUBLE` | `gold.dim_oil_daily` | No | Giá dầu thô WTI theo ngày đã làm sạch bằng forward-fill (`0` NULL). |
| 21 | `is_holiday_off` | `INTEGER` | `gold.dim_holiday_store_daily` | No | Cờ ngày nghỉ lễ áp dụng cho cửa hàng (`Holiday`, `Transfer`, `Bridge`, `Additional` và `transferred=False`), `0` nếu ngày thường. |
| 22 | `is_national_holiday` | `INTEGER` | `gold.dim_holiday_store_daily` | No | Cờ nghỉ lễ cấp Quốc gia (`1`/`0`). |
| 23 | `is_regional_holiday` | `INTEGER` | `gold.dim_holiday_store_daily` | No | Cờ nghỉ lễ cấp Bang khớp `stores.state` (`1`/`0`). |
| 24 | `is_local_holiday` | `INTEGER` | `gold.dim_holiday_store_daily` | No | Cờ nghỉ lễ cấp Thành phố khớp `stores.city` (`1`/`0`). |
| 25 | `is_work_day` | `INTEGER` | `gold.dim_holiday_store_daily` | No | Cờ ngày làm bù cuối tuần (`type = 'Work Day'`), tách độc lập với `is_holiday_off` (`1`/`0`). |
| 26 | `is_event` | `INTEGER` | `gold.dim_holiday_store_daily` | No | Cờ sự kiện đặc biệt (`type = 'Event'`), tách độc lập với `is_holiday_off` (`1`/`0`). |

---

## 3. Verification Checklist (DE-08)

Chạy kiểm định sau khi `DE-07` (`03a_gold_star_schema.sql`) đã tạo xong schema `gold.*` trong `data/warehouse/store_sales.duckdb`:

```powershell
.\.venv\Scripts\python.exe data_pipeline\03b_export_ml_base.py
```

Tiêu chí đạt chuẩn:
- Thời gian đọc lại `ml_base_dataset.parquet` bằng `pandas.read_parquet` `< 5` giây.
- `len(df) == SELECT COUNT(*) FROM gold.fact_sales_daily` (không mất dòng, không fan-out khi JOIN).
- Đầy đủ 26 cột khớp đúng tên và kiểu dữ liệu ở bảng trên.
