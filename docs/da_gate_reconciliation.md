# Biên bản Đối chiếu Dashboard vs SQL Độc lập — DA-08 & DA Gate (GATE-2)

- **Dự án:** Store Sales Demand Intelligence (`SS-TSF-2026-V4`)
- **Phụ trách đối chiếu (`DA-08`):** TV2 | **Kiểm định độc lập (`QA-08`):** TV3
- **Đối tượng kiểm tra:** `dashboard/app.py`, `dashboard/pages/1_TongQuan.py` (`DA-06`), `dashboard/pages/2_KhuyenMai_Le.py` (`DA-07`)
- **Nguồn đối chứng độc lập:** Truy vấn trực tiếp trên bảng gốc tầng Gold (`gold.fact_sales_daily`, `gold.dim_date`, `gold.dim_store`, `gold.dim_product_family`, `gold.dim_holiday_store_daily`), **không** đọc lại các bảng `gold.mart_*`.
- **Quy ước chung:** Loại bỏ 4 ngày bổ sung lưới lịch (`is_missing_day = FALSE` — `1,684` ngày quan sát thực tế, `3,000,888` dòng); so sánh cùng đơn vị và làm tròn 2 chữ số thập phân.

---

## 1. Bảng Đối chiếu 10/10 Tổ hợp Kiểm tra (Dashboard vs SQL Độc lập)

| Ca | Trang | Bộ lọc thật | Chỉ số | Giá trị Dashboard | Truy vấn SQL Độc lập (`fact` + `dim`) | Giá trị SQL | Chênh lệch | Latency (`uncached`) | Kết luận |
|---:|---|---|---|---:|---|---:|---:|---:|---|
| **1** | Trang 1 | Toàn hệ thống (`2013-01-01`..`2017-08-15`, `54` CH, `33` ngành, `is_missing_day=FALSE`) | Tổng sales | `1,073,644,952.20` *(UI hiện tại `1,07 tỷ`)* | `SELECT SUM(sales) FROM gold.fact_sales_daily WHERE date_key BETWEEN '2013-01-01' AND '2017-08-15' AND NOT is_missing_day` | `1,073,644,952.20` | `0.00` | `0.057s` | **Đạt** |
| **2** | Trang 1 | Tháng `07/2017` (`2017-07-01`..`2017-07-31`, toàn chuỗi) | Lượng bán TB / ngày | `871,337.99` *(UI hiện tại `871.337,99`)* | `SELECT SUM(sales) / COUNT(DISTINCT date_key) FROM gold.fact_sales_daily WHERE date_key BETWEEN '2017-07-01' AND '2017-07-31' AND NOT is_missing_day` | `871,337.99` | `0.00` | `0.012s` | **Đạt** |
| **3** | Trang 1 | Một cửa hàng: `store_nbr = 44` (`2013-01-01`..`2017-08-15`) | Tổng sales cửa hàng | `62,087,553.25` | `SELECT SUM(sales) FROM gold.fact_sales_daily WHERE store_nbr = 44 AND NOT is_missing_day` | `62,087,553.25` | `0.00` | `0.028s` | **Đạt** |
| **4** | Trang 1 | Một ngành trong 1 tháng: `family = 'GROCERY I'`, `12/2016` (`2016-12-01`..`2016-12-31`) | Số cửa hàng trong phạm vi lọc | `54` | `SELECT COUNT(DISTINCT f.store_nbr) FROM gold.fact_sales_daily f JOIN gold.dim_product_family pf USING (family_id) WHERE f.date_key BETWEEN '2016-12-01' AND '2016-12-31' AND pf.family_name = 'GROCERY I' AND NOT f.is_missing_day` | `54` | `0` | `0.011s` | **Đạt** |
| **5** | Trang 1 | Một CH + một ngành: `store_nbr = 1`, `family = 'BEVERAGES'` (toàn kỳ) | Tỷ lệ dòng có khuyến mãi (%) | `60.51%` | `SELECT 100.0 * COUNT(*) FILTER (WHERE f.onpromotion > 0) / COUNT(*) FROM gold.fact_sales_daily f JOIN gold.dim_product_family pf USING (family_id) WHERE f.store_nbr = 1 AND pf.family_name = 'BEVERAGES' AND NOT f.is_missing_day` | `60.51%` | `0.00%` | `0.024s` | **Đạt** |
| **6** | Trang 2 | Ngành có đủ 2 nhóm promo: `family = 'GROCERY I'` (toàn kỳ, `54` CH) | Promo lift (%) | `+62.31%` | `SELECT 100.0 * (AVG(CASE WHEN f.onpromotion > 0 THEN f.sales END) / NULLIF(AVG(CASE WHEN f.onpromotion = 0 THEN f.sales END), 0) - 1) FROM gold.fact_sales_daily f JOIN gold.dim_product_family pf USING (family_id) WHERE pf.family_name = 'GROCERY I' AND NOT f.is_missing_day` | `+62.31%` | `0.00%` | `0.078s` | **Đạt** |
| **7** | Trang 2 | Ngành zero-sales cao tại 1 ô heatmap: `store_nbr = 1`, `family = 'BABY CARE'` | Tỷ lệ zero-sales ô heatmap (%) | `100.00%` | `SELECT 100.0 * COUNT(*) FILTER (WHERE f.sales = 0) / COUNT(*) FROM gold.fact_sales_daily f JOIN gold.dim_product_family pf USING (family_id) WHERE f.store_nbr = 1 AND pf.family_name = 'BABY CARE' AND NOT f.is_missing_day` | `100.00%` | `0.00%` | `0.024s` | **Đạt** |
| **8** | Trang 2 | Một CH trong khoảng có lễ: `store_nbr = 1`, năm `2016` (`2016-01-01`..`2016-12-31`) | Lượng bán TB nhóm `is_holiday_off` (`100`) | `236.21` | `SELECT AVG(f.sales) FROM gold.fact_sales_daily f LEFT JOIN gold.dim_holiday_store_daily h ON f.date_key = h.date_key AND f.store_nbr = h.store_nbr WHERE f.store_nbr = 1 AND f.date_key BETWEEN '2016-01-01' AND '2016-12-31' AND NOT f.is_missing_day AND COALESCE(h.is_holiday_off,0)=1 AND COALESCE(h.is_work_day,0)=0 AND COALESCE(h.is_event,0)=0` | `236.21` | `0.00` | `0.026s` | **Đạt** |
| **9a** | Trang 2 | Khoảng có `Work Day` & `Event`: Năm `2016` (`2016-01-01`..`2016-12-31`, toàn chuỗi) | Lượng bán TB cờ `is_work_day` (`010`) | `521.82` | `SELECT AVG(f.sales) FROM gold.fact_sales_daily f LEFT JOIN gold.dim_holiday_store_daily h USING (date_key, store_nbr) WHERE f.date_key BETWEEN '2016-01-01' AND '2016-12-31' AND NOT f.is_missing_day AND COALESCE(h.is_holiday_off,0)=0 AND COALESCE(h.is_work_day,0)=1 AND COALESCE(h.is_event,0)=0` | `521.82` | `0.00` | `0.139s` | **Đạt** |
| **9b** | Trang 2 | Khoảng có `Work Day` & `Event`: Năm `2016` (`2016-01-01`..`2016-12-31`, toàn chuỗi) | Lượng bán TB cờ `is_event` (`001`) | `479.86` | `SELECT AVG(f.sales) FROM gold.fact_sales_daily f LEFT JOIN gold.dim_holiday_store_daily h USING (date_key, store_nbr) WHERE f.date_key BETWEEN '2016-01-01' AND '2016-12-31' AND NOT f.is_missing_day AND COALESCE(h.is_holiday_off,0)=0 AND COALESCE(h.is_work_day,0)=0 AND COALESCE(h.is_event,0)=1` | `479.86` | `0.00` | `0.139s` | **Đạt** |
| **10** | Trang 1 & 2 | Ca biên: (a) ngày đơn `2016-12-25` (`is_missing_day=TRUE`); (b) ngành `BOOKS` (`0` promo) | Xử lý biên không lỗi / không chia `0` | T1: `0` dòng → `st.warning`; T2: `padded = 1,782` → `st.warning`; `BOOKS`: Lift = `—` (*Không có khuyến mãi*) | `SELECT COUNT(*) FROM gold.fact_sales_daily WHERE date_key='2016-12-25' AND is_missing_day` (= `1,782`); `BOOKS` `n_on` (= `0`) | T1: `0`; missing: `1,782`; `BOOKS n_on = 0` | `0` | `0.140s` | **Đạt** |

---

## 2. Kiểm tra lại sau khi đồng bộ DA-06 đến DA-09 · 13/12/2026

Đã chạy các truy vấn trong bảng bằng DuckDB local. Cả 10 tổ hợp khớp dữ liệu tính cho Dashboard khi làm tròn hai chữ số thập phân, gồm cả 9a và 9b. Kho local dùng Gold trực tiếp. Đường đọc Mart được kiểm tra riêng trên kho DuckDB tạm. Bảng đối chiếu dùng dấu chấm thập phân theo SQL. Thẻ KPI dùng dấu phẩy thập phân.

Một dòng quan sát đại diện cho một ngày × cửa hàng × ngành. Có 611.329 / 3.000.888 dòng khuyến mãi (20,37%). Nếu đếm ngày có ít nhất một dòng khuyến mãi, kết quả là 1.230 / 1.684 (73,04%). Ca 5 chỉ có một cửa hàng và một ngành nên hai cách tính trùng nhau. Ca T09 kiểm tra mẫu số toàn chuỗi.

Chạy `python -m pytest -q -s` từ thư mục gốc sau khi dựng kho và Parquet. Các tình huống dưới đây được nhóm trong `tests/test_dashboard.py` và kiểm tra giao diện trực tiếp.

| Ca | Kết quả | Bằng chứng |
|---|---|---|
| T01–02 | Đạt | Chuyển hai chiều giữ ngày, cửa hàng 40 và ngành đã chọn. |
| T03–04 | Đạt | Đặt lại khôi phục toàn chuỗi. Đi qua Trang 3 vẫn giữ lựa chọn lịch sử. |
| T05–06 | Đạt | Ngày 25/12/2016 trả cảnh báo. Bật thông tin 4 ngày bù, 7.128 dòng, KPI giữ nguyên. |
| T07 | Đạt | 14–15/07/2017, cửa hàng 40, BABY CARE hiển thị dấu gạch và giải thích nền bằng 0. |
| T08–10 | Đạt | BOOKS thiếu nhóm khuyến mãi, toàn chuỗi 20,37% dòng có khuyến mãi, GROCERY I chênh lệch +62,31%. |
| T11 | Đạt | Thử cả Gold và Mart trên kho tạm, có kiểm tra đổi nguồn. |
| T12–14 | Đạt | Trang 3 gắn nhãn giả lập. Bộ tệp mẫu hợp lệ đọc thành công. Thiếu tệp và thiếu y_pred đều báo lỗi. |
| T15 | Đạt | Một cửa hàng × ngành còn 16 quan sát. Bật so sánh toàn tập trả 8.640 quan sát giả lập. |
| T16 | Đạt | Từ chối P10 lớn hơn P90. |
| T17 | Đạt | Sidebar có một menu bốn liên kết. |
| T18 | Đạt | Thay file Parquet và đổi nguồn DuckDB tại cùng đường dẫn đều làm mới kết quả. |
| T19 | Đạt | AppTest đổi sang tháng 7/2017 và GROCERY I lần lượt mất 0,28 và 0,52 giây trong lượt đo local cuối, mục tiêu dưới 2 giây. |
| T20 | Đã kiểm tra | Đã mở trang chủ và cả ba trang trên trình duyệt. Kiểm tra bố cục laptop 1366 × 820 và trang chủ ở cửa sổ hẹp. |

## 3. Phạm vi nghiệm thu

Trang 3 hiện dùng dữ liệu giả lập. Kiểm tra đầu vào dùng tệp tạm theo cấu trúc v4. Cần đối chiếu lại với kết quả huấn luyện thật ở INT-01. **`QA-08` (TV3) và `QA-10` (TV1) đã được kiểm định độc lập và ký xác nhận Đạt ở Mục 4 và Mục 5 bên dưới.**

## Phụ lục · Kết quả gốc tại PR #18 trước khi đổi giao diện

### 2. Kiểm thử Giao diện Thực tế (`Streamlit AppTest`) & Hiệu năng Bộ lọc (`< 2s`)

Kiểm thử bằng `streamlit.testing.v1.AppTest` trực tiếp trên các trang Streamlit (xác nhận giao diện render không lỗi runtime và hoàn tất tiêu chí đo tốc độ tải trên Dashboard của `DA-05`):

1. **`dashboard/app.py` (Trang chủ):** Render thành công trong `4.519s` (cold start); hiển thị `54` cửa hàng, `33` ngành hàng, `2013-01-01 → 2017-08-15`, Tổng Doanh số `1.07 tỷ` (đọc từ `gold.mart_store_profile` & `gold.mart_kpi_daily`).
2. **`dashboard/pages/1_TongQuan.py` (Trang 1):**
   - Tải ban đầu: `2.770s` → Tổng Doanh số `1.07 tỷ`, Doanh số TB/Ngày hoạt động `637,556.4`, Số Cửa hàng Hoạt động `54`, Tỷ lệ Phủ Khuyến mãi `20.37%`.
   - Đổi bộ lọc sang tháng `07/2017`: **`0.218s`** (`< 2.0s`) → Tổng Doanh số `27.01 triệu`, Doanh số TB/Ngày `871,338.0`, Số CH `54`, Tỷ lệ Phủ KM `42.31%`.
   - Đổi bộ lọc sang ngày biên `2016-12-25`: hiển thị cảnh báo hợp lệ (`st.warning`), `0` exception.
3. **`dashboard/pages/2_KhuyenMai_Le.py` (Trang 2):**
   - Tải ban đầu: `1.151s` → Dòng quan sát `3,000,888`, Dòng có khuyến mãi `20.37%`, Chênh lệch gộp `+618.94%`, Dòng bán bằng `0` `31.30%`.
   - Đổi bộ lọc sang `GROCERY I`: **`0.242s`** (`< 2.0s`) → Dòng quan sát `90,936`, Có KM `62.56%`, Chênh lệch gộp `+62.31%`, Bán bằng `0` `8.06%`.
   - Đổi bộ lọc sang `BOOKS` (`0` dòng promo): render sạch không lỗi, hiển thị `"—"` với chú thích `"Không có khuyến mãi"`.

---

### 3. Kết luận DA-08 & Trạng thái DA Gate

* **Kết quả đối chiếu:** **10/10 tổ hợp kiểm tra khớp 100%** (`Chênh lệch = 0`) giữa Dashboard (`1_TongQuan.py`, `2_KhuyenMai_Le.py`) và truy vấn SQL độc lập trực tiếp từ bảng `gold.fact_sales_daily` + các bảng `gold.dim_*`.
* **Quy ước & Toàn vẹn:** Cả hai phía đều lọc nhất quán `NOT is_missing_day`, không bị fan-out khi join ngày lễ theo `(date_key, store_nbr)`, xử lý an toàn ca biên không có mẫu số hoặc chỉ có ngày đóng cửa.
* **Tốc độ phản hồi:** Toàn bộ thao tác lọc thực tế trên UI Streamlit (`0.218s` – `0.242s`) và truy vấn DuckDB chưa cache (`0.011s` – `0.140s`) đều **dưới 2 giây**, đáp ứng trọn vẹn cả `DA-05` lẫn `DA-08`.
* **Đề xuất:** Đủ điều kiện gửi **TV3** kiểm định độc lập **`QA-08`** trên Excel v4 và chuẩn bị chốt **GATE-2 (DA Gate)** (sau khi hoàn tất `DA-09` & `QA-10`).

---

## 4. Xác nhận Kiểm định Độc lập `QA-08` (`TV3`) trên `gold.mart_*` (2026-12-13)

Sau khi materialize đầy đủ 3 bảng `gold.mart_kpi_daily` (`3,008,016` dòng), `gold.mart_store_profile` (`54` dòng), `gold.mart_promo_impact` (`239,378` dòng) từ `data_pipeline/04_da_marts.sql` vào `data/warehouse/store_sales.duckdb`, **TV3** đã đối chiếu trực tiếp truy vấn đọc Mart của Trang 1 (`daily_sales` trong `dashboard/common/data.py` & `1_TongQuan.py`; trước PR #19 là `load_overview_data`) với truy vấn SQL độc lập từ `gold.fact_sales_daily` + `gold.dim_product_family`:

| Ca (`QA-08`) | Bộ lọc (`exclude_missing = True`) | `using_marts` | Tổng Sales (Mart vs SQL) | Doanh số TB/Ngày (Mart vs SQL) | Phủ Promo % (Mart vs SQL) | Chênh lệch | Kết luận |
|---|---|---|---:|---:|---:|---:|---|
| **A** | Toàn hệ thống (`2013-01-01..2017-08-15`) | `True` | `1,073,644,952.20` | `637,556.38` | `20.37%` | `0.00` | **Đạt** |
| **B** | Một cửa hàng: `store_nbr = 44` | `True` | `62,087,553.25` | `36,869.09` | `25.57%` | `0.00` | **Đạt** |
| **C** | Ngành biên 0 promo: `BOOKS` | `True` | `6,438.00` | `3.82` | `0.00%` | `0.00` | **Đạt** |
| **D** | Ngành có dấu phẩy: `LIQUOR,WINE,BEER` | `True` | `7,746,640.00` | `4,600.14` | `19.70%` | `0.00` | **Đạt** |

- **Ký duyệt `QA-08` (`TV3`):** **Đã xác nhận Đạt (`0.00` chênh lệch)** — Ngày `2026-12-13`.

---

## 5. Xác nhận Kiểm định Độc lập `QA-10` (`TV1`) cho Trang 3 (`DA-09`) — 2026-12-13

Kiểm định độc lập trên `dashboard/pages/3_DuBao_ML_SafetyStock.py`:
- **Hợp đồng Schema Mục 2.4:** Khớp 100% qua `validate_metrics_schema` (`champion_model`, `models`, `ablation_multiseed`, `quantile`) và `validate_predictions(..., quantiles=True)` trong `dashboard/common/forecast.py` (trước PR #19 là `validate_quantile_schema`: `split_name`, `date`, `store_nbr`, `family`, `y_true`, `p10`, `p50`, `p90`).
- **Fallback MOCK & Tính đơn điệu phân vị:** Tự động sinh dữ liệu MOCK trong bộ nhớ khi chưa có `metrics.json` / `quantile_predictions.parquet` (không commit file mock `.parquet` lên Git), hiển thị cảnh báo `st.info` rõ ràng; kiểm chứng `generate_mock_artifacts()` trên `25,920` dòng (`local_test`, `fold_2`, `fold_1`) đạt `0 <= p10 <= p50 <= p90` trên **100%** số dòng (`0` vi phạm).
- **Runtime (`Streamlit AppTest`):** `0` exception, thời gian tải ấm `0.311s` (`< 2.0s`).
- **Ký duyệt `QA-10` (`TV1`):** **Đã xác nhận Đạt** — Ngày `2026-12-13`.

