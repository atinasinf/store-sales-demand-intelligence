# Schema Audit Report (DE-02)

- **Project:** Store Sales Demand Intelligence (`SS-TSF-2026-V4`)
- **Audit Script:** `data_pipeline/00_data_audit.py`
- **Engine:** DuckDB `1.5.6` (`read_csv_auto(..., header=True)`)
- **Source Directory:** `data/raw/` (7/7 Kaggle CSV files verified)

---

## 1. Dataset Overview

| File | Rows | Size (MB) |
|---|---:|---:|
| `train.csv` | 3,000,888 | 116.1579 |
| `test.csv` | 28,512 | 0.9749 |
| `sample_submission.csv` | 28,512 | 0.3263 |
| `stores.csv` | 54 | 0.0013 |
| `oil.csv` | 1,218 | 0.0196 |
| `holidays_events.csv` | 350 | 0.0213 |
| `transactions.csv` | 83,488 | 1.4807 |

---

## 2. Schema Information

Kiểu dữ liệu dưới đây được DuckDB `read_csv_auto` nhận diện trực tiếp từ tệp CSV gốc:

### `train.csv`
| Column | Type |
|---|---|
| `id` | `BIGINT` |
| `date` | `DATE` |
| `store_nbr` | `BIGINT` |
| `family` | `VARCHAR` |
| `sales` | `DOUBLE` |
| `onpromotion` | `BIGINT` |

### `test.csv`
| Column | Type |
|---|---|
| `id` | `BIGINT` |
| `date` | `DATE` |
| `store_nbr` | `BIGINT` |
| `family` | `VARCHAR` |
| `onpromotion` | `BIGINT` |

### `sample_submission.csv`
| Column | Type |
|---|---|
| `id` | `BIGINT` |
| `sales` | `DOUBLE` |

### `stores.csv`
| Column | Type |
|---|---|
| `store_nbr` | `BIGINT` |
| `city` | `VARCHAR` |
| `state` | `VARCHAR` |
| `type` | `VARCHAR` |
| `cluster` | `BIGINT` |

### `oil.csv`
| Column | Type |
|---|---|
| `date` | `DATE` |
| `dcoilwtico` | `DOUBLE` |

### `holidays_events.csv`
| Column | Type |
|---|---|
| `date` | `DATE` |
| `type` | `VARCHAR` |
| `locale` | `VARCHAR` |
| `locale_name` | `VARCHAR` |
| `description` | `VARCHAR` |
| `transferred` | `BOOLEAN` |

### `transactions.csv`
| Column | Type |
|---|---|
| `date` | `DATE` |
| `store_nbr` | `BIGINT` |
| `transactions` | `BIGINT` |

---

## 3. Date Range

| File | `MIN(date)` | `MAX(date)` | Distinct Dates | Calendar Span (Days) | Missing Calendar Days |
|---|---|---|---:|---:|---:|
| `train.csv` | `2013-01-01` | `2017-08-15` | 1,684 | 1,688 | 4 |
| `test.csv` | `2017-08-16` | `2017-08-31` | 16 | 16 | 0 |
| `oil.csv` | `2013-01-01` | `2017-08-31` | 1,218 | 1,704 | 486 |
| `holidays_events.csv` | `2012-03-02` | `2017-12-26` | 312 | 2,126 | 1,814 |
| `transactions.csv` | `2013-01-01` | `2017-08-15` | 1,682 | 1,688 | 6 |

**Chi tiết ngày khuyết lịch:**
- `train.csv` thiếu đúng **4 ngày Giáng Sinh**: `2013-12-25`, `2014-12-25`, `2015-12-25`, `2016-12-25`. Với 54 cửa hàng × 33 ngành hàng (`1,684 × 54 × 33 = 3,000,888` dòng), tầng Silver (`DE-04`) cần tạo lưới ngày liên tục 1,688 ngày và gắn cờ `is_missing_day = TRUE` cho 4 ngày này.
- `test.csv` phủ liên tục đúng **16 ngày** ngay sau `train.csv` (`2017-08-16` đến `2017-08-31`, `16 × 54 × 33 = 28,512` dòng).
- `transactions.csv` thiếu **6 ngày**: `2013-12-25`, `2014-12-25`, `2015-12-25`, `2016-01-01`, `2016-01-03`, `2016-12-25`.
- `oil.csv` phủ toàn bộ dải `train` + `test` (`2013-01-01` đến `2017-08-31`), thiếu 486 ngày cuối tuần/ngày sàn nghỉ giao dịch.

---

## 4. Null Analysis

| File | Columns Checked | NULL Count | Notes |
|---|---|---:|---|
| `train.csv` | `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion` | 0 (0.0000%) | Không có NULL ở bất kỳ cột nào |
| `test.csv` | `id`, `date`, `store_nbr`, `family`, `onpromotion` | 0 (0.0000%) | Không có NULL ở bất kỳ cột nào |
| `sample_submission.csv` | `id`, `sales` | 0 (0.0000%) | Không có NULL |
| `stores.csv` | `store_nbr`, `city`, `state`, `type`, `cluster` | 0 (0.0000%) | 54 cửa hàng đầy đủ thông tin |
| `oil.csv` | `date` | 0 (0.0000%) | — |
| `oil.csv` | `dcoilwtico` | **43 (3.5304%)** | Có 43 dòng NULL bên trong file CSV (ngoài 486 ngày không có bản ghi) |
| `holidays_events.csv` | `date`, `type`, `locale`, `locale_name`, `description`, `transferred` | 0 (0.0000%) | Không có NULL |
| `transactions.csv` | `date`, `store_nbr`, `transactions` | 0 (0.0000%) | Không có NULL |

---

## 5. Data Quality Issues

- **Negative `sales` / `onpromotion` / `transactions`:** `0` dòng âm (`neg_sales = 0`, `neg_promo = 0`, `neg_tx = 0`).
- **Zero-inflated `sales` (`train.csv`):** Có **939,130 dòng** có `sales = 0` (**31.30%** tổng số dòng). Cần giữ nguyên toàn bộ trong tầng Silver/Gold.
- **Duplicate keys & `id`:** `0` trùng lặp khóa chính trên tất cả các bảng (`train`: `(date, store_nbr, family)` và `id`; `test`: `(date, store_nbr, family)` và `id`; `stores`: `store_nbr`; `oil`: `date`; `transactions`: `(date, store_nbr)`). Không có `store_nbr` mồ côi (`orphan_store = 0`).
- **Missing dates:** `train.csv` khuyết 4 ngày `25/12` (2013–2016), bắt buộc nội suy lưới ngày liên tục ở `DE-04` trước khi tính `lag` và `rolling` ở GĐ3.
- **Oil NULL & ngày đầu chuỗi:** Khi trải trên khung 1,704 ngày (`2013-01-01`..`2017-08-31`), tổng số ngày thiếu/NULL là **529 ngày** (`486` ngày khuyết + `43` dòng NULL). Đáng chú ý, ngày đầu tiên **`2013-01-01` có `dcoilwtico = NaN`** (`2013-01-02 = 93.14`). Do đó `DE-05` dùng `ffill` từ `2013-01-02` trở đi và chỉ điền ngoại lệ ngày đầu `2013-01-01` bằng giá hợp lệ đầu tiên (`93.14`), tuyệt đối không `bfill` cho bất kỳ ngày nào sau đó. (`min_oil = 26.19`, `max_oil = 110.62`, `non_pos_oil = 0`).
- **`transactions.csv` so với dải thời gian `train` / `test`:** `0` dòng nằm ngoài khoảng `train.csv` (`outside_train_range = 0`) và `0` dòng trong khoảng `test.csv` (`inside_test_range = 0`). Xác nhận `transactions(d)` chỉ tồn tại ở quá khứ, **cấm** dùng trực tiếp tại ngày `d` làm feature ML.
- **Bất thường trong `holidays_events.csv` (350 dòng, `exact_dup_rows = 0`):**
  - Phân bố `(type, locale, transferred)`:
    - `Holiday` (`transferred = True`): **12 dòng** (8 `National`, 4 `Local`) — ngày lễ gốc đã bị dời, thực chất là ngày làm việc bình thường; phải loại bỏ ở `DE-05`.
    - `Transfer` (`transferred = False`): **12 dòng** (8 `National`, 4 `Local`) — ngày nghỉ bù thực tế; phải giữ lại vào cờ nghỉ lễ `is_holiday_off`.
    - `Holiday` (`transferred = False`): **209 dòng** (52 `National`, 24 `Regional`, 133 `Local`).
    - `Additional` (`transferred = False`): **51 dòng** (40 `National`, 11 `Local`).
    - `Bridge` (`transferred = False`): **5 dòng** (`National`).
    - `Work Day` (`transferred = False`): **5 dòng** (`National`) — ngày làm bù; phải tách riêng cờ `is_work_day`.
    - `Event` (`transferred = False`): **56 dòng** (`National`) — sự kiện đặc biệt; phải tách riêng cờ `is_event`.
  - Trùng ngày / nguy cơ fan-out: Có **31 ngày** xuất hiện nhiều hơn 1 dòng trong `holidays_events.csv` (tối đa **4 dòng/ngày**). Sau khi lọc `transferred = FALSE` và ánh xạ xuống cấp cửa hàng, có **349 cặp `(date, store_nbr)`** nhận **2 sự kiện hoạt động cùng ngày**. Vì vậy `DE-05` bắt buộc `GROUP BY date, store_nbr` để đảm bảo 1 dòng duy nhất/(date, store_nbr).

---

## 6. Locale Mapping Validation

Đối chiếu toàn bộ các giá trị `(locale, locale_name)` trong `holidays_events.csv` với `stores.csv` (54 cửa hàng, 22 thành phố, 16 bang, 5 `type`, 17 `cluster`):

| `locale` | Mapping Rule | Distinct `locale_name` | Total Rows | Active Rows (`transferred=False`) | Status |
|---|---|---:|---:|---:|---|
| `National` | Áp dụng cho tất cả 54 cửa hàng | 1 (`Ecuador`) | 174 | 166 | `NATIONAL` |
| `Regional` | Khớp `stores.state` | 4 (`Cotopaxi`, `Imbabura`, `Santa Elena`, `Santo Domingo de los Tsachilas`) | 24 | 24 | `MATCH_STATE` |
| `Local` | Khớp `stores.city` | 19 (`Ambato`, `Cayambe`, `Cuenca`, `El Carmen`, `Esmeraldas`, `Guaranda`, `Guayaquil`, `Ibarra`, `Latacunga`, `Libertad`, `Loja`, `Machala`, `Manta`, `Puyo`, `Quevedo`, `Quito`, `Riobamba`, `Salinas`, `Santo Domingo`) | 152 | 142 | `MATCH_CITY` |
| **`CHECK_MISMATCH`** | Không khớp `city`/`state` | **0** | **0** | **0** | **Không phát hiện sai chính tả** |

> Ghi chú: Trong `stores.csv` có 22 thành phố và 16 bang, trong đó 19 thành phố và 4 bang xuất hiện trong `holidays_events.csv`, toàn bộ đều khớp chính tả 100% với `stores.city` và `stores.state`.

---

## 7. Sample Submission Validation

- **Columns:** `['id', 'sales']` (đúng 2 cột chuẩn).
- **Row count:** `test.csv` = **28,512** dòng | `sample_submission.csv` = **28,512** dòng (khớp đúng dự kiến 16 ngày × 54 cửa hàng × 33 ngành hàng).
- **ID integrity & order:**
  - `dup_id` = **0**
  - `missing_in_sub` = **0**
  - `extra_in_sub` = **0**
  - `positional_order_mismatch` = **0** (khớp 1-1 cả tập hợp `id` lẫn thứ tự từng dòng với `test.csv`).
- **Placeholder `sales` values:** Toàn bộ 28,512 dòng có giá trị `0.0` (`min = 0.0`, `max = 0.0`, `distinct = 1`).

---

## 8. Conclusion

Dữ liệu đầu vào từ Kaggle (7 tệp CSV) **đầy đủ, toàn vẹn khóa và sẵn sàng cho bước nạp tầng Bronze (`DE-03`)**. Các điểm bắt buộc xử lý ở tầng Silver (`DE-04`, `DE-05`, `DE-06`):

1. **Tạo lưới ngày liên tục ở `DE-04` (`02a_silver_sales.sql`):** Bù 4 ngày `25/12` bị khuyết (`2013`–`2016`) với `sales = 0.0`, `onpromotion = 0`, `is_missing_day = TRUE`; giữ nguyên 939,130 dòng `sales = 0` thực tế.
2. **Làm sạch giá dầu ở `DE-05` (`02b_silver_oil_holidays.sql`):** Trải lưới 1,704 ngày (`2013-01-01`..`2017-08-31`), dùng `ffill` để điền 529 ngày thiếu/NULL, và xử lý riêng ngày đầu `2013-01-01` (`NaN`) bằng giá trị `2013-01-02` (`93.14`) mà không `bfill` bất kỳ ngày nào khác.
3. **Chuẩn hóa ngày lễ cấp cửa hàng ở `DE-05`:** Loại 12 dòng `transferred = True`, giữ `Transfer`/`Holiday`/`Bridge`/`Additional` vào `is_holiday_off`, tách riêng `is_work_day` (5 dòng) và `is_event` (56 dòng), join theo `National` / `Regional` (`state`) / `Local` (`city`) (đã xác nhận 0 lỗi chính tả), và `GROUP BY date, store_nbr` để triệt tiêu trùng lặp trên 349 cặp `(date, store_nbr)` có 2 sự kiện.
4. **Ràng buộc `transactions.csv` ở `DE-06` & GĐ3:** Dữ liệu kết thúc tại `2017-08-15` (0 dòng trong `test.csv`), chỉ dùng phục vụ EDA/DA và **cấm** dùng trực tiếp tại ngày `d` trong tập đặc trưng ML.
