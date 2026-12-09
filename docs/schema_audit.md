# DE-02 · Kiểm định dữ liệu Kaggle

TV2 kiểm tra 7 CSV gốc trong `data/raw/` bằng Python 3.11.18 và DuckDB 1.5.6. Báo cáo chờ TV3 kiểm chéo. [Nguồn CSV trên Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

Chạy từ gốc repo sau khi cài `requirements.txt`.

```powershell
python data_pipeline/00_data_audit.py
```

## Số dòng, dung lượng và dải ngày

| File | Dòng dữ liệu | Dung lượng (byte) | Ngày đầu → ngày cuối | Số ngày phân biệt | Cột có NULL |
| --- | ---: | ---: | --- | ---: | --- |
| `train.csv` | 3.000.888 | 121.800.373 | 2013-01-01 → 2017-08-15 | 1.684 | 0 |
| `test.csv` | 28.512 | 1.022.269 | 2017-08-16 → 2017-08-31 | 16 | 0 |
| `sample_submission.csv` | 28.512 | 342.153 | — | — | 0 |
| `stores.csv` | 54 | 1.387 | — | — | 0 |
| `oil.csv` | 1.218 | 20.580 | 2013-01-01 → 2017-08-31 | 1.218 | `dcoilwtico` có 43 ô trống |
| `holidays_events.csv` | 350 | 22.309 | 2012-03-02 → 2017-12-26 | 312 | 0 |
| `transactions.csv` | 83.488 | 1.552.637 | 2013-01-01 → 2017-08-15 | 1.682 | 0 |

## Tên cột và kiểu dữ liệu

DuckDB nhận diện các cột theo đúng thứ tự dưới đây. Cả 7 file khớp thứ tự trong đặc tả.

| File | Cột và kiểu dữ liệu |
| --- | --- |
| `train.csv` | `id BIGINT`, `date DATE`, `store_nbr BIGINT`, `family VARCHAR`, `sales DOUBLE`, `onpromotion BIGINT` |
| `test.csv` | `id BIGINT`, `date DATE`, `store_nbr BIGINT`, `family VARCHAR`, `onpromotion BIGINT` |
| `sample_submission.csv` | `id BIGINT`, `sales DOUBLE` |
| `stores.csv` | `store_nbr BIGINT`, `city VARCHAR`, `state VARCHAR`, `type VARCHAR`, `cluster BIGINT` |
| `oil.csv` | `date DATE`, `dcoilwtico DOUBLE` |
| `holidays_events.csv` | `date DATE`, `type VARCHAR`, `locale VARCHAR`, `locale_name VARCHAR`, `description VARCHAR`, `transferred BOOLEAN` |
| `transactions.csv` | `date DATE`, `store_nbr BIGINT`, `transactions BIGINT` |

## Kết quả đối chiếu

### Doanh số và file dự báo

- `train.csv` thiếu 4 ngày trên lưới lịch, đều là 25/12 các năm 2013, 2014, 2015 và 2016. Có **939.130** dòng `sales = 0`, **0** dòng `sales < 0` và **0** dòng `sales` trống.
- `test.csv` có **16 ngày liên tiếp** ngay sau ngày cuối của train. Số dòng khớp `16 × 54 × 33 = 28.512`.
- `sample_submission.csv` có hai cột `id`, `sales` đúng thứ tự, cùng 28.512 dòng với test và **0 ID lệch theo vị trí**. Ba file train, test và mẫu nộp đều có **0 ID trống** và **0 dòng lặp ID** khi kiểm tra riêng từng file.

### Cửa hàng và ngày lễ

- Có **54 cửa hàng duy nhất**, loại A, B, C, D, E và cụm từ 1 đến 17.
- Có **22 thành phố** gồm Ambato, Babahoyo, Cayambe, Cuenca, Daule, El Carmen, Esmeraldas, Guaranda, Guayaquil, Ibarra, Latacunga, Libertad, Loja, Machala, Manta, Playas, Puyo, Quevedo, Quito, Riobamba, Salinas và Santo Domingo.
- Có **16 tỉnh** gồm Azuay, Bolivar, Chimborazo, Cotopaxi, El Oro, Esmeraldas, Guayas, Imbabura, Loja, Los Rios, Manabi, Pastaza, Pichincha, Santa Elena, Santo Domingo de los Tsachilas và Tungurahua.
- Có **19/19** tên lễ `Local` khớp nguyên văn với `city` và **4/4** tên `Regional` khớp nguyên văn với `state`. Phạm vi `National` có tên `Ecuador`. Có **0 tên địa phương lệch** cần ánh xạ riêng.
- Có **12** dòng `transferred=True`, **12** dòng `Transfer`, **5** dòng `Work Day` và **56** dòng `Event`.
- DE-05 cần lưu ý 7 nhóm có hai sự kiện cùng ngày và cùng phạm vi. `National / Ecuador` có các ngày 2012-12-24, 2012-12-31, 2014-12-26, 2016-05-01, 2016-05-07, 2016-05-08. `Local / Guayaquil` có ngày 2016-07-24.

### Giá dầu và giao dịch

- Dải ngày của `oil.csv` phủ cả train và test. Có **43/1.218** ngày có dòng nhưng giá trống (3,53%) và **486** ngày trong dải không có dòng, đều rơi vào cuối tuần. Script in danh sách ngày của từng nhóm. Ngày đầu **2013-01-01** có giá trống và chuỗi chưa có giá trước đó để `ffill`. DE-05 cần chốt cách xử lý đầu chuỗi theo quy tắc chống rò rỉ dữ liệu.
- Trong **90.936** cặp `(ngày, cửa hàng)` phân biệt của train, **83.488** cặp có dữ liệu giao dịch (**91,81%**). Ngày giao dịch cuối là **2017-08-15**, và có **0** ngày giao dịch trùng với test.
