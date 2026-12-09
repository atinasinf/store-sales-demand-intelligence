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

- `train.csv` thiếu **4 ngày**, đều là 25/12 từ 2013 đến 2016. **DE-04** bổ sung các ngày này vào lưới lịch và đánh dấu `is_missing_day`.
- Có **939.130** dòng doanh số bằng 0, **0** dòng âm và **0** dòng trống. **DE-04** giữ nguyên các dòng doanh số bằng 0.
- `test.csv` có đủ **16 ngày liên tiếp** sau train, với `16 × 54 × 33 = 28.512` dòng. Mẫu nộp có hai cột `id`, `sales` đúng thứ tự và khớp ID từng dòng với test. ID trong từng file train, test và mẫu nộp đều đầy đủ và duy nhất. Có thể dùng trực tiếp.

### Cửa hàng và ngày lễ

- Có **54 cửa hàng** tại **22 thành phố** và **16 tỉnh**, với loại A đến E và cụm 1 đến 17. **DE-06** chuẩn hóa tên cột loại và cụm cửa hàng.
- Tên địa phương (`locale_name`) khớp đủ **19/19** `Local` với `city` và **4/4** `Regional` với `state`. `National` áp dụng trên toàn Ecuador. **DE-05** dùng các tên này để gắn ngày lễ cho cửa hàng.
- Có **12** dòng `transferred=True`, **12** dòng `Transfer`, **5** dòng `Work Day` và **56** dòng `Event`. **DE-05** bỏ các dòng đánh dấu dời ngày, giữ ngày nghỉ đã dời (`Transfer`) và tách cờ ngày làm bù với cờ sự kiện.
- Có **7 nhóm** gồm hai sự kiện cùng ngày, cùng phạm vi và cùng tên địa phương. **DE-05** gộp các cờ ngày lễ về một dòng mỗi cặp `(ngày, cửa hàng)` để tránh nhân dòng khi ghép bảng.

<details>
<summary>Danh sách địa phương và 7 nhóm sự kiện để kiểm chéo</summary>

- **Thành phố.** Ambato, Babahoyo, Cayambe, Cuenca, Daule, El Carmen, Esmeraldas, Guaranda, Guayaquil, Ibarra, Latacunga, Libertad, Loja, Machala, Manta, Playas, Puyo, Quevedo, Quito, Riobamba, Salinas và Santo Domingo.
- **Tỉnh.** Azuay, Bolivar, Chimborazo, Cotopaxi, El Oro, Esmeraldas, Guayas, Imbabura, Loja, Los Rios, Manabi, Pastaza, Pichincha, Santa Elena, Santo Domingo de los Tsachilas và Tungurahua.
- **`National / Ecuador`.** 2012-12-24, 2012-12-31, 2014-12-26, 2016-05-01, 2016-05-07 và 2016-05-08.
- **`Local / Guayaquil`.** 2016-07-24.

</details>

### Giá dầu và giao dịch

- `oil.csv` phủ cả train và test. Có **43/1.218** bản ghi thiếu giá (3,53%) và **486** ngày cuối tuần thiếu bản ghi. **DE-05** tạo lưới ngày rồi điền bằng giá gần nhất trước đó (`ffill`). Riêng **2013-01-01** chưa có giá trước đó, nên xử lý theo ngoại lệ ngày đầu trong guideline. Script in danh sách ngày của cả hai nhóm.
- Có giao dịch cho **83.488/90.936** cặp `(ngày, cửa hàng)` của train (**91,81%**). Giao dịch dừng ngày **2017-08-15**, trước đợt test. **DE-06** kiểm tra khóa cửa hàng và ghi rõ mốc dừng khi bàn giao bảng giao dịch.
