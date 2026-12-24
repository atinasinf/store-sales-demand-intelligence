# DA-04 · Giả thuyết đặc trưng cho dự báo lượng bán 16 ngày

**TV1 soạn · TV3 kiểm tra QA-09 · Đã duyệt bởi cả ba thành viên**

DS-05a tạo **28 cột `X_base`**. DS-05b dùng lại 28 cột đó và thêm **`ml_cluster_id` cùng `anomaly_cnt_28d`** để tạo `X_full`. Số cột tính trước khi mã hóa biến phân loại. [Danh mục triển khai](#4-danh-mục-đặc-trưng) và [quy tắc chống rò rỉ](#5-quy-tắc-chống-rò-rỉ) áp dụng cho cả hai tập.

## 1. Phạm vi và mốc dự báo

Một dòng dự báo là lượng bán `sales` của một `family` tại một `store_nbr` vào ngày `d`. Có 54 cửa hàng × 33 ngành hàng = 1.782 chuỗi. Tại cuối ngày **T**, dự báo trực tiếp từng ngày **d = T + h** với **h từ 1 đến 16** (`horizon = 16`). Cả 28.512 dự báo dùng cùng một mốc thông tin T.

**Tiêu chí chọn biến** — Có thể tính giá trị cho cả 16 ngày từ lịch sử đến hết T và các kế hoạch đã biết tại T hay không? Ví dụ, ngày 15/08/2017 đã biết 31/08 là ngày cuối tháng và biết số mặt hàng dự kiến khuyến mãi từ `test.csv`. Lượng bán và số hóa đơn ngày 31/08 chỉ được ghi nhận sau đó.

Dùng [cấu hình v4](../config/config.yaml) cho các mốc thời gian và cửa sổ. [Từ điển dữ liệu DE-08](data_dictionary.md) mô tả 26 cột nguồn. Parquet lịch sử kết thúc ngày 15/08/2017. Với kỳ Kaggle, lấy khóa và `onpromotion` từ `test.csv`, nối thông tin cửa hàng và lịch Gold, rồi ghép vào lưới ngày trước khi tính độ trễ. Giữ `date` làm khóa và tách `sales` làm nhãn.

## 2. Bằng chứng từ ba notebook

Các số liệu toàn kỳ mô tả lịch sử. Chúng gợi ý giả thuyết để kiểm chứng trên từng fold. Mọi so sánh dưới đây đều là quan hệ quan sát được, có thể chịu ảnh hưởng của mùa vụ, quy mô cửa hàng và lựa chọn thời điểm khuyến mãi.

### 2.1. Nhịp bán toàn hệ thống

- Trên 1.684 ngày có quan sát, lượng bán bình quân cuối tuần cao hơn ngày trong tuần **39,35%**. Chủ nhật cao nhất. Tháng 12 dẫn đầu cả bốn năm trọn kỳ 2013–2016. Ngày 15 và cuối tháng cao hơn các ngày khác **1,41%**, còn **1,23%** khi cho bảy thứ trọng số bằng nhau. [DA-01, mục 2–4](../notebooks/01_eda_trends.ipynb)
- Tự tương quan (ACF) của **tổng lượng bán theo ngày** tại lag 7, 14, 16, 21, 28 và 35 lần lượt là 0,846, 0,822, 0,509, 0,777, 0,783 và 0,751. Trên train của fold 1, lag 28 cũng đứng đầu trong bốn lag cấu hình với 0,776. Cần kiểm tra khả năng dự báo ở từng chuỗi cửa hàng–ngành hàng. [DA-01, mục 5](../notebooks/01_eda_trends.ipynb)
- Có **202/1.628** ngày đủ lịch sử vượt ngưỡng trị tuyệt đối của robust Z là 3,5 so với tám ngày cùng thứ trước đó. Đây là danh sách đối chiếu cho DS-02. Mỗi cửa hàng cần được đánh giá riêng. [DA-01, mục 6](../notebooks/01_eda_trends.ipynb)

### 2.2. Khác biệt giữa cửa hàng và ngành hàng

- Trong 3.000.888 dòng quan sát, 939.130 dòng có `sales = 0`. Tỷ lệ này dao động từ **8,06%** ở BREAD/BAKERY đến **96,96%** ở BOOKS. Theo cửa hàng, tỷ lệ dòng ngành hàng–ngày bằng 0 từ 17,95% đến 93,54%. Nếu cộng cả 33 ngành trước khi đếm, tỷ lệ ngày cả cửa hàng bán bằng 0 từ 0,30% đến 92,99%. Giữ các số 0 quan sát được và phân biệt với 7.128 dòng bù lịch. [DA-02, mục 1 và 3](../notebooks/02_eda_stores_zero_sales.ipynb)
- Trong cửa sổ 29/06/2016–28/06/2017, năm ngành đầu chiếm 80,51% và mười ngành đầu chiếm **93,04%** tổng lượng bán. DS-09 dùng [danh sách Top 10](../config/core_families.json) để giới hạn phạm vi dự báo phân vị. Dự báo điểm vẫn bao phủ 33 ngành. [DA-02, mục 2 và 4](../notebooks/02_eda_stores_zero_sales.ipynb)

### 2.3. Khuyến mãi, lịch lễ và giá dầu

- Các dòng có khuyến mãi chiếm 20,37%. Lượng bán bình quân mỗi dòng là **1.137,69** khi có khuyến mãi và **158,25** khi không có. Mức chênh khác nhau theo ngành, do đó cần đọc kết quả cùng `family`. [DA-03, mục 1 và 4](../notebooks/03_eda_exogenous.ipynb)
- So với ngày cả ba cờ bằng 0, ngày chỉ nghỉ lễ có **trung bình +18,8%**, ngày chỉ có sự kiện có **trung bình +18,5%**, ngày chỉ làm bù có **trung vị −27,3%**. Nhóm sự kiện lịch sử gồm cả thiên tai. Mức +18,5% cần được kiểm chứng lại trên nhóm sự kiện biết trước. [DA-03, mục 2](../notebooks/03_eda_exogenous.ipynb)
- Tương quan Spearman giữa tổng lượng bán và giá dầu WTI trễ 16/28 ngày lần lượt là **−0,6011/−0,5957**. Với tỷ lệ thay đổi sau 28 quan sát trên mẫu đã lọc của DA-03, hai hệ số còn **+0,0692/+0,0734**. Xu hướng chung có thể giải thích phần lớn tương quan ban đầu. Bộ lọc dựa trên lượng bán của ngày xét chỉ phục vụ EDA. [DA-03, mục 3](../notebooks/03_eda_exogenous.ipynb)

## 3. Bảy giả thuyết cần kiểm chứng

| Mã | Giả thuyết dự báo | Dấu hiệu cần xem trên dữ liệu ngoài train |
|---|---|---|
| H1 | Biến lịch giúp nhận diện đỉnh cuối tuần, mùa cuối năm và chu kỳ lương. | So sánh sai số theo thứ và payday. Các kỳ kiểm định hiện tại chưa bao phủ tháng 12. |
| H2 | Lượng bán cùng thứ và mức biến động gần đây giúp dự báo từng chuỗi. | Xem sai số theo bước h và đóng góp của lag, trung bình, độ lệch chuẩn. |
| H3 | Mã cửa hàng, ngành hàng và địa điểm giúp phân biệt mức bán nền. | Phân rã sai số theo cửa hàng, ngành và nhóm có nhiều số 0. |
| H4 | Khuyến mãi và từng loại ngày đặc biệt giúp nhận diện thay đổi nhu cầu theo ngành. | So sánh sai số khi có và không có khuyến mãi trong cùng ngành, tách từng cờ lịch. |
| H5 | Giá dầu trễ có thể bổ sung thông tin ngoài xu hướng lịch. | Kiểm tra độ ổn định qua hai fold. Muốn đo phần cải thiện riêng, cần đối chứng bỏ nhóm dầu. |
| H6 | Các cửa hàng cùng hành vi có thể chia sẻ tín hiệu dù mô hình đã có mã cửa hàng. | Xem sai số theo cụm và kết quả đối chứng chung với H7. |
| H7 | Tần suất bất thường trong quá khứ giúp nhận diện giai đoạn biến động mạnh. | Xem sai số theo nhóm có và không có bất thường trong lịch sử, đối chứng chung với H6. |

## 4. Danh mục đặc trưng

Mỗi tên trong cùng một dòng là một cột riêng. DS-05a chọn tường minh các cột dưới đây sau khi tính biến dẫn xuất. Tên lag và rolling theo mẫu DS-05a của Guideline v4.

### 4.1. Tập cơ bản của TV2

| Tên đặc trưng | Lý do nghiệp vụ từ EDA | Biết trước tại mốc T? | Trạng thái |
|---|---|---|---|
| `year`, `quarter`, `month`, `day` | DA-01 ghi nhận xu hướng dài hạn và đỉnh tháng 12 (H1). | Có, lấy lịch ngày d. | X_base |
| `day_of_week`, `is_weekend` | DA-01 ghi nhận chênh lệch cuối tuần 39,35% (H1). | Có, thứ Hai = 1 đến Chủ nhật = 7. | X_base |
| `is_payday_cycle` | DA-01 còn chênh 1,23% sau cân bằng theo thứ (H1). | Có, ngày 15 hoặc ngày cuối tháng. | X_base |
| `store_nbr`, `family` | DA-02 cho thấy tần suất bán bằng 0 khác nhau giữa 1.782 chuỗi (H3). | Có, khóa dự báo. | X_base |
| `city`, `state`, `store_type` | DA-02 cho thấy cửa hàng khác nhau về nhịp bán. Thử dùng địa bàn và loại hình để chia sẻ thông tin (H3). | Có, hồ sơ cửa hàng. | X_base |
| `sales_lag_16` | DA-01 có ACF 0,509 tại độ trễ ngắn nhất an toàn cho cả kỳ (H2). | Có, lấy d−16. | X_base |
| `sales_lag_21`, `sales_lag_28`, `sales_lag_35` | DA-01 có ACF trên 0,75 ở các mốc cùng thứ này (H2). | Có, lùi 3, 4, 5 tuần. | X_base |
| `sales_roll_mean_7`, `sales_roll_mean_14`, `sales_roll_mean_28` | DA-01 cho thấy mức bán thay đổi theo thời gian. Làm trơn trong 1, 2, 4 tuần (H2). | Có, cửa sổ kết thúc ở d−16. | X_base |
| `sales_roll_std_7`, `sales_roll_std_14`, `sales_roll_std_28` | DA-01 ghi nhận nhiều ngày biến động. Phân biệt chuỗi cùng mức bán nhưng khác độ ổn định (H2). | Có, cùng cửa sổ với trung bình. | X_base |
| `onpromotion` | DA-03 ghi nhận chênh lệch theo cường độ khuyến mãi (H4). | Có, theo giả định lịch Kaggle. Cả 28.512 dòng test đều có giá trị. | X_base |
| `is_holiday_off`, `is_work_day` | DA-03 cho thấy hành vi ngày nghỉ và làm bù khác nhau (H4). | Có, theo lịch áp dụng cho từng cửa hàng tại T. | X_base |
| `is_event` | DA-03 ghi nhận chênh lệch vào ngày sự kiện (H4). | Có, chỉ bật với sự kiện đã có lịch tại T theo mục 5. | X_base |
| `oil_lag16`, `oil_lag28` | DA-03 ghi nhận tương quan ở cả hai độ trễ, cần kiểm tra sau khi xét xu hướng (H5). | Có, dịch giá đã điền tiến 16 và 28 ngày. | X_base |

### 4.2. Hai cột bổ sung của TV3

| Tên đặc trưng | Lý do nghiệp vụ từ EDA | Biết trước tại mốc T? | Trạng thái |
|---|---|---|---|
| `ml_cluster_id` | DA-02 ghi nhận chênh lệch lớn về tỷ lệ bán bằng 0 giữa các cửa hàng. Thử phân nhóm theo hành vi (H6). | Có, DS-03 học cụm riêng trên train từng fold. | X_full |
| `anomaly_cnt_28d` | DA-01 phát hiện các đợt biến động. DS-02 đếm số ngày bất thường gần đây của từng cửa hàng (H7). | Có, đếm cờ train trong khoảng d−43 đến d−16. | X_full |

### 4.3. Phạm vi các đề xuất mở rộng

- **Khuyến mãi và tương tác.** Giữ số mặt hàng khuyến mãi gốc để mô hình cây có thể chia tại 0 và học tương tác với lịch. Tạm để ngoài hai ma trận các biến nhị phân, log, tỷ trọng, tổng trượt khuyến mãi và tích promo × payday × sự kiện do DA-03 đề xuất.
- **Lịch và dầu.** Dùng cấp địa lý khi xác định cửa hàng được nghỉ. Chưa thêm các cờ cấp địa lý, số sự kiện, `day_of_year`, trung bình trượt hay tỷ lệ thay đổi giá dầu. DA-04 chọn lag 16 để khai thác giá gần nhất an toàn cho cả kỳ và lag 28 để so với cùng thứ bốn tuần trước.
- **Cửa hàng.** Dùng `orig_cluster_kaggle` để tra cứu nếu cần. Giữ riêng cụm tự học của DS-03 cho phép đối chứng. Tỷ lệ zero-sales toàn kỳ chỉ dùng mô tả. Một phiên bản tính từ lịch sử hợp lệ cần được đánh giá riêng trước khi thêm.

## 5. Quy tắc chống rò rỉ

**Ba nhóm bị cấm trong cả hai ma trận** theo Guideline DA-04 và QA-09 gồm **`lag < 16`** của các chuỗi chưa biết trước, **`transactions(d)`** và **`is_anomaly_day(d)`**.

| Tên đặc trưng | Lý do nghiệp vụ từ EDA | Biết trước tại mốc T? | Trạng thái |
|---|---|---|---|
| `sales(d)`, lag cố định của lượng bán hoặc dầu dưới 16 ngày | ACF cao ở lag 7 và 14 vẫn có thể dẫn đến lấy dữ liệu tương lai. | Không cho đủ 16 bước. | CẤM |
| `transactions(d)` hay `transactions_day` cùng ngày | Tổng hóa đơn chỉ có sau khi khách mua hàng. Dữ liệu dừng ở 15/08/2017. | Không. | CẤM |
| `is_anomaly_day(d)` | Isolation Forest cần lượng bán thực tế ngày d để gắn cờ. | Không. | CẤM |
| Rolling trên lượng bán chưa dịch đủ 16 ngày | Cửa sổ cuối kỳ sẽ chứa nhãn cần dự báo. | Không. | CẤM |
| `dcoilwtico_ffill(d)`, giá dầu tương lai, `bfill` trong thân chuỗi | Tệp lịch sử có cả giá xuất hiện sau T. | Không. | CẤM |
| Cờ thiên tai bất ngờ, `is_missing_day` của ngày cần dự báo | Sự kiện và việc thiếu bản ghi chỉ được xác nhận về sau. | Không. | CẤM |
| Tỷ lệ zero-sales, target encoding, cụm, bộ chuẩn hóa hoặc cờ bất thường học trên cả kỳ | Các thống kê này có thể mang thông tin từ tập đánh giá vào train. | Không. | CẤM |

### 5.1. Kiểm tra biên thời gian

Với độ trễ cố định L, giá trị ngày d đến từ ngày `T + h − L`. Điều kiện an toàn là `T + h − L ≤ T` với mọi `h = 1..16`. Tại bước cuối, **L ≥ 16**. Bảng sau dùng T = 15/08/2017 và d = 31/08/2017.

| Lag (ngày) | 7 | 14 | 16 | 21 | 28 | 35 |
|---|---|---|---|---|---|---|
| Ngày nguồn | 24/08 | 17/08 | 15/08 | 10/08 | 03/08 | 27/07 |
| Đã biết tại T? | Không | Không | Có | Có | Có | Có |

Riêng Seasonal Naive ở DS-04 tra cùng thứ theo từng bước với `7 × ceil(h / 7)`. Cách tra này luôn lấy ngày ≤ T. Lag 7 hoặc 14 cố định cho mọi bước vẫn bị cấm trong ma trận ML.

### 5.2. Tạo biến theo đúng đơn vị quan sát

1. **Lượng bán** — Sắp xếp theo `(store_nbr, family, date)` trên lịch liên tục. Giữ cả bốn ngày 25/12 được bổ sung để mỗi lần dịch tương ứng một ngày lịch. Tính riêng từng chuỗi, kể cả khi chạy rolling sau khi dịch. Với w = 7, 14, 28, dùng `sales.shift(16).rolling(w)` trên đoạn từ `d−16−w+1` đến `d−16`. Theo mẫu DS-05a, mean cần ít nhất 1 quan sát, std cần 2 và điền 0 khi thiếu. Không lấy giá trị từ tương lai để lấp đầu chuỗi.
2. **Giá dầu** — Lấy một giá trị WTI mỗi ngày, điền tiến (`ffill`) theo lịch liên tục, dịch theo ngày rồi mới nối sang các cửa hàng. Silver dùng giá 02/01/2013 để khởi tạo riêng ngày 01/01/2013. Khi tính lag cho ML, DA-04 đề xuất đánh dấu riêng giá nguồn ngày 01/01/2013 là thiếu để tránh nhìn trước. [Quy tắc Silver](../data_pipeline/02b_silver_oil_holidays.sql)
3. **Lịch nghỉ và sự kiện** — Loại ngày gốc có `transferred = TRUE`, giữ `Transfer`. Áp dụng National cho toàn chuỗi, Regional theo `state`, Local theo `city`. Gom cờ độc lập về một dòng `(date, store_nbr)`, sau đó nối trái và điền 0 cho cờ vắng. Ví dụ, lễ 24/08/2017 chỉ áp dụng ở Ambato.
4. **Sự kiện biết trước** — Gold đã gộp loại `Event` và mất mô tả. DS-05a cần đối chiếu `bronze.holidays_events.description` trước khi gom để chỉ bật `is_event` cho lịch đã biết, ví dụ Ngày của Mẹ, Black Friday và Cyber Monday. Loại chuỗi `Terremoto Manabi` cùng các ngày tiếp diễn. Khi chưa xác nhận lịch tại T, để cờ bằng 0. Áp dụng cùng quy tắc cho lịch sử và kỳ dự báo, giữ các cờ nghỉ và làm bù độc lập.
5. **Bất thường** — DS-02 cộng `sales` và `onpromotion` theo cửa hàng–ngày trên train, fit Isolation Forest với `contamination = 0.01`, seed 42. Nối cờ train lên lưới cửa hàng–ngày duy nhất gồm train và kỳ dự báo. Theo từng cửa hàng, tính `shift(16).rolling(28, min_periods=1).sum().fillna(0)` rồi mới nối sang 33 ngành. Cách này đếm mỗi ngày một lần.
6. **Phân cụm** — DS-03 tính mức bán trung bình, hệ số biến thiên, tỷ trọng cuối tuần và `promo_lift` (tỷ số mức bán dòng có và không có khuyến mãi trên ngày hoạt động) từ train. Chuẩn hóa rồi chọn K-Means có Silhouette cao nhất trong K = 3–6, `n_init = 20`, tối thiểu 4 cửa hàng mỗi cụm. Đối chiếu với Ward. Nối mã cụm theo `(split_name, store_nbr)` và xử lý như biến phân loại.

### 5.3. Chia tập và kiểm tra

Mỗi tập train bắt đầu 01/01/2013. Fit lại các bộ mã hóa, bộ chuẩn hóa, Isolation Forest và K-Means chỉ bằng train của chính fold. Áp dụng các phép biến đổi đã học cho 16 ngày tiếp theo. [Các mốc trong config.yaml](../config/config.yaml)

| Khối | T (cuối train) | 16 ngày dự báo | Mục đích |
|---|---|---|---|
| `fold_1` | 28/06/2017 | 29/06–14/07/2017 | Kiểm định |
| `fold_2` | 14/07/2017 | 15/07–30/07/2017 | Kiểm định |
| `local_test` | 30/07/2017 | 31/07–15/08/2017 | Đánh giá sau khi chốt mô hình |
| `kaggle_forecast` | 15/08/2017 | 16/08–31/08/2017 | Dự báo, chưa có nhãn |

**Kiểm thử ở DS-05a/b.** Với từng khối có nhãn, thay toàn bộ `sales` sau T trong khối bằng nhiễu, dựng lại hai ma trận rồi so sánh chính xác từng phần tử tại cùng khóa. Cả hai phải giữ nguyên. Kiểm tra thêm số dòng, tính duy nhất của khóa và việc hai cột bổ sung có đủ giá trị. Riêng dầu và lịch sự kiện cần kiểm tra ngày nguồn và khả năng biết trước vì phép thử thay nhãn chỉ kiểm tra sự phụ thuộc vào `sales`. [Kiểm thử GĐ3](../tests/test_no_leakage.py)

## 6. Kiểm chứng bằng mô hình

**DS-07 đo đóng góp chung của H6 và H7.** So sánh LightGBM trên `X_base` và `X_full` với cùng dòng dữ liệu, cách biến đổi nhãn `log1p(sales)`, tham số, quy tắc dừng sớm và seed ghép cặp 42, 100, 2026. Với mỗi seed, lấy trung bình RMSLE của hai fold rồi báo cáo trung bình và độ lệch chuẩn qua ba seed cho mỗi tập.

`ΔRMSLE = RMSLE_base − RMSLE_full`. Giá trị dương nghĩa là sai số giảm khi bổ sung cả hai cột, 0 là ngang nhau, âm là sai số tăng. Báo cáo cả MAE trên thang lượng bán. Ba seed cho biết độ nhạy với khởi tạo. Để quy phần cải thiện riêng cho từng cột cần thêm hai lần đối chứng, mỗi lần chỉ thêm một cột.

**DS-10 và DS-11 giải thích kết quả.** Dùng SHAP để xem mô hình dựa vào biến nào, sau đó phân rã RMSLE và MAE theo cụm, ngành, khuyến mãi và nhóm bán thưa. Ghi số quan sát cho từng nhóm. Chỉ kết luận một nhóm biến làm giảm sai số khi có đối chứng phù hợp. Dùng `local_test` sau khi chốt lựa chọn qua hai fold.

## 7. Bàn giao cho GĐ3 và báo cáo

| Người nhận | Nhiệm vụ | Kết quả cần đối chiếu |
|---|---|---|
| TV2 | [DS-02](../src/features/anomaly.py), [DS-05a](../src/features/features_base.py) | Cờ bất thường theo cửa hàng, 28 cột nền và kiểm thử thay nhãn. Bàn giao DS-05a trước 12:00 ngày 23/12/2026. |
| TV3 | [DS-03](../src/features/clustering.py), [DS-05b](../src/features/features_full.py), DS-06, DS-09 | Ánh xạ cụm từng fold, 30 cột mở rộng, Ridge dùng tập nền, dự báo phân vị cho Top 10. |
| TV1, TV2 | [DS-07](../src/models/model_lgbm.py), [DS-08](../src/models/model_catboost.py) | TV1 làm đối chứng LightGBM. TV2 đánh giá CatBoost trên cùng `X_full` và các kỳ tương ứng. |
| TV1, TV2 | [DS-10](../src/models/explain_shap.py), [DS-11](../src/models/error_analysis.py), INT-04 | TV1 đối chiếu SHAP với H1–H7 và viết báo cáo. TV2 phân tích các nhóm sai số. |

## 8. QA-09 và phê duyệt

TV3 kiểm tra độc lập trước khi ký. Các ô dưới đây dành cho người duyệt tài liệu.

- [x] Đối chiếu bằng chứng DA-01, DA-02, DA-03 với từng nhóm cột ở mục 4.
- [x] Kiểm tra từng cột có thể tính từ mốc T cho đủ 16 ngày, kể cả dầu, sự kiện và hai biến học từ train.
- [x] Xác nhận cả hai ma trận loại ba nhóm bị cấm ở mục 5 và rolling chỉ dùng dữ liệu đến d−16.
- [x] Xác nhận `X_full` chỉ bổ sung hai cột so với `X_base` và các đề xuất mở rộng nằm ngoài đối chứng.

| Thành viên | Trách nhiệm | Xác nhận | Ngày duyệt |
|---|---|---|---|
| TV1 | Tác giả và đối chứng DS-07 | Đã xác nhận | 2026-12-13 |
| TV2 | Khả năng triển khai DS-02 và DS-05a | Đã xác nhận | 2026-12-13 |
| TV3 | Review độc lập QA-09 và khả năng ghép DS-05b | Đã xác nhận (QA-09 Đạt) | 2026-12-13 |

---

## 9. Phụ lục v4.1 · Đặc trưng `Feature v2` & Quy chuẩn Chống rò rỉ Mở rộng

> **Nguồn đồng bộ:** `SS-TSF-2026-V4.1` (`config/config.yaml` mục `v41`, `specs/001-ml-v41-tuning/data-model.md` thực thể `FeatureMatrixV2`, `specs/001-ml-v41-tuning/contracts/ml-pipeline-contracts.md`). Mục 1–8 phía trên (28 cột `X_base`, 30 cột `X_full`, đã duyệt `QA-09` ngày `2026-12-13`) được giữ nguyên hoàn toàn làm đường cơ sở cho **Mốc 0 (`v4` gốc)** và **Mốc 1 (`m1_protocol`)**.

### 9.1. Bối cảnh nâng cấp & Tuyên bố trung thực học thuật

Bộ đặc trưng **`Feature v2`** (áp dụng ở **Mốc 2 — `m2_feature_v2`** và **Mốc 3 — `m3_tuned`**) được thiết kế **sau khi phân tích lỗi của Mốc 0 (`v4` gốc)**. Cụ thể, quá trình phân tích đã quan sát 3 hiện tượng thực tế trên `local_test` của `v4`:

1. Mùa tựu trường tháng 8 của ngành `SCHOOL AND OFFICE SUPPLIES` chưa được mô hình nắm bắt do thiếu độ trễ chu kỳ năm.
2. Cú sụt cầu vào dịp lễ cuối tuần `12–13/08/2017` khi thiếu cờ ngữ cảnh quanh ngày lễ.
3. Ngành `CLEANING` bị tụt độ phủ dự báo phân vị xuống `60,19%` (riêng đuôi dưới `P10` là `29,63%`).

**Tuyên bố trung thực bắt buộc:** Kết quả `local_test` của nhánh `v4.1` (`Mốc 1 → Mốc 3`) mang ý nghĩa **kiểm chứng hiệu quả cải tiến sau phân tích lỗi**, tuyệt đối **không** tuyên bố là *"tập kiểm tra mù tuyệt đối lần đầu mở"*. Toàn bộ thực nghiệm chạy theo **bậc thang 4 mốc tách bạch** (`Mốc 0 → Mốc 1 → Mốc 2 → Mốc 3`) để định lượng riêng lợi ích của từng thay đổi:

| Mốc | `feature_version` | Nội dung thay đổi | Mục tiêu đo lường |
|---|---|---|---|
| **Mốc 0 (`m0_v4`)** | `v4` (28/30 cột) | Giữ nguyên Đặc tả `v4` gốc + chốt `DS-10/11/12` | Đường cơ sở an toàn (khóa trước `26/12/2026`) |
| **Mốc 1 (`m1_protocol`)** | `v4` (28/30 cột) | 5-Fold Expanding CV tách 3 vai trò (`inner_train` / `inner_val` `32d` / `outer_val` `16d`), trần `5000` cây, `ES=100`, `Refit` 100% Train | Đo riêng lợi ích của sửa protocol & hết chặn non |
| **Mốc 2 (`m2_feature_v2`)** | `v2` (mở rộng bên dưới) | Thêm `Feature v2` nhân quả + lọc `pre-opening zeros` CHỈ ở Train từng fold + thử nghiệm `sample_weight` (tham số mô hình mặc định) | Đo riêng lợi ích của đặc trưng mới trước khi tune |
| **Mốc 3 (`m3_tuned`)** | `v2` (chọn `X_base`/`X_full` theo CV) | Optuna TPE + `Asymmetric CQR` OOF + Ablation 3 seeds `[42, 100, 2026]` | Đo riêng lợi ích siêu tham số & hiệu chỉnh dải rủi ro |

### 9.2. Danh mục đặc trưng bổ sung `Feature v2` (`X_base_v2` & `X_full_v2`)

Tất cả cột dưới đây khớp 1-1 với thực thể `FeatureMatrixV2` trong `specs/001-ml-v41-tuning/data-model.md`. Mọi thao tác `shift`/`rolling` được tính riêng trong từng chuỗi `(store_nbr, family)` trên lưới ngày liên tục (giữ các ngày 25/12 đã bù lịch).

| Nhóm | Tên cột | Công thức & miền giá trị | Biết trước tại mốc `T`? | Ghi chú kỹ thuật |
|---|---|---|---|---|
| Chu kỳ năm | `sales_lag_364` | `sales.shift(364)` (`DOUBLE`, nullable năm 2013) | Có (`364 >= 16`) | Cùng thứ năm trước; giữ `NaN` tự nhiên cho GBDT |
| Chu kỳ năm | `sales_lag_365` | `sales.shift(365)` (`DOUBLE`, nullable năm 2013) | Có (`365 >= 16`) | Cùng ngày lịch năm trước |
| Chu kỳ năm | `sales_lag_364_roll_mean_14` | `rolling(14, min_periods=1).mean()` trên `sales.shift(364)` (`DOUBLE`, nullable năm 2013) | Có (lùi tối thiểu `364` ngày) | Làm trơn mặt bằng quanh 1 năm trước |
| Chu kỳ năm | `day_of_year` | Ngày thứ trong năm (`INT [1..366]`) trích trực tiếp từ `date` | Có (lịch ngày `d`) | Bắt nhịp mùa vụ mượt hơn `month` |
| Quanh ngày lễ | `is_day_before_holiday` | `INT {0, 1}` — bật khi ngày `d+1` có `is_holiday_off = 1` của cùng cửa hàng | Có (lịch lễ đã biết tại `T`) | Bắt sức mua gom hàng trước ngày nghỉ |
| Quanh ngày lễ | `is_day_after_holiday` | `INT {0, 1}` — bật khi ngày `d-1` có `is_holiday_off = 1` của cùng cửa hàng | Có (lịch lễ đã biết tại `T`) | Bắt nhịp sụt/hồi sau ngày nghỉ |
| Quanh ngày lễ | `is_holiday_weekend` | `INT {0, 1}` — bật cho Thứ Bảy/Chủ Nhật liền sau Thứ Sáu nghỉ lễ hoặc liền trước Thứ Hai nghỉ lễ | Có (lịch lễ đã biết tại `T`) | Xử lý kịch bản cầu lễ cuối tuần như `12–13/08/2017` |
| Làm sạch sự kiện | `is_event_clean` | `INT {0, 1}` — **thay thế hoàn toàn** `is_event` thô trong `X_base_v2` (đã loại đúng **31 ngày** động đất `Terremoto Manabi`, `2016-04-16..2016-05-16` theo `bronze.holidays_events.description`) | Có (đã tách biến cố bất ngờ) | Đã kiểm chứng trên DuckDB: `31` ngày/dòng duy nhất; không giữ song song `is_event` thô |
| Khuyến mãi nhân quả | `promo_roll_mean_7` | `rolling(7, min_periods=1).mean()` trên `onpromotion` (`DOUBLE >= 0`, đến hết ngày `d`) | Có (kế hoạch `onpromotion` đến `d`) | Đo mật độ khuyến mãi ngắn hạn 1 tuần |
| Khuyến mãi nhân quả | `promo_roll_mean_28` | `rolling(28, min_periods=1).mean()` trên `onpromotion` (`DOUBLE >= 0`, đến hết ngày `d`) | Có (kế hoạch `onpromotion` đến `d`) | Đo mặt bằng khuyến mãi nền 4 tuần |
| Khuyến mãi nhân quả | `promo_ratio_28d` | `onpromotion / (promo_roll_mean_28 + 1e-6)` (`DOUBLE >= 0`) | Có (tính từ hai cột nhân quả) | Đo cường độ đột biến so với nền 28 ngày |
| Khuyến mãi nhân quả | `promo_lag_1` | `onpromotion.shift(1)` (`DOUBLE >= 0`) trong `(store_nbr, family)` | Có (`d-1 <= d`) | Thay thế hoàn toàn biến bị cấm `promo_lead_1` |
| Khuyến mãi nhân quả | `promo_lag_7` | `onpromotion.shift(7)` (`DOUBLE >= 0`) trong `(store_nbr, family)` | Có (`d-7 <= d`) | Cùng thứ tuần trước |

*Chốt số lượng cột `Feature v2`: vì `is_event_clean` **thay thế hoàn toàn** `is_event` thô (xem `v41.features_v2.replaces_v4_columns` trong `config/config.yaml`), **`X_base_v2` gồm đúng `40` cột** (`28 - 1 + 13`). Khi ghép sang **`X_full_v2`**, `features_full.py` tái sử dụng toàn bộ `X_base_v2` và bổ sung 2 cột `ml_cluster_id` cùng `anomaly_cnt_28d` (fit strictly trên `inner_train <= inner_train_end`), tổng cộng **`42` cột**.*

### 9.3. Danh mục CẤM bổ sung (`v4.1`)

Ngoài các mục bị cấm tại Mục 5, bản `v4.1` khóa cứng thêm 3 điều cấm sau:

1. **CẤM `promo_lead_1` (`onpromotion.shift(-1)`):** Tệp `test.csv` Kaggle (`16/08–31/08/2017`) chỉ phủ đến `T+16`, hoàn toàn **không có** `onpromotion` của ngày `T+17` (`01/09/2017`). Dùng `shift(-1)` trên toàn bảng lịch sử khiến ngày cuối của `fold_1`/`fold_2` nhìn lén sang `T+17` trong khi `local_test` và kỳ Kaggle bị thiếu biên.
2. **CẤM tính `first_positive_sale_date` toàn cục `2013–2017` hoặc lọc `pre-opening zeros` trên Validation/Test:** Mọi khối `inner_val` (`57.024` dòng), `outer_val` (`28.512` dòng) và `local_test` (`28.512` dòng) phải giữ nguyên đủ lưới 100%.
3. **CẤM fit bộ biến đổi nội bộ trên `inner_val`:** Trong 5-Fold Expanding CV, `IsolationForest`, `KMeans`, `StandardScaler`, `OneHotEncoder` và `CategoricalDtype` **bắt buộc `fit` CHỈ trên `inner_train` (`<= inner_train_end`)**, không được dùng bất kỳ dòng nào của `inner_val` (`32d`) hay `outer_val` (`16d`).

### 9.4. Quy tắc lọc `pre-opening zeros` & thử nghiệm `sample_weight` (CHỈ trong Train từng fold)

- **Cách diễn đạt chuẩn:** Trong báo cáo/slide dùng cụm *"ngày trước lần phát sinh bán dương đầu tiên"*, không khẳng định chắc chắn đó là ngày khai trương cửa hàng.
- **Lọc theo từng fold:** Tính `first_positive_sale_date` (`DATE`, nullable) **CHỈ trong `train_df` của fold đang xét**. Trên tập Train `local_test` (`<= 2017-07-30`), kiểm chứng thực tế trên DuckDB có `222.552 / 2.979.504` dòng lưới (`7,47%`) nằm trước mốc bán dương đầu tiên của cửa hàng. Các dòng này vẫn được **giữ nguyên trong lưới** để tính `lag`/lịch liên tục, chỉ bị loại khỏi hàm mất mát lúc `fit`.
- **Ngoại lệ bắt buộc cho cửa hàng `0` bán dương trong fold:** Nếu một cửa hàng chưa phát sinh bất kỳ ngày `sales > 0` nào trong `train_df` của fold đó (`first_positive_sale_date IS NULL`), **bắt buộc giữ lại 100% dòng bằng 0** của cửa hàng để `store_nbr` không biến mất khỏi `CategoricalDtype` và mô hình học đúng trạng thái bằng 0. Ví dụ đã kiểm chứng trên DuckDB: **`CH #52`** có ngày bán dương đầu tiên là **`2017-04-20`**, nên ở fold `cv_season` (`inner_train <= 2016-06-28`) phải giữ toàn bộ dòng của `CH #52`.
- **Thử nghiệm trọng số suy giảm theo thời gian (`sample_weight`):** Đối chiếu thực tế trên `gold.fact_sales_daily` (lọc `is_missing_day = FALSE`) cho thấy tỷ lệ dòng có `onpromotion > 0` tăng mạnh theo thời gian:

| Năm | Tổng dòng quan sát | Tỷ lệ `onpromotion > 0` |
|---|---|---|
| `2013` | `648.648` | **`0,00%`** |
| `2014` | `648.648` | `10,02%` |
| `2015` | `648.648` | `20,86%` |
| `2016` | `650.430` | `35,05%` |
| `2017` | `404.514` | **`45,26%`** |

  *Bằng chứng chọn mốc cắt `early_end = 2014-03-31`:* Kiểm chứng trực tiếp trên `gold.fact_sales_daily` (`is_missing_day = FALSE`) cho thấy toàn bộ giai đoạn **`2013-01-01..2014-03-31`** có chính xác **`0 / 809.028` (`0,00%`)** dòng `onpromotion > 0` (trong khi `2014-04-01..2017-08-15` đạt `611.329 / 2.191.860` = `27,89%`).

  Ở **Mốc 2 (`m2_feature_v2`)**, TV1 kiểm thử có/không giảm `sample_weight` (`early_weight ∈ {0,3; 0,4; 0,5}` cho `2013-01-01..2014-03-31` so với `1,0` cho giai đoạn sau). Chỉ giữ `sample_weight` khi thực sự cải thiện `CV Mean RMSLE` trên 5 `outer_val`.

### 9.5. Quy tắc xử lý `NaN` năm 2013 của `sales_lag_364` cho Ridge (`DS-06`)

`sales_lag_364` và `sales_lag_365` tạo `NaN` trên toàn bộ năm `2013`. LightGBM và CatBoost xử lý `NaN` tự nhiên, nhưng `SimpleImputer(median)` trong Pipeline của Ridge sẽ nhồi giá trị trung vị cả chuỗi vào toàn bộ năm `2013` làm méo hệ số tuyến tính. Do đó:

- **Mặc định an toàn:** Giữ `baseline_ridge.py` trên **`X_base` chuẩn** (không có `sales_lag_364`) làm mốc tuyến tính sạch.
- **Nếu mở rộng thử Ridge với `Feature v2`:** Bắt buộc cắt dữ liệu huấn luyện Ridge từ **`2014-01-01`** trở đi.

### 9.6. Kiểm chứng chống rò rỉ mở rộng & Ký duyệt Phụ lục `v4.1`

- **`T009` (`tests/test_no_leakage.py`):** Bổ sung Perturbation Test cho `build_full_features` (`X_full` bất biến từng bit khi làm nhiễu `sales` ở Val/Test).
- **`T023` (`tests/test_no_leakage.py`):** Mở rộng Perturbation Test cho `X_base_v2` và `X_full_v2`; assert vắng mặt `promo_lead_1`; assert `first_positive_sale_date` tính riêng trong Train từng fold và giữ lại `CH #52` ở `cv_season`; assert `outer_val` và `local_test` giữ đủ `28.512` dòng.

**Danh sách rà soát độc lập của TV3 (Phụ lục `v4.1` — `T003`):**

- [ ] Đối chiếu từng cột ở mục 9.2 khớp 1-1 với `FeatureMatrixV2` (`specs/001-ml-v41-tuning/data-model.md`).
- [ ] Xác nhận mọi biến `Feature v2` đều nhân quả tại mốc `T` (`horizon = 16`) và đã cấm tường minh `promo_lead_1`.
- [ ] Xác nhận quy tắc lọc `pre-opening zeros` CHỈ áp dụng ở Train từng fold (giữ cửa hàng 0 bán dương như `CH #52` ở `cv_season`).
- [ ] Xác nhận tuyên bố trung thực hậu phân tích lỗi `v4` và quy tắc xử lý `NaN` năm `2013` cho Ridge rõ ràng, nhất quán.

| Thành viên | Trách nhiệm | Xác nhận | Ngày duyệt |
|---|---|---|---|
| TV1 | Tác giả Phụ lục `v4.1` (`T003`) | Đã soạn thảo | 2026-12-24 |
| TV3 | Review độc lập chống rò rỉ Phụ lục `v4.1` | Chờ duyệt | — |
