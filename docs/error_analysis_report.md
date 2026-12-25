# DS-11: Báo cáo Phân tích Sai số Mô hình Champion (`lightgbm`)

- **Mô hình phân tích:** `lightgbm` (được chốt từ DS-08 trên cùng `X_full`, `seed=42`).
- **Tổng số quan sát đánh giá:** `85,536` dòng (`fold_1`, `fold_2`, `local_test` — mỗi khối `28,512` dòng).
- **Tổng quan toàn bộ 3 khối:** `RMSLE = 0.4087`, `MAE = 64.46`, `Bias (mean y_pred - y_true) = -7.17`.

## 0. Sai số theo từng khối thời gian
| split_name | samples | RMSLE | MAE | bias |
| --- | --- | --- | --- | --- |
| local_test | 28,512 | 0.4286 | 73.98 | 1.99 |
| fold_2 | 28,512 | 0.4113 | 64.24 | -21.85 |
| fold_1 | 28,512 | 0.3852 | 55.17 | -1.65 |

## 1. Chiều 1 — Sai số theo Cụm cửa hàng (`ml_cluster_id` từ DS-03)
| ml_cluster_id | samples | RMSLE | MAE | bias | mean_y_true |
| --- | --- | --- | --- | --- | --- |
| 1 | 33,792 | 0.4155 | 60.91 | -6.68 | 403.10 |
| 2 | 10,560 | 0.4105 | 64.77 | -27.91 | 429.87 |
| 0 | 30,096 | 0.4040 | 48.82 | -2.24 | 354.63 |
| 3 | 11,088 | 0.3991 | 117.43 | -2.26 | 1086.20 |

### Đối chiếu đặc điểm cụm DS-03 (trên `local_test` Train)
| ml_cluster_id | n_stores | avg_daily_sales | cv_sales | weekend_share | promo_lift | persona_label |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 19 | 9758.23 | 0.31 | 0.32 | 5.95 | Cụm Cơ sở Ổn định (Low CV & Ngày thường) |
| 1 | 22 | 10389.62 | 0.43 | 0.36 | 6.82 | Cụm Trung bình Biến động cao (High CV & Weekend) |
| 2 | 6 | 13127.73 | 0.32 | 0.37 | 11.28 | Cụm Nhạy cảm Khuyến mãi mạnh (High Promo-Lift) |
| 3 | 7 | 28818.70 | 0.43 | 0.39 | 5.60 | Cụm Flagship Doanh số đỉnh & Cuối tuần cao |

- **Nhận xét:** Cụm `1` có RMSLE cao nhất (`0.4155`, MAE `60.91`), trong khi Cụm `3` có RMSLE thấp nhất (`0.3991`, MAE `117.43`).

## 2. Chiều 2 — Top 5 Ngành hàng có sai số cao nhất
### Xếp hạng theo RMSLE (sai số tỷ lệ tương đối)
| family | samples | RMSLE | MAE | bias | mean_y_true |
| --- | --- | --- | --- | --- | --- |
| SCHOOL AND OFFICE SUPPLIES | 2,592 | 0.7209 | 19.97 | -19.00 | 22.79 |
| GROCERY II | 2,592 | 0.6507 | 12.58 | -5.80 | 32.39 |
| LINGERIE | 2,592 | 0.6229 | 3.37 | -1.41 | 6.96 |
| CELEBRATION | 2,592 | 0.5578 | 5.19 | -1.55 | 13.37 |
| HARDWARE | 2,592 | 0.5283 | 1.06 | -0.39 | 1.48 |

### Đối chiếu Top 5 theo MAE (sai số đơn vị tuyệt đối)
| family | samples | RMSLE | MAE | bias | mean_y_true |
| --- | --- | --- | --- | --- | --- |
| BEVERAGES | 2,592 | 0.2261 | 527.65 | -101.63 | 3595.90 |
| GROCERY I | 2,592 | 0.1593 | 507.35 | -51.11 | 4630.70 |
| CLEANING | 2,592 | 0.3055 | 254.05 | -68.06 | 1311.55 |
| PRODUCE | 2,592 | 0.1634 | 231.63 | 47.16 | 2340.52 |
| DAIRY | 2,592 | 0.1523 | 91.97 | 47.28 | 871.88 |

- **Nhận xét:** Ngành hàng đứng đầu về RMSLE là `SCHOOL AND OFFICE SUPPLIES` (`RMSLE = 0.7209`, `MAE = 19.97`), thường là nhóm ngành có nhiều ngày bằng 0 xen kẽ hoặc bùng nổ theo mùa vụ/sự kiện nên sai số trên thang log (`RMSLE`) lớn dù `MAE` tuyệt đối không cao.

## 3. Chiều 3 — Sai số theo Trạng thái Khuyến mãi (`onpromotion`)
| promotion_group | samples | RMSLE | MAE | bias | mean_y_true |
| --- | --- | --- | --- | --- | --- |
| No Promotion | 48,752 | 0.4543 | 9.69 | -2.56 | 57.81 |
| Promotion | 36,784 | 0.3391 | 137.06 | -13.27 | 1034.67 |

- **Nhận xét:** Nhóm `Promotion` đạt `RMSLE = 0.3391` (`MAE = 137.06`, `bias = -13.27`), trong khi nhóm `No Promotion` đạt `RMSLE = 0.4543` (`MAE = 9.69`, `bias = -2.56`). Chênh lệch RMSLE của nhóm khuyến mãi so với không khuyến mãi là `-25.36%`.

## 4. Chiều 4 — Sai số theo Tỷ lệ Zero-Sales (`zero_rate > 50%` vs `<= 50%`)
*(`zero_rate` được tính theo từng cặp `(store_nbr, family)` riêng trên các ngày quan sát `~is_missing_day` của tập Train từng fold để tránh rò rỉ dữ liệu.)*

| zero_group | samples | RMSLE | MAE | bias | mean_y_true |
| --- | --- | --- | --- | --- | --- |
| Low Zero-Sales | 63,872 | 0.4108 | 79.10 | -6.74 | 594.55 |
| High Zero-Sales | 21,664 | 0.4027 | 21.31 | -8.44 | 133.98 |

## 5. Kiểm chứng bổ sung theo Ngày lễ / Sự kiện
| is_holiday_off | samples | RMSLE | MAE | bias |
| --- | --- | --- | --- | --- |
| 1 | 2,541 | 0.4483 | 78.85 | -2.09 |
| 0 | 82,995 | 0.4075 | 64.02 | -7.32 |

| is_event | samples | RMSLE | MAE | bias |
| --- | --- | --- | --- | --- |
| 0 | 85,536 | 0.4087 | 64.46 | -7.17 |

## 6. Nguyên nhân gốc được kiểm chứng & Đề xuất cải thiện
1. **Khác biệt hành vi cụm cửa hàng & thiếu ước lượng trên nhóm nhạy khuyến mãi (Chiều 1 & Chiều 3):** Đối chiếu bảng cụm DS-03 cho thấy Cụm `1` (nhóm trung bình có độ biến thiên `cv_sales` cao `0.43`) đứng đầu về `RMSLE = 0.4155`, tiếp theo là Cụm `2` (nhóm nhạy cảm khuyến mãi mạnh với `promo_lift = 11.28`) có `RMSLE = 0.4105` và độ lệch âm mạnh nhất (`bias = -27.91`, tức mô hình dự báo thấp hơn thực tế rõ rệt); trong khi Cụm `3` (Flagship doanh số đỉnh) có `RMSLE` thấp nhất (`0.3991`) nhưng `MAE` cao nhất (`117.43`) do quy mô nền lớn (`mean_y_true = 1086.20`). Xét riêng khuyến mãi, nhóm `Promotion` đạt `RMSLE = 0.3391` (thấp hơn `No Promotion` ở `0.4543`, chênh `-25.36%`), nhưng `MAE` tăng vọt lên `137.06` (gấp ~14× mức `9.69`) và bị dự báo hụt (`bias = -13.27`), ngược lại `No Promotion` có doanh số nền nhỏ nên sai số vài đơn vị khiến `RMSLE` bị khuếch đại lên `0.4543`. **Hướng cải thiện:** Bổ sung biến tương tác `onpromotion × ml_cluster_id` và `promo_ratio_28d` để mô hình ước lượng đủ biên độ nhảy của Cụm `2` và nhóm có khuyến mãi.
2. **Độ trễ phản ứng mùa vụ ngắn hạn ở ngành hàng đặc thù & tỷ lệ hụt tương đối ở nhóm bán thưa (Chiều 2 & Chiều 4):** Ở Chiều 2, `SCHOOL AND OFFICE SUPPLIES` dẫn đầu tuyệt đối về `RMSLE = 0.7209` (`MAE = 19.97`) với mức hụt nghiêm trọng (`mean_y_true = 22.79` nhưng `mean_y_pred = 3.80`, `bias = -19.00`) do giai đoạn kiểm định (cuối tháng 7 – tháng 8/2017) trùng nhịp tăng mùa vụ tựu trường mà các biến `lag 16–35` và `rolling 7–28` chưa kịp phản ánh. Ở Chiều 4, nhóm `High Zero-Sales` (`zero_rate > 50%`) đạt `RMSLE = 0.4027` (chênh `-1.95%` so với `Low Zero-Sales` `0.4108`) và `MAE = 21.31` vs `79.10`, nhưng xét tỷ lệ hụt tương đối trên doanh số trung bình (`bias / mean_y_true`), `High Zero-Sales` hụt `-6.30%` (`-8.44 / 133.98`), cao hơn hẳn mức `-1.13%` của `Low Zero-Sales`. **Hướng cải thiện:** Thử nghiệm mô hình hai bước (Hurdle Model cho chuỗi bán thưa) và bổ sung đặc trưng chu kỳ mùa vụ năm trước (lag 364/365 ngày hoặc `month_week_ratio`).
3. **Tác động của Ngày nghỉ lễ làm tăng sai số ở cả thang log và đơn vị (`is_holiday_off`):** Trên 2,541 quan sát thuộc ngày nghỉ lễ (`is_holiday_off = 1`), mô hình đạt `RMSLE = 0.4483` và `MAE = 78.85`, cao hơn đáng kể so với ngày thường `is_holiday_off = 0` (`RMSLE = 0.4075`, `MAE = 64.02` — tăng `+10.01%` về RMSLE). Điều này chứng tỏ chỉ riêng cờ nhị phân `is_holiday_off` chưa mô tả hết xung nhu cầu trước/trong/sau từng loại ngày lễ và đặc trưng trễ `lag >= 16` không bắt kịp biến động đột ngột này. **Hướng cải thiện:** Bổ sung biến khoảng cách tới ngày lễ lớn gần nhất (`days_to_holiday`, `days_after_holiday`) và biến tương tác `is_holiday_off × family`.
