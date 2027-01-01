# DS-11 / T033 (Final): Phân tích Sai số Mô hình Champion (`lightgbm`)

## 1. Phạm vi & Cấu hình chạy
- **Chế độ:** `final` (`is_final = true`)
- **Mô hình đối chứng (Mốc 0):** `lightgbm` (`data/artifacts_m0_v4/predictions/lightgbm.parquet`)
- **Mô hình phân tích (Mốc 3):** `lightgbm` (`selected_feature_set = X_base_v2`, `primary_seed = 42`)
- **Quyết định Champion (T030):** `lightgbm` — lower cv_5fold_mean_rmsle (0.399422 vs 0.396510; |delta|=0.002912 >= 0.0005)
- **Môi trường chạy thực tế:** Python `3.13.1` (cấu hình nghiệm thu thống nhất: Python 3.11).
- **Tổng quan 3 split (85.536 dòng):** `RMSLE 0,4087 → 0,3870` (`5,32%`), `MAE 64,46 → 55,40` (`14,06%`).

> **Lưu ý học thuật:** Nhóm thiết kế các cải tiến v4.1 sau khi phân tích sai số Mốc 0, trong đó có các quan sát trên `local_test`. Kết quả lần này là kiểm chứng sau phân tích lỗi; nhóm chưa có thêm tập kiểm thử độc lập mới. So sánh Mốc 0 với Mốc 3 phản ánh thay đổi tổng hợp, không tách riêng từng đặc trưng.

## 2. Kết quả tổng thể & Theo khối thời gian
| Phạm vi | Số dòng | RMSLE M0 → M3 | MAE M0 → M3 | Bias M0 → M3 | Giảm RMSLE | Giảm MAE |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ 3 split | 85.536 | 0,408742 → 0,387004 | 64,46 → 55,40 | -7,17 → -11,62 | 5,32% | 14,06% |
| `fold_1` | 28.512 | 0,385209 → 0,372823 | 55,17 → 49,36 | -1,65 → -11,18 | 3,22% | 10,53% |
| `fold_2` | 28.512 | 0,411299 → 0,401794 | 64,24 → 59,84 | -21,85 → -29,49 | 2,31% | 6,85% |
| `local_test` | 28.512 | 0,428553 → 0,385849 | 73,98 → 57,00 | +1,99 → +5,80 | 9,96% | 22,95% |

*Tham chiếu phụ CatBoost M0 → M3 (`local_test`):* `RMSLE 0,428433 → 0,388156` (`9,40%`), `MAE 80,75 → 60,30` (`25,33%`).

![So sánh M0 vs M3 theo split](figures/error_m0_vs_m3.png)

## 3. Bốn chiều phân tích DS-11 (dùng phân nhóm v4.1)
*Ghi chú: Nhóm cụm cửa hàng được phân nhóm lại theo cấu hình v4.1 (`n_init=100`, `k_candidates=[3,4,5,6]`) trên Train từng split (để phân tích hậu kiểm — lưu ý mô hình M3 được chọn dùng `X_base_v2` nên không đưa `ml_cluster_id` làm biến đầu vào).* *Nhãn cụm cùng số giữa các fold có thể chứa tập cửa hàng khác nhau.*

### Chiều 1 — Theo cụm cửa hàng (`ml_cluster_id`)
| ml_cluster_id | samples | rmsle_m0 | rmsle_m3 | mae_m0 | mae_m3 | bias_m3 | rmsle_improvement_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 33.792 | 0,4155 | 0,3940 | 60,91 | 52,53 | -12,12 | 5,17% |
| 2 | 10.560 | 0,4105 | 0,3936 | 64,77 | 58,59 | -23,73 | 4,12% |
| 0 | 30.096 | 0,4040 | 0,3919 | 48,82 | 41,94 | -7,93 | 2,98% |
| 3 | 11.088 | 0,3991 | 0,3432 | 117,43 | 97,60 | -8,63 | 14,00% |

**Đặc điểm cụm trên `local_test` Train:**
| ml_cluster_id | n_stores | avg_daily_sales | cv_sales | weekend_share | promo_lift | persona_label |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 19 | 9758,23 | 0,31 | 0,32 | 5,95 | Cụm Cơ sở Ổn định (Low CV & Ngày thường) |
| 1 | 22 | 10389,62 | 0,43 | 0,36 | 6,82 | Cụm Trung bình Biến động cao (High CV & Weekend) |
| 2 | 6 | 13127,73 | 0,32 | 0,37 | 11,28 | Cụm Nhạy cảm Khuyến mãi mạnh (High Promo-Lift) |
| 3 | 7 | 28818,70 | 0,43 | 0,39 | 5,60 | Cụm Flagship Doanh số đỉnh & Cuối tuần cao |

![Sai số theo cụm cửa hàng](figures/error_by_cluster.png)

### Chiều 2 — Top 5 ngành hàng sai số cao nhất
**Theo RMSLE M3:**
| family | samples | rmsle_m0 | rmsle_m3 | mae_m0 | mae_m3 | bias_m3 | rmsle_improvement_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GROCERY II | 2.592 | 0,6507 | 0,6393 | 12,58 | 12,22 | -6,96 | 1,74% |
| LINGERIE | 2.592 | 0,6229 | 0,6164 | 3,37 | 3,33 | -1,29 | 1,04% |
| SCHOOL AND OFFICE SUPPLIES | 2.592 | 0,7209 | 0,5673 | 19,97 | 13,89 | -10,46 | 21,31% |
| CELEBRATION | 2.592 | 0,5578 | 0,5425 | 5,19 | 5,05 | -1,20 | 2,75% |
| HARDWARE | 2.592 | 0,5283 | 0,5229 | 1,06 | 1,05 | -0,37 | 1,03% |

**Theo MAE M3:**
| family | samples | rmsle_m0 | rmsle_m3 | mae_m0 | mae_m3 | bias_m3 | mae_improvement_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BEVERAGES | 2.592 | 0,2261 | 0,2076 | 527,65 | 472,64 | -144,82 | 10,43% |
| GROCERY I | 2.592 | 0,1593 | 0,1362 | 507,35 | 412,97 | -99,68 | 18,60% |
| CLEANING | 2.592 | 0,3055 | 0,2912 | 254,05 | 236,77 | -84,42 | 6,80% |
| PRODUCE | 2.592 | 0,1634 | 0,1312 | 231,63 | 177,70 | +28,53 | 23,28% |
| DAIRY | 2.592 | 0,1523 | 0,1241 | 91,97 | 71,37 | +24,18 | 22,40% |

![Top 5 ngành hàng](figures/error_top5_family.png)

### Chiều 3 — Theo trạng thái khuyến mãi (`onpromotion`)
| promotion_group | samples | rmsle_m0 | rmsle_m3 | mae_m0 | mae_m3 | bias_m3 | rmsle_improvement_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Promotion | 48.752 | 0,4543 | 0,4423 | 9,69 | 8,68 | -2,65 | 2,65% |
| Promotion | 36.784 | 0,3391 | 0,2984 | 137,06 | 117,31 | -23,52 | 11,99% |

![Sai số theo khuyến mãi](figures/error_by_promotion.png)

### Chiều 4 — Theo tỷ lệ Zero-Sales (`zero_rate > 50%` vs `<= 50%`)
*(`zero_rate` tính trên ngày quan sát `~is_missing_day` của Train từng split, không rò rỉ tương lai.)*

| zero_group | samples | rmsle_m0 | rmsle_m3 | mae_m0 | mae_m3 | bias_m3 | rmsle_improvement_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| High Zero-Sales | 21.664 | 0,4027 | 0,3919 | 21,31 | 19,14 | -7,67 | 2,68% |
| Low Zero-Sales | 63.872 | 0,4108 | 0,3853 | 79,10 | 67,69 | -12,96 | 6,19% |

![Sai số theo Zero-Sales](figures/error_by_zero_sales.png)

### Kiểm chứng bổ sung theo Ngày nghỉ & Cờ sự kiện gốc EDA
*Lưu ý: `is_event` ở bảng dưới là cờ sự kiện gốc từ EDA (`ml_base_dataset.parquet`), không phải biến `is_event_clean` của Feature v2.*

| is_holiday_off | samples | RMSLE | MAE | bias |
| --- | --- | --- | --- | --- |
| 1 | 2.541 | 0,4082 | 72,20 | +18,59 |
| 0 | 82.995 | 0,3863 | 54,88 | -12,55 |

| is_event | samples | RMSLE | MAE | bias |
| --- | --- | --- | --- | --- |
| 0 | 85.536 | 0,3870 | 55,40 | -11,62 |

## 4. Ba trường hợp trọng tâm T033 trên `local_test`
| Trường hợp | Số dòng | RMSLE M0 → M3 | MAE M0 → M3 | Bias M0 → M3 | Giảm RMSLE | Giảm MAE |
|---|---:|---:|---:|---:|---:|---:|
| `SCHOOL AND OFFICE SUPPLIES` | 864 | 1,000045 → 0,637045 | 53,05 → 34,66 | -51,63 → -25,65 | 36,30% | 34,66% |
| Cuối tuần 12–13/08/2017 | 3.564 | 0,450882 → 0,387892 | 115,10 → 58,24 | +83,16 → +12,27 | 13,97% | 49,40% |
| `CLEANING` (dự báo điểm) | 864 | 0,295829 → 0,248342 | 282,83 → 237,52 | +43,42 → +50,53 | 16,05% | 16,02% |

*(Ba dòng trên là các lát cắt của `local_test`, có thể chồng lấn.)*

### 4.1. `SCHOOL AND OFFICE SUPPLIES` (mùa tựu trường)
- `RMSLE`: `1,000045 → 0,637045` (giảm `36,30%`).
- `Bias`: `-51,63 → -25,65` — mức hụt mùa vụ giảm mạnh nhưng mô hình **vẫn dự báo thấp hơn thực tế**.

![SCHOOL AND OFFICE SUPPLIES](figures/error_school_supplies.png)

### 4.2. Cuối tuần 12–13/08/2017
| Ngày | Số dòng | RMSLE M0 → M3 | MAE M0 → M3 | Bias M0 → M3 |
|---|---:|---:|---:|---:|
| 12/08/2017 | 1.782 | 0,450955 → 0,385145 | 122,44 → 59,23 | +84,41 → +8,99 |
| 13/08/2017 | 1.782 | 0,450808 → 0,390620 | 107,76 → 57,26 | +81,91 → +15,56 |

- Cả hai ngày đều giảm mạnh mức dự báo thừa (`Bias` gộp `+83,16 → +12,27`, `MAE` giảm `49,40%`). Không quy toàn bộ cải thiện cho riêng một biến ngày lễ.

![Cuối tuần 12–13/08/2017](figures/error_holiday_weekend.png)

### 4.3. `CLEANING` (dự báo điểm & khoảng dự báo P10–P90)
- **Dự báo điểm:** `RMSLE` giảm `16,05%` và `MAE` giảm `16,02%`, **nhưng `Bias` tăng từ `+43,42` lên `+50,53`** (dự báo thừa nhẹ nhiều hơn).
- **Khoảng dự báo (T031):** Độ phủ P10–P90 tăng từ `60,19%` lên `67,48%` (`+7,29` điểm phần trăm, mức danh nghĩa `80%`); dưới P10: `29,63% → 25,58%`, trên P90: `10,19% → 6,94%`, crossing: `0,00%`, độ rộng TB: `516,27 → 547,47`.

![CLEANING](figures/error_cleaning.png)

## 5. Nguyên nhân gốc được kiểm chứng, hạn chế còn lại & hướng tiếp theo
1. **Cụm cửa hàng & khuyến mãi (Chiều 1 & Chiều 3):** Cụm `1` có `RMSLE` cao nhất (`0,3940`, `MAE = 52,53`), trong khi Cụm `3` thấp nhất (`0,3432`, `MAE = 97,60`). Nhóm `Promotion` có `RMSLE = 0,2984` (`-32,52%` so với `No Promotion` `0,4423`), nhưng `MAE` đạt `117,31` (gấp `13,5×` mức `8,68`, `bias = -23,52` vs `-2,65`).
2. **Mùa vụ ngắn hạn & nhu cầu gián đoạn (Chiều 2 & Chiều 4):** `GROCERY II` dẫn đầu RMSLE (`0,6393`, `MAE = 12,22`, `bias = -6,96`). Nhóm `High Zero-Sales` đạt `RMSLE = 0,3919` (`+1,72%` so với `Low Zero-Sales` `0,3853`), `MAE = 19,14` vs `67,69`, tỷ lệ lệch trên nền TB: `-5,73%` vs `-2,18%`.
3. **Ngày nghỉ lễ (`is_holiday_off`):** Trên `2.541` quan sát ngày nghỉ, `RMSLE = 0,4082` (`MAE = 72,20`) so với ngày thường `RMSLE = 0,3863` (`MAE = 54,88`, chênh `+5,67%`).
4. **Hạn chế còn lại & đề xuất:** Bias âm ở `fold_1`/`fold_2` và `SCHOOL AND OFFICE SUPPLIES` vẫn tồn tại; `CLEANING` có `bias` tăng nhẹ dù RMSLE/MAE đều giảm. Giai đoạn 2 nên thử nghiệm mô hình hai bước (Hurdle) cho ngành bán thưa, dự báo trực tiếp theo mùa vụ đặc thù và hiệu chỉnh khoảng P10–P90 theo ngành hàng (`Group-wise CQR`).
