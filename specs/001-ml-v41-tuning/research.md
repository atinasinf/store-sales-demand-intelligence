# Research & Architectural Decisions — ML v4.1 (`001-ml-v41-tuning`)

Tài liệu hợp nhất mọi quyết định kỹ thuật đã chốt từ quá trình rà soát 3 thành viên (TV1, TV2, TV3) và kiểm toán Đặc tả `v4.1` (`24/12/2026`).

---

### D1. Chiến lược 5-Fold Expanding CV tách rạch ròi 3 vai trò kiểm định
- **Decision**: Dùng 5 fold (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`), mỗi fold gồm `inner_train` → `inner_val` (`32` ngày cuối Train, **CHỈ** cho `early_stopping(100)`) → `outer_val` (`16` ngày, **CHỈ** cho Optuna & chọn Champion). Hiệu chỉnh CQR chạy trên dự báo **out-of-fold** sau khi chốt siêu tham số.
- **Rationale**: Thực tế `v4` cho thấy `inner_val` `16` ngày quá nhiễu (LightGBM tụt `690–1037 → 143–195` cây, CatBoost `1500 → 554`, Quantile `p90 → 208`). Dùng chung `outer_val` cho cả `ES`, `Optuna` và `CQR` tạo lạc quan giả tạo và làm CQR bị non.
- **Alternatives considered**: (a) Giữ 2 fold `16` ngày gốc → loại vì quá dễ overfit vào tháng 6–7/2017; (b) 1 khối dài `60` ngày liền mạch → loại vì biến `lag >= 16` ở ngày `T+40..T+55` lệch phân phối so với dự báo trực tiếp `16` ngày từ 1 mốc `T`.

### D2. Chống rò rỉ nội bộ `features_full.py` (`fit_end_date`)
- **Decision**: Bổ sung tham số `fit_end_date` để `IsolationForest` (`DS-02`), `KMeans` (`DS-03`), `StandardScaler`, `OneHotEncoder`, và `CategoricalDtype` **chỉ `fit` trên `inner_train`** (trước ngày bắt đầu `inner_val`), rồi mới `transform`/gán sang `inner_val` và `outer_val`.
- **Rationale**: Thành viên B phát hiện `features_full.py` hiện học K-Means/IF trên toàn bộ Train *trước* khi LightGBM cắt `inner_val` → khiến `inner_val` không hoàn toàn độc lập khi chọn điểm dừng.
- **Alternatives considered**: Fit trên toàn Train rồi mới cắt `inner_val` → loại vì vi phạm nguyên tắc độc lập của `inner_val`.

### D3. Quy tắc `Refit` 100% Train chống mượn `best_iteration` tương lai
- **Decision**:
  - Với từng fold CV (`fold_1`, `fold_2`, ...): refit trên 100% Train `<= train_end` bằng `best_iteration` từ `inner_val` của **chính fold đó**.
  - Với `local_test` (`2017-07-31..2017-08-15`): refit trên 100% Train `<= 2017-07-30` bằng `ceil(mean(best_iteration))` của 3 fold gần nhất năm 2017 (`cv_recent_2`, `fold_1`, `fold_2`).
  - Zero Truncation: đặt trần `5000` cây, tự nhân đôi lên `10000 → 20000` nếu `best_iteration >= n_estimators - 100`.
- **Rationale**: Bỏ phí `16–32` ngày gần nhất của Train gây mất tín hiệu quan trọng; ngược lại, lấy trung bình cả 5 fold (lệch kích thước ~25% giữa 2016 và 2017) nhân tùy tiện `1.05` hoặc mượn `best_iteration` của fold tương lai là thiếu chặt chẽ.
- **Alternatives considered**: `mean(5 folds) * 1.05` → loại.

### D4. Loại bỏ `promo_lead_1` — chỉ dùng đặc trưng khuyến mãi nhân quả
- **Decision**: Thay `promo_lead_1` bằng bộ biến nhân quả 100% an toàn đến đúng ngày `d`: `promo_roll_mean_7`, `promo_roll_mean_28`, `promo_ratio_28d`, `promo_lag_1`, `promo_lag_7`.
- **Rationale**: `test.csv` Kaggle chỉ có đến `T+16` (`2017-08-31`), không có `T+17` (`2017-09-01`). Dùng `shift(-1)` trên bảng đầy đủ sẽ làm `fold_1`/`fold_2` nhìn lén sang `T+17` còn `local_test` bị thiếu biên.
- **Alternatives considered**: Dùng `promo_lead_1` kèm `ffill` ở biên → loại vì không nhất quán giữa các fold CV và `local_test`.

### D5. Lọc `pre-opening zeros` theo `first_positive_sale_date` từng fold (giữ cửa hàng 0 bán dương)
- **Decision**: Tính `first_positive_sale_date` **CHỈ trong tập Train của từng fold**. Loại các dòng trước mốc đó khỏi hàm mất mát khi `fit` (giữ trong lưới để tính lag). Nếu cửa hàng chưa có ngày bán dương nào trong Train fold đó (vd `CH #52` ở `cv_season` `08/2016`), **giữ lại toàn bộ dòng bằng 0** của cửa hàng đó. Tuyệt đối **không** lọc Validation/Test.
- **Rationale**: `222.057` dòng (`7.40%` Train) trước lần bán dương đầu tiên kéo bias âm; xóa sạch cửa hàng 0 bán dương sẽ làm mất mã `store_nbr` khỏi `CategoricalDtype`.
- **Alternatives considered**: Tính `first_positive_sale_date` toàn cục `2013–2017` → loại vì rò rỉ tương lai.

### D6. Xử lý `NaN` của `sales_lag_364` cho Ridge Regression
- **Decision**: Mở rộng lưới `alpha = np.logspace(-2, 5, 15)` (kiểm tra không chạm biên). Giữ Ridge trên `X_base` chuẩn (không có `sales_lag_364`) làm mốc tuyến tính sạch; nếu thử Ridge với `Feature v2` thì bắt buộc cắt dữ liệu huấn luyện từ **`2014-01-01`**.
- **Rationale**: `sales_lag_364` làm toàn bộ năm `2013` bị `NaN`; `SimpleImputer(median)` sẽ nhồi trung vị cả chuỗi vào năm `2013` làm méo hệ số tuyến tính.
- **Alternatives considered**: Để nguyên `SimpleImputer(median)` → loại.

### D7. `Asymmetric CQR` (tách 2 đuôi) thay cho CQR đối xứng
- **Decision**: Trên dự báo **out-of-fold** thang `log1p`, tính riêng `q_lo` từ `s_lo = z_lo - z_true` (phân vị `90%`) và `q_hi` từ `s_hi = z_true - z_hi` (phân vị `90%`). Chấp nhận `q_lo`/`q_hi` âm hoặc dương. Tùy chọn kiểm chứng thêm Group-wise theo từng ngành Top 10. Luôn `np.sort` đảm bảo `0 <= P10 <= P50 <= P90`.
- **Rationale**: Dữ liệu thật `local_test` lệch nặng 1 bên (`18.03% < P10`, `CLEANING` `29.63%`, trong khi `> P90` chỉ `8.82%`).
- **Alternatives considered**: CQR đối xứng 1 hằng số chung → loại vì làm `P90` phình to tốn chi phí tồn kho an toàn.

### D8. `MedianPruner` với `running_mean` tích lũy & `StopOnPlateau(COMPLETE only)`
- **Decision**: Báo cáo `running_mean` tích lũy qua thứ tự fold cố định `0..k` trước khi gọi `trial.should_prune()`; `StopOnPlateau` chỉ đếm trial ở trạng thái `COMPLETE`.
- **Rationale**: `cv_season` và `cv_recent_1` khác mặt bằng sai số nên report từng fold lẻ làm prune oan; tính cả trial `PRUNED`/`FAILED` vào patience làm dừng sớm giả tạo.
- **Alternatives considered**: Report RMSLE từng fold đơn lẻ → loại.

### D9. Chọn `X_base` vs `X_full` khách quan & loại bỏ 2 mẹo Kaggle kém hiệu quả
- **Decision**: Bỏ hardcode `X_full` trong `model_lgbm.py`; chọn `X_base` hay `X_full` hoàn toàn theo `CV Mean RMSLE` (3 seeds `[42, 100, 2026]`). Không tốn công triển khai blend 50/50 LightGBM+CatBoost hoặc luật 21 ngày toàn 0.
- **Rationale**: Thành viên C ghi nhận SHAP `H6+H7 = 0.19%` và `X_full` thua `X_base` trên `local_test` (`+0.0123`); Thành viên B kiểm thử thực tế cho thấy blend 50/50 làm tệ `val_mean` (`0.398254 → 0.399617`) và luật 21 ngày chỉ giảm `0.000042` nhưng sai 64 dòng dương.
- **Alternatives considered**: Ép xuất `X_full` mặc định → loại.
