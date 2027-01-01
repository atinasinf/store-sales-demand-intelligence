# Store Sales: dự báo lượng bán 16 ngày tới

Website Streamlit trình bày kết quả dự báo lượng bán cho chuỗi siêu thị Favorita (Ecuador).

## Cách chạy website

Cần **Python 3.11**. Các lệnh dưới đây dùng PowerShell trên Windows.

**1. Tải code**

```powershell
git clone https://github.com/atinasinf/store-sales-demand-intelligence.git
cd store-sales-demand-intelligence
```

**2. Cài thư viện**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**3. Thêm dữ liệu**

Dữ liệu không nằm trên GitHub. Lấy file `du_lieu_web.zip` từ nhóm, chép vào thư mục dự án rồi giải nén:

```powershell
Expand-Archive du_lieu_web.zip -DestinationPath .
```

Giải nén đúng thì có file `data/warehouse/store_sales.duckdb`.

**4. Chạy**

```powershell
.venv\Scripts\python -m streamlit run dashboard/app.py
```

Mở http://localhost:8501. Mỗi lần bật lại web, mở trang **Bài toán** trước rồi mới sang trang khác.

## Nếu gặp lỗi

- **Báo "Thiếu kho dữ liệu"** hoặc **trang Kết quả ghi "Dữ liệu giả lập":** chưa giải nén dữ liệu đúng chỗ, xem lại bước 3.
- **Trang hiện thiếu giao diện:** mở trang Bài toán rồi tải lại.
