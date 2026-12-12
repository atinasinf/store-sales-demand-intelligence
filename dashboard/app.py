"""DA-06: Trang chủ Dashboard Streamlit — Store Sales Demand Intelligence (SS-TSF-2026-V4).

Owner: TV3 | Reviewer: TV2
Reads read-only from DuckDB (`gold.mart_store_profile` / `gold.mart_kpi_daily` with
fallback to `gold.fact_sales_daily` & dimensions) using `@st.cache_data(ttl=3600)`.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import streamlit as st

st.set_page_config(
    page_title="Store Sales Demand Intelligence",
    page_icon="📊",
    layout="wide",
)

DB_PATH = Path("data/warehouse/store_sales.duckdb")


def _table_exists(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    """Check whether a DuckDB table exists using parameterized metadata query."""
    row = con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_schema = ?
          AND table_name = ?
        """,
        [schema, table],
    ).fetchone()
    return bool(row and row[0] > 0)


def _format_compact_number(value: float) -> str:
    """Format large sales numbers into readable compact units."""
    abs_val = abs(value)
    if abs_val >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f} tỷ"
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:,.2f} triệu"
    return f"{value:,.2f}"


@st.cache_data(ttl=3600)
def load_home_overview(db_path_str: str) -> dict[str, object]:
    """Load chain-wide summary KPIs from DuckDB (read-only, cached)."""
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        has_marts = _table_exists(con, "gold", "mart_store_profile") and _table_exists(
            con, "gold", "mart_kpi_daily"
        )
        if has_marts:
            store_row = con.execute(
                """
                SELECT
                    COUNT(*) AS total_stores,
                    COALESCE(SUM(total_sales), 0.0) AS total_sales
                FROM gold.mart_store_profile
                """
            ).fetchone()
            kpi_row = con.execute(
                """
                SELECT
                    COUNT(DISTINCT family) AS total_families,
                    MIN(date_key) AS min_date,
                    MAX(date_key) AS max_date
                FROM gold.mart_kpi_daily
                """
            ).fetchone()
            total_stores = int(store_row[0])
            total_sales = float(store_row[1])
            total_families = int(kpi_row[0])
            min_date, max_date = kpi_row[1], kpi_row[2]
        else:
            total_stores = int(
                con.execute("SELECT COUNT(*) FROM gold.dim_store").fetchone()[0]
            )
            total_families = int(
                con.execute("SELECT COUNT(*) FROM gold.dim_product_family").fetchone()[0]
            )
            fact_row = con.execute(
                """
                SELECT
                    MIN(date_key) AS min_date,
                    MAX(date_key) AS max_date,
                    COALESCE(SUM(sales), 0.0) AS total_sales
                FROM gold.fact_sales_daily
                """
            ).fetchone()
            min_date, max_date = fact_row[0], fact_row[1]
            total_sales = float(fact_row[2])

        return {
            "total_stores": total_stores,
            "total_families": total_families,
            "min_date": str(min_date) if min_date is not None else "N/A",
            "max_date": str(max_date) if max_date is not None else "N/A",
            "total_sales": total_sales,
            "using_marts": has_marts,
        }
    finally:
        con.close()


def _render_sidebar() -> None:
    """Render sidebar navigation summary for all 3 dashboard pages."""
    with st.sidebar:
        st.markdown("### 🏪 SS-TSF-2026-V4")
        st.caption("Store Sales Demand Intelligence")
        st.divider()
        st.markdown("**Điều hướng nhanh (3 trang)**")
        try:
            st.page_link("app.py", label="🏠 Trang chủ Dự án")
            st.page_link("pages/1_TongQuan.py", label="📈 1. Tổng quan Kinh doanh")
            st.page_link("pages/2_KhuyenMai_Le.py", label="🎯 2. Khuyến mãi & Ngày lễ")
            st.page_link(
                "pages/3_DuBao_ML_SafetyStock.py",
                label="🤖 3. Dự báo ML & Tồn kho An toàn",
            )
        except Exception:
            st.markdown(
                "- `1_TongQuan`: KPI chuỗi, xu hướng ngày/tuần, mùa vụ thứ & Payday.\n"
                "- `2_KhuyenMai_Le`: Hiệu ứng khuyến mãi, ngày lễ & xếp hạng cửa hàng.\n"
                "- `3_DuBao_ML_SafetyStock`: Dự báo 16 ngày & khoảng an toàn `[P10, P90]`."
            )
        st.divider()
        st.info(
            "Kho dữ liệu: `store_sales.duckdb` (`read_only=True`, cache 1 giờ)."
        )


def main() -> None:
    """Render the home page of the Store Sales Demand Intelligence dashboard."""
    _render_sidebar()

    st.title("📊 Store Sales Demand Intelligence (`SS-TSF-2026-V4`)")
    st.markdown(
        """
        Hệ thống phân tích kinh doanh và dự báo nhu cầu bán lẻ dựa trên bộ dữ liệu chuỗi siêu thị
        **Corporación Favorita (Ecuador)**:
        - **Tầm dự báo (`horizon`):** **16 ngày** liên tiếp khớp với bài toán vận hành thực tế.
        - **Quản trị rủi ro tồn kho:** Mô hình hồi quy phân vị cung cấp khoảng dự báo bất định
          **`[P10, P90]`** (kèm dự báo điểm `P50`) để cân bằng chi phí lưu kho và rủi ro thiếu hàng.
        """
    )

    if not DB_PATH.is_file():
        st.error(
            f"Không tìm thấy kho dữ liệu `{DB_PATH}`. "
            "Vui lòng chạy pipeline Giai đoạn 1 (`DE-03` → `DE-07`) trước khi mở Dashboard."
        )
        st.stop()

    overview = load_home_overview(str(DB_PATH))

    st.subheader("Chỉ số Tổng quan Chuỗi siêu thị")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tổng số Cửa hàng", f"{overview['total_stores']:,}")
    col2.metric("Tổng số Ngành hàng", f"{overview['total_families']:,}")
    col3.metric(
        "Dải ngày Lịch sử",
        f"{overview['min_date']} → {overview['max_date']}",
    )
    col4.metric(
        "Tổng Doanh số Toàn chuỗi",
        _format_compact_number(float(overview["total_sales"])),
        help=f"Giá trị chính xác: {float(overview['total_sales']):,.2f}",
    )

    source_note = (
        "Đang đọc từ bảng tầng Marts (`gold.mart_store_profile`, `gold.mart_kpi_daily`)."
        if overview["using_marts"]
        else "Chưa có bảng `gold.mart_*` (DA-05); đang tự động đọc trực tiếp từ `gold.fact_sales_daily` & `gold.dim_*`."
    )
    st.caption(source_note)

    st.divider()
    st.subheader("Cấu trúc 3 trang phân tích của Dashboard")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("#### 1. `1_TongQuan` — Tổng quan Kinh doanh")
        st.write(
            "Theo dõi 4 KPI vận hành chính, xu hướng doanh số theo Ngày/Tuần, "
            "mùa vụ theo Thứ trong tuần và tác động chu kỳ trả lương (`Payday Lift %`)."
        )
    with p2:
        st.markdown("#### 2. `2_KhuyenMai_Le` — Khuyến mãi & Ngày lễ")
        st.write(
            "Định lượng hiệu quả `onpromotion`, tách bạch 3 tín hiệu lễ (`is_holiday_off`, "
            "`is_work_day`, `is_event`), Top 10 Core Families và phân tích Zero-sales."
        )
    with p3:
        st.markdown("#### 3. `3_DuBao_ML_SafetyStock` — Dự báo & Tồn kho")
        st.write(
            "So sánh hiệu năng mô hình (`RMSLE`, `MAE`), trực quan hóa đường dự báo 16 ngày "
            "kèm dải bất định `[P10, P90]` và khuyến nghị Safety Stock."
        )


if __name__ == "__main__":
    main()
