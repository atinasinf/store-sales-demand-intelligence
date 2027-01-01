"""Store Sales · điểm vào duy nhất của dashboard."""

from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import reorder
from common.data import daily_sales, load_filter_metadata, warehouse
from common.forecast import load_core_families
from common.formatting import compact, number
from common.look import GREY, INK, LOOK, MUTED
from common.ui import (
    card,
    lead,
    page_head,
    presenter_notes,
    presenter_toggle,
    read_metrics,
)

st.set_page_config(page_title="Store Sales", layout="wide")
st.html(Path(__file__).with_name("style.css"))

# Dùng y hệt trong Word và slide. Sửa ở đây thì phải sửa cả hai chỗ kia.
MAIN_QUESTION = (
    "Từ lịch sử bán hàng, khuyến mãi và lịch lễ, mô hình học máy có dự báo lượng bán 16 ngày tới "
    "chính xác hơn cách lấy lượng bán tuần vừa qua lặp lại cho 16 ngày tới không, "
    "và nên dự trữ thêm bao nhiêu hàng để hạn chế thiếu hàng?"
)
# Nhãn, câu hỏi, và địa chỉ các trang có câu trả lời.
SUB_QUESTIONS = (
    ("Quy luật mua sắm", "Lượng bán thay đổi thế nào theo ngày trong tuần, kỳ lương, khuyến mãi và ngày lễ?", ("TongQuan", "KhuyenMai_Le")),
    ("Độ chính xác dự báo", "Mô hình học máy dự báo chính xác hơn cách lấy lượng bán tuần vừa qua lặp lại cho 16 ngày tới bao nhiêu, và mỗi bước nâng cấp đóng góp bao nhiêu?", ("DuBao_ML_SafetyStock",)),
    ("Hiệu quả dữ liệu bổ sung", "Thêm đặc trưng phân cụm cửa hàng và phát hiện ngày bất thường có giúp dự báo tốt hơn không?", ("DuBao_ML_SafetyStock",)),
    ("Gợi ý dự trữ hàng", "Khoảng dự báo thấp–cao bao phủ bao nhiêu phần trăm lượng bán thực tế, và nên dự trữ thêm bao nhiêu hàng?", ("DuBao_ML_SafetyStock", "QuanLyCuaHang")),
)


@card("questions")
def questions():
    st.subheader("Câu hỏi nghiên cứu")
    with st.container(key="main_question"):
        st.markdown(f"**{MAIN_QUESTION}**")
    st.markdown(
        "Để trả lời câu hỏi trên, dự án tách thành bốn câu hỏi cụ thể, tương ứng với các trang tiếp theo:"
    )
    by_path = {page.url_path: page for page in pages}
    for i, (label, question, answered_in) in enumerate(SUB_QUESTIONS, 1):
        with st.container(key=f"question_{i}"):
            left, right = st.columns([3.6, 1])
            left.markdown(f"{i}. **{label}:** {question}")
            for path in answered_in:
                right.page_link(by_path[path], label=by_path[path].title)


def summary_block(question, *paragraphs):
    body = "".join(f"<p>{text}</p>" for text in paragraphs)
    st.html(
        f'<div class="summary"><strong>{question}</strong>{body}</div>'
    )


def forecast_summary(best, naive):
    better = best < naive
    change = number(100 * abs(1 - best / naive), 1)
    summary_block(
        "Học máy có dự báo chính xác hơn cách lấy lượng bán tuần vừa qua lặp lại cho 16 ngày tới không?",
        f"Có — giảm {change}% sai lệch" if better else f"Không — sai lệch tăng {change}%",
        "Trên cả 33 ngành hàng, nếu chỉ lấy lượng bán cùng thứ của tuần vừa qua lặp lại làm dự báo "
        f"cho 16 ngày tới, mỗi ngành tại một cửa hàng lệch trung bình {number(naive)} sản phẩm/ngày. "
        f"Dùng học máy {'sẽ giúp mức lệch giảm còn' if better else 'thì mức lệch là'} {number(best)} sản phẩm/ngày.",
    )


def reserve_summary(stores):
    """Cùng cách tính với trang Thử làm quản lý: mức Vừa phải, tính cho đủ 16 ngày."""
    families = tuple(load_core_families())
    enough, bare, extra = (
        number(v, 1)
        for v in reorder.measured_rates(
            16, reorder.LEVELS["Vừa phải"], families
        )
    )
    summary_block(
        "Nên dự trữ thêm bao nhiêu cho 16 ngày?",
        f"Thử trên {len(families)} ngành bán chạy nhất ở {stores} cửa hàng: nếu chỉ nhập đúng bằng mức "
        f"học máy dự báo, chỉ {bare}% cặp cửa hàng–ngành đủ hàng suốt 16 ngày (phần còn lại bị thiếu); "
        f"còn khi nhập thêm trung bình {extra}% so với mức dự báo đó (nhiều hay ít tùy độ biến động "
        f"từng ngành), tỷ lệ đủ hàng tăng lên {enough}%.",
    )


@card("summary")
def main_result(stores):
    metrics = read_metrics()
    st.subheader("Tóm tắt kết quả")
    try:
        models = metrics["models"]
        best = models[metrics["champion_model"]]["test_mae"]
        naive = models["seasonal_naive"]["test_mae"]
    except (KeyError, TypeError):
        st.info("Chưa có file kết quả nên chưa hiện được sai số.")
        return
    st.markdown(
        "Kết quả chạy các mô hình học máy trên tập dữ liệu local_test, "
        "gồm 16 ngày 31/07–15/08/2017 trong bộ dữ liệu gốc:"
    )
    with st.container(key="summary_columns"):
        left, right = st.columns(2, gap="medium")
        with left:
            forecast_summary(best, naive)
        if not reorder.missing_files():
            with right:
                reserve_summary(stores)


def monthly_chart(observed, last_day):
    """Tổng mỗi tháng. Tháng cuối chưa đủ ngày thì vẽ nét đứt để không giống cú tụt thật."""
    monthly = observed.set_index("date_key").daily_sales.resample("MS").sum(min_count=1)
    last_day = pd.Timestamp(last_day)
    partial = not last_day.is_month_end and len(monthly) > 1
    full = monthly.iloc[:-1] if partial else monthly
    fig = go.Figure(
        go.Scatter(
            x=full.index,
            y=full.values / 1e6,
            customdata=full.values,
            mode="lines",
            line={"color": INK, "width": 2.5},
            hovertemplate="%{x|%m/%Y} · %{customdata:,.2f}<extra></extra>",
            showlegend=False,
        )
    )
    if partial:
        tail = monthly.iloc[-2:]
        label = f"{last_day:%m/%Y} (đến {last_day:%d/%m})"
        fig.add_scatter(
            x=tail.index,
            y=tail.values / 1e6,
            mode="lines+markers",
            line={"color": GREY, "width": 2, "dash": "dot"},
            marker={"color": MUTED, "size": [0, 8]},
            customdata=tail.values,
            hovertemplate=[None, label + " · %{customdata:,.2f}<extra></extra>"],
            hoverinfo=["skip", "all"],
            showlegend=False,
        )
        fig.add_annotation(
            x=tail.index[-1],
            y=tail.iloc[-1] / 1e6,
            text=label,
            showarrow=False,
            xanchor="right",
            xshift=-9,
            font={"color": MUTED, "size": 12},
        )
    fig.update_layout(
        template=LOOK,
        height=270,
        margin={"l": 5, "r": 12, "t": 8, "b": 5},
        separators=",.",
        xaxis_tickformat="%m/%Y",
        yaxis_ticksuffix=" triệu",
        yaxis_tickformat=".0f",
        yaxis_rangemode="tozero",
        yaxis_ticklabelstandoff=8,
        xaxis_ticklabelstandoff=6,
    )
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


def home():
    head = page_head()
    head.title("Dự báo lượng bán 16 ngày tới")
    path, version = warehouse()
    source, bounds, labels, families = load_filter_metadata(path, version)
    if None in bounds:
        st.warning("Kho chưa có dữ liệu bán hàng.")
        return
    daily = daily_sales(path, version, source, *bounds, (), ())
    observed = daily[~daily.is_missing_day]
    if observed.empty:
        st.warning("Kho chưa có quan sát hợp lệ.")
        return
    with head:
        lead(
            "Siêu thị cần ước lượng trước lượng bán để nhập hàng vừa đủ: nhập thiếu thì mất khách, "
            "nhập dư thì tồn kho và hỏng hàng. Trên dữ liệu của chuỗi siêu thị Favorita (Ecuador), "
            "dự án dùng học máy để dự báo lượng bán trong 16 ngày tới cho từng ngành hàng tại từng cửa hàng, "
            "từ đó gợi ý lượng hàng cần đặt thêm."
        )
        presenter_notes(
            [
                "Mở đầu bằng chuyện đi siêu thị gặp kệ trống: đó là nhập thiếu. Rau héo phải bỏ là nhập dư.",
                "Đọc câu hỏi chính, rồi nói kết quả cho hai vế: sai số giảm bao nhiêu, và nên dự trữ thêm bao nhiêu.",
                "Các trang sau lần lượt trả lời từng câu hỏi.",
            ],
            [
                (
                    "Sao không đoán cho hôm nay?",
                    "Dữ liệu công khai dừng ở 15/08/2017, nên nhóm đóng vai như đang đứng ở ngày đó.",
                )
            ],
        )

    questions()
    main_result(len(labels))

    with card("data"):
        st.subheader("Dữ liệu")
        total = observed.daily_sales.sum()
        a, b, c, d = st.columns(4)
        a.metric("Tổng sản lượng bán", compact(total), help=number(total))
        b.metric("Cửa hàng", len(labels))
        c.metric("Ngành hàng", len(families))
        d.metric("Ngày quan sát", number(len(observed), 0))
        first_day, last_day = pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1])
        half_years = (last_day - first_day).days * 2 // 365.25 / 2  # làm tròn xuống nửa năm
        chart_note = "Biểu đồ dưới là tổng sản lượng bán theo từng tháng"
        if not last_day.is_month_end:
            have = "nửa tháng" if last_day.day == 15 else f"{last_day.day} ngày"
            chart_note += f" (tháng {last_day:%m/%Y} mới có {have} nên vẽ nét đứt)"
        st.caption(
            f"Dữ liệu kéo dài hơn {number(half_years, 1)} năm ({first_day:%d/%m/%Y}–{last_day:%d/%m/%Y}), "
            f"gồm {number(observed.rows_total.sum(), 0)} bản ghi bán hàng theo ngày "
            f"({len(labels)} cửa hàng × {len(families)} ngành hàng × {number(len(observed), 0)} ngày) — "
            "đủ dài để mô hình học chu kỳ mua sắm theo tuần, mùa và ngày lễ. "
            f"{chart_note}."
        )
        monthly_chart(observed, bounds[1])

    with card("next"):
        st.subheader("Xem tiếp")
        for page, summary in zip(pages[1:], PAGE_SUMMARIES, strict=True):
            with st.container(key=f"path_{page.url_path}"):
                left, right = st.columns([1, 2.6], vertical_alignment="center")
                left.page_link(page, label=page.title)
                right.markdown(summary)


pages = [
    st.Page(home, title="Bài toán", default=True),
    st.Page("pages/1_TongQuan.py", title="Nhịp mua hàng", url_path="TongQuan"),
    st.Page(
        "pages/2_KhuyenMai_Le.py", title="Khuyến mãi và lễ", url_path="KhuyenMai_Le"
    ),
    st.Page("pages/4_MayHoc.py", title="Máy học thế nào", url_path="MayHoc"),
    st.Page(
        "pages/3_DuBao_ML_SafetyStock.py",
        title="Kết quả",
        url_path="DuBao_ML_SafetyStock",
    ),
    st.Page(
        "pages/5_QuanLyCuaHang.py", title="Thử làm quản lý", url_path="QuanLyCuaHang"
    ),
]
PAGE_SUMMARIES = (
    "Lượng bán theo ngày trong tuần, kỳ lương và theo thời gian.",
    "Chênh lệch lượng bán khi có khuyến mãi hoặc nghỉ lễ.",
    "Cách mô hình học từ quá khứ và cách nhóm kiểm tra.",
    "Mức độ chính xác, yếu tố ảnh hưởng và những chỗ còn sai.",
    "Nhập số hàng đang có để nhận gợi ý đặt hàng.",
)
current = st.navigation(pages, position="hidden")
with st.sidebar:
    st.subheader("Store Sales")
    for page in pages:
        # Gắn tên riêng cho trang đang mở để style.css tô trắng trên menu đen.
        slot = st.container(key="nav_current") if page is current else st
        slot.page_link(page, label=page.title, width="stretch")
try:
    current.run()
except duckdb.Error as error:
    st.error("Không đọc được kho dữ liệu. Kiểm tra các bảng Gold và Mart.")
    st.caption(str(error).splitlines()[0])
presenter_toggle()
