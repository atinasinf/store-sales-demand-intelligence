"""Máy học và thi thế nào: dòng thời gian, quy tắc không xem trước, 5 đợt thi thử."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common.look import ACCENT, GREY, INK, LOOK, MUTED
from common import forecast
from common.data import daily_sales, load_filter_metadata, warehouse
from common.exams import daily_forecast, rounds, scores
from common.formatting import number
from common.ui import (
    HONESTY_NOTE,
    answers,
    card,
    controls,
    lead,
    page_head,
    presenter_notes,
    read_metrics,
)

STEPS = {
    "1. Học quá khứ": "Máy xem số bán thật từ 01/01/2013 tới hết 30/07/2017. Hình chỉ vẽ đoạn cuối.",
    "2. Che 16 ngày": "Nhóm giấu số bán của 31/07–15/08/2017. Máy không được thấy phần này.",
    "3. Đoán": "Máy đoán lượng bán cho từng cửa hàng, từng ngành, từng ngày trong 16 ngày bị che. Hình cộng tất cả lại.",
    "4. So với số thật": "Mở số thật ra và đo xem máy lệch bao nhiêu.",
}


def timeline_chart(observed, predicted, exam, step):
    past = observed[observed.index < exam.start].tail(42)
    fig = go.Figure()
    fig.add_scatter(
        x=past.index,
        y=past,
        name="Bán thật",
        mode="lines",
        line={"color": INK, "width": 2.4},
        hovertemplate="%{y:,.0f}<extra>Bán thật</extra>",
    )
    if step >= 2:
        fig.add_vrect(
            x0=exam.start - pd.Timedelta(hours=12),
            x1=exam.end + pd.Timedelta(hours=12),
            fillcolor="#F5F5F5",
            line_width=0,
            layer="below",
        )
        fig.add_annotation(
            x=exam.start + (exam.end - exam.start) / 2,
            y=1.06,
            yref="paper",
            text="16 ngày bị che" if step < 4 else "16 ngày kiểm thử",
            showarrow=False,
            font={"color": MUTED},
        )
    if step >= 3:
        fig.add_scatter(
            x=predicted.index,
            y=predicted.y_pred,
            name="Máy đoán",
            mode="lines+markers",
            line={"color": ACCENT, "width": 2.4},
            hovertemplate="%{y:,.0f}<extra>Máy đoán</extra>",
        )
    if step >= 4:
        fig.add_scatter(
            x=predicted.index,
            y=predicted.y_true,
            name="Bán thật",
            showlegend=False,
            mode="lines+markers",
            line={"color": INK, "width": 2.4},
            hovertemplate="%{y:,.0f}<extra>Bán thật</extra>",
        )
    # Khung hình giữ nguyên qua 4 bước để người xem thấy rõ phần được thêm vào.
    top = max(past.max(), predicted.y_true.max(), predicted.y_pred.max())
    fig.update_layout(
        template=LOOK,
        separators=",.",
        height=360,
        margin={"l": 10, "r": 15, "t": 40, "b": 10},
        xaxis_range=[past.index[0], exam.end + pd.Timedelta(days=1)],
        xaxis_tickformat="%d/%m",
        yaxis_range=[0, top * 1.08],
        yaxis_tickformat=",.0f",
        yaxis_title="Lượng bán cả chuỗi mỗi ngày",
        hovermode="x unified",
        showlegend=True,
        legend={"orientation": "h", "y": -0.12},
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def rounds_chart(plan):
    view_start = pd.Timestamp("2016-01-01")
    one_day = pd.Timedelta(days=1)
    fig = go.Figure()
    for name, color, begin, end in (
        ("Phần được học", GREY, [view_start] * len(plan), plan.learn_until + one_day),
        ("16 ngày phải đoán", ACCENT, plan.start, plan.end + one_day),
    ):
        begin = pd.to_datetime(pd.Series(list(begin)))
        fig.add_bar(
            y=plan.name_label,
            x=(end.reset_index(drop=True) - begin).dt.total_seconds() * 1000,
            base=begin,
            orientation="h",
            name=name,
            marker_color=color,
            hoverinfo="skip",
        )
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_layout(
        template=LOOK,
        barmode="overlay",
        bargap=0.45,
        height=290,
        margin={"l": 10, "r": 15, "t": 10, "b": 10},
        xaxis={
            "type": "date",
            "tickformat": "%m/%Y",
            "range": [view_start, pd.Timestamp("2017-09-01")],
        },
        legend={"orientation": "h", "y": -0.14},
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def rounds_table(plan, found):
    def score(model, key):
        value = found[model].get(key)
        return "—" if value is None else number(value, 4)

    lines = [
        "| | Học tới hết | Phải đoán | Máy (LightGBM) | Lấy lại số tuần trước |",
        "|:--|--:|--:|--:|--:|",
    ]
    lines += [
        f"| {r.name_label} | {r.learn_until:%d/%m/%Y} | {r.start:%d/%m}–{r.end:%d/%m/%Y} "
        f"| {score('lightgbm', r.key)} | {score('seasonal_naive', r.key)} |"
        for r in plan.itertuples()
    ]
    st.markdown("\n".join(lines))


def main():
    with page_head():
        st.title("Máy học và thi thế nào?")
        answers("Cách kiểm tra, làm cơ sở cho câu hỏi 2 và 3")
        lead(
            "Giống học sinh làm đề cũ rồi đi thi. Máy học từ số bán đã có, rồi phải đoán 16 ngày mà nó chưa được xem."
        )
        presenter_notes(
            [
                "Bấm lần lượt bốn bước trên hình. Dừng ở bước 2 và hỏi cả lớp: nếu máy thấy trước phần này thì điểm còn ý nghĩa không?",
                "Chốt một câu: khi đoán ngày mai, máy không được lén xem lượng bán của ngày mai.",
            ],
            [
                (
                    "Sao không chia ngẫu nhiên như các bài khác?",
                    "Chia ngẫu nhiên thì máy có thể học ngày 10 rồi đoán ngày 9, tức là đã biết trước tương lai. Ở đây ngày học luôn nằm trước ngày thi.",
                ),
                (
                    "Sao lại là 16 ngày?",
                    "Đề bài gốc yêu cầu đoán 16–31/08/2017, đúng 16 ngày. Nên mọi lần thi thử cũng dài 16 ngày.",
                ),
            ],
        )

    plan = rounds()
    plan["name_label"] = plan.pop("name")
    exam = plan.iloc[-1]
    with card("timeline"):
        path = Path(forecast.ARTIFACTS) / "predictions" / "lightgbm.parquet"
        if path.is_file():
            db, version = warehouse()
            source, bounds, _, _ = load_filter_metadata(db, version)
            daily = daily_sales(db, version, source, *bounds, (), ())
            daily = daily[~daily.is_missing_day]
            observed = daily.set_index(pd.to_datetime(daily.date_key)).daily_sales
            predicted = daily_forecast(str(path), path.stat().st_mtime_ns)
            names = list(STEPS)
            with controls():
                chosen = (
                    st.segmented_control(
                        "Bấm từng bước",
                        names,
                        default=names[-1],
                        required=True,
                    )
                    or names[-1]
                )
            st.markdown(STEPS[chosen])
            timeline_chart(observed, predicted, exam, names.index(chosen) + 1)
        else:
            st.info("Chưa có file dự báo nên chưa vẽ được hình dòng thời gian.")

    with card("allowed"):
        st.subheader("Khi đoán, máy được xem gì?")
        st.markdown(
            "Quy tắc: khi đoán ngày mai, máy không được lén xem lượng bán của ngày mai. "
            "Vì phải đoán trước 16 ngày, số bán gần nhất máy được dùng cũng cách ngày cần đoán ít nhất 16 ngày."
        )
        allowed, hidden = st.columns(2, gap="large")
        allowed.container(key="tile_allowed").markdown(
            "**Được xem**\n"
            "- Lượng bán từ 16 ngày trước trở về trước, và cùng kỳ năm trước\n"
            "- Lịch khuyến mãi và lịch nghỉ lễ, vì cửa hàng biết trước\n"
            "- Thứ, ngày, tháng, kỳ lương\n"
            "- Cửa hàng nào, ngành nào\n"
            "- Giá dầu của ít nhất 16 ngày trước"
        )
        hidden.container(key="tile_hidden").markdown(
            "**Không được xem**\n"
            "- Lượng bán trong 16 ngày cần đoán\n"
            "- Số lượt khách thanh toán trong 16 ngày đó\n"
            "- Giá dầu trong 16 ngày đó"
        )

    with card("rounds"):
        st.subheader("Thi thử 5 đợt trước khi kiểm thử")
        st.markdown(
            "Thi một lần có thể gặp may. Nhóm cho máy thi thử 5 đợt, mỗi đợt 16 ngày, "
            "rồi chọn cách dự báo theo điểm trung bình của 5 đợt đó."
        )
        rounds_chart(plan)
        st.caption(
            "Lần nào máy cũng học từ 01/01/2013, hình chỉ vẽ từ 2016. Đợt 1 rơi vào cùng mùa với 16 ngày kiểm thử, "
            "nhưng sớm hơn một năm."
        )
        found = scores(read_metrics())
        rounds_table(plan, found)
        trial = [found["lightgbm"].get(k) for k in plan.key[:-1]]
        average = (
            f" Trung bình 5 đợt của máy là {number(sum(trial) / len(trial), 4)}."
            if all(v is not None for v in trial)
            else ""
        )
        st.caption(
            f"Số trong bảng là điểm sai số RMSLE, càng thấp càng tốt, đủ 33 ngành.{average} "
            "Cách lấy lại số tuần trước chỉ được chấm ở hai đợt cuối, nên ba đợt đầu để trống."
        )

    with card("baseline"):
        st.subheader("Vì sao so với cách lấy lại số tuần trước?")
        st.markdown(
            "Muốn đoán thứ Hai tới, cách đơn giản nhất là lấy luôn số bán của thứ Hai gần nhất đã biết. "
            "Cách này không cần máy học. Nếu máy không hơn được nó thì không có lý do để dùng máy."
        )

    with st.expander("Xem thêm: chọn tham số và giới hạn của cách thi này"):
        st.markdown(
            "**Chọn tham số.** Trong mỗi đợt, 32 ngày cuối của phần được học dùng để quyết định khi nào máy nên "
            "ngừng học. Sau đó máy học lại trên toàn bộ phần được học rồi mới thi.\n\n"
            "**Điểm thi thử hơi lạc quan.** Nhóm dùng chính 5 đợt này để chọn tham số, nên điểm trung bình có thể "
            "đẹp hơn thực tế một chút.\n\n"
            f"**Về 16 ngày kiểm thử.** {HONESTY_NOTE}\n\n"
            "**Mỗi điểm của LightGBM** là trung bình 3 lần chạy với số ngẫu nhiên khác nhau. "
            "Riêng điểm kiểm thử là của mô hình đã chốt."
        )


main()
