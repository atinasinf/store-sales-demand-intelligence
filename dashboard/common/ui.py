"""Thành phần chữ dùng chung cho mọi trang."""

import html
import json
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

from . import forecast

PRESENTER_KEY = "presenter_notes"

HONESTY_NOTE = (
    "Nhóm đã xem lỗi của bản đầu tiên trên chính 16 ngày này rồi mới thiết kế các biến mới. "
    "Vì vậy đây là kiểm chứng sau khi phân tích lỗi, không phải bài thi kín lần đầu mở."
)


def page_head():
    """Nền trắng đầu trang: tên trang và lời mở đầu."""
    return st.container(key="page_head")


@contextmanager
def card(name):
    """Một mục của trang, đóng trong ô riêng. Tiêu đề đầu ô thành dải tiêu đề (style.css).

    Dùng được cả `with card("x"):` lẫn `@card("x")` trên hàm vẽ trọn một mục.
    """
    with st.container(key=f"card_{name}"):
        yield


def tile(name):
    """Phần nhỏ trong ô: nền xám nhạt, không kẻ viền."""
    return st.container(key=f"tile_{name}")


def controls():
    """Dải nút chọn nằm trên cùng của ô."""
    return st.container(key="controls")


def lead(text):
    """Câu hỏi hoặc lời mở đầu của trang."""
    st.html(f'<p class="lead">{html.escape(text)}</p>')


def answers(text):
    """Dòng nhỏ dưới tiêu đề: trang này trả lời câu hỏi số mấy ở trang Bài toán."""
    st.caption(text)


def presenter_notes(points, questions=()):
    """Lời dẫn thuyết trình, chỉ hiện khi người trình bày bật ở thanh bên."""
    if not st.session_state.get(PRESENTER_KEY):
        return
    items = "".join(f"<li>{html.escape(p)}</li>" for p in points)
    if questions:
        items += "".join(
            f"<li><strong>Nếu bị hỏi: {html.escape(q)}</strong><br>{html.escape(a)}</li>"
            for q, a in questions
        )
    st.html(
        f'<div class="presenter-cue"><strong>Gợi ý lời dẫn</strong><ul>{items}</ul></div>'
    )


def presenter_toggle():
    with st.sidebar:
        st.divider()
        st.checkbox(
            "Bật gợi ý thuyết trình",
            key=PRESENTER_KEY,
            help="Hiện lời dẫn ngắn cho người đang trình bày.",
        )


def read_metrics():
    """Đọc metrics.json. Thiếu hoặc hỏng thì trả None để trang vẫn mở được."""
    try:
        return json.loads(
            (Path(forecast.ARTIFACTS) / "metrics.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
