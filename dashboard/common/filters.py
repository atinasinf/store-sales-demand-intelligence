import streamlit as st

from .data import load_filter_metadata, warehouse
from .families import with_code


def reset_filters():
    """Đổi khóa để trình duyệt vẽ ô lọc mới. Giữ khóa cũ thì ô vẫn hiện lựa chọn trước đó."""
    state = st.session_state
    state.pop("ss_filters", None)
    state.ss_filter_round = state.get("ss_filter_round", 0) + 1


def history_filters():
    path, version = warehouse()
    source, bounds, labels, families = load_filter_metadata(path, version)
    if None in bounds or not labels or not families:
        st.warning("Kho chưa có dữ liệu bán hàng.")
        st.stop()

    # Widget keys are removed on navigation. Keep a separate per-session copy.
    state = st.session_state
    saved = state.get("ss_filters", {})
    dates = saved.get("dates", bounds)
    if not bounds[0] <= dates[0] <= dates[-1] <= bounds[1]:
        dates = bounds
    suffix = state.get("ss_filter_round", 0)
    with st.sidebar:
        st.divider()
        st.markdown("**Bộ lọc lịch sử**")
        selected = st.date_input(
            "Khoảng thời gian",
            dates,
            min_value=bounds[0],
            max_value=bounds[1],
            format="DD/MM/YYYY",
            key=f"history_dates_{suffix}",
        )
        stores = st.multiselect(
            "Cửa hàng",
            list(labels),
            format_func=labels.get,
            default=[v for v in saved.get("stores", []) if v in labels],
            placeholder=f"Tất cả {len(labels)} cửa hàng",
            key=f"history_stores_{suffix}",
        )
        groups = st.multiselect(
            "Ngành hàng",
            families,
            format_func=with_code,
            default=[v for v in saved.get("groups", []) if v in families],
            placeholder=f"Tất cả {len(families)} ngành",
            key=f"history_groups_{suffix}",
        )
        padding = st.checkbox(
            "Hiển thị thông tin ngày bù lịch",
            saved.get("padding", False),
            key=f"history_padding_{suffix}",
        )
        st.button(
            "Đặt lại bộ lọc",
            icon=":material/restart_alt:",
            on_click=reset_filters,
            width="stretch",
        )
    start, end = (selected[0], selected[-1]) if selected else bounds
    if start > end:
        st.warning("Hãy chọn ngày bắt đầu trước ngày kết thúc.")
        st.stop()
    state.ss_filters = {
        "dates": (start, end),
        "stores": stores,
        "groups": groups,
        "padding": padding,
    }
    st.caption(
        f"{start:%d/%m/%Y} – {end:%d/%m/%Y}  ·  {len(stores or labels)} cửa hàng  ·  "
        f"{len(groups or families)} ngành hàng  ·  Chỉ tính ngày có quan sát"
    )
    scope = (
        path,
        version,
        source,
        start,
        end,
        tuple(sorted(stores)),
        tuple(sorted(groups)),
    )
    return scope, labels, padding
