import streamlit as st

from .data import load_filter_metadata, warehouse


def reset_filters():
    for key in (
        "ss_filters",
        "history_dates",
        "history_stores",
        "history_groups",
        "history_padding",
    ):
        st.session_state.pop(key, None)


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
    with st.sidebar:
        st.divider()
        st.markdown("**Bộ lọc lịch sử**")
        selected = st.date_input(
            "Khoảng thời gian",
            dates,
            min_value=bounds[0],
            max_value=bounds[1],
            format="DD/MM/YYYY",
            key="history_dates",
        )
        stores = st.multiselect(
            "Cửa hàng",
            list(labels),
            format_func=labels.get,
            default=[v for v in saved.get("stores", []) if v in labels],
            placeholder=f"Tất cả {len(labels)} cửa hàng",
            key="history_stores",
        )
        groups = st.multiselect(
            "Ngành hàng",
            families,
            default=[v for v in saved.get("groups", []) if v in families],
            placeholder=f"Tất cả {len(families)} ngành",
            key="history_groups",
        )
        padding = st.checkbox(
            "Hiển thị thông tin ngày bù lịch",
            saved.get("padding", False),
            key="history_padding",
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
