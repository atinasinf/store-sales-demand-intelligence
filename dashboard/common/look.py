"""Màu và kiểu biểu đồ dùng chung: đen trắng, chỉ một màu nhấn."""

import plotly.graph_objects as go
import plotly.io as pio

INK = "#171717"  # số bán thật
ACCENT = "#3F62A7"  # dự báo và chỗ cần chú ý
GREY = "#CFCFCF"  # phần để so sánh
MUTED = "#5F5F5F"  # chữ phụ, đường tham chiếu
HAIRLINE = "#EDEDED"
ACCENT_EDGE = "rgba(63, 98, 167, 0.45)"
ACCENT_BAND = "rgba(63, 98, 167, 0.14)"

LOOK = "store_sales"
_axis = {
    "gridcolor": HAIRLINE,
    "zerolinecolor": "#D4D4D4",
    "zerolinewidth": 1,
    "linecolor": "#D4D4D4",
    "ticks": "",
    "automargin": True,
    "ticklabelstandoff": 6,
    "title": {"font": {"size": 12, "color": MUTED}},
}
pio.templates[LOOK] = go.layout.Template(
    layout={
        "font": {"family": "Arial, sans-serif", "size": 13, "color": MUTED},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "colorway": [ACCENT, INK, "#8A8A8A", GREY],
        "bargap": 0.42,
        "xaxis": {**_axis, "showgrid": False},
        "yaxis": _axis,
        "hoverlabel": {
            "bgcolor": "#FFFFFF",
            "bordercolor": "#D4D4D4",
            "font": {"family": "Arial, sans-serif", "size": 13, "color": INK},
        },
    },
    data={"bar": [go.Bar(textfont={"color": INK, "size": 13}, marker={"line": {"width": 0}})]},
)
