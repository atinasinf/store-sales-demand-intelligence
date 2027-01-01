"""Trang Kết quả: dự báo 16 ngày kiểm thử, so các cách dự báo và giải thích mô hình."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import common.forecast as ui_forecast
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common.look import ACCENT, ACCENT_BAND, ACCENT_EDGE, GREY, INK, LOOK
from common import errors, reorder
from common.families import NAMES, with_code
from common.forecast import (
    MODEL_KEYS,
    compute_error_metrics,
    load_core_families,
    load_ml_artifacts,
)
from common.formatting import number
from common.ui import HONESTY_NOTE, answers, card, lead, page_head, presenter_notes

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "ridge": "Ridge",
    "seasonal_naive": "Lặp lại tuần vừa qua",
}

SPLIT_LABELS_VN: dict[str, str] = {
    "local_test": "Kiểm thử (31/07 – 15/08/2017)",
    "fold_2": "Thi thử (15/07 – 30/07/2017)",
    "fold_1": "Thi thử (29/06 – 14/07/2017)",
}

# Mốc 0 chỉ thi thử 2 đợt, các mốc sau thi 5 đợt.
MILESTONE_META_VN: tuple[tuple[str, str, str, int], ...] = (
    ("m0_v4", "Mốc 0", "Bản đầu tiên.", 2),
    ("m1_protocol", "Mốc 1", "Thi thử 5 đợt thay vì 2 đợt, cho mô hình học lâu hơn và học lại trên toàn bộ dữ liệu.", 5),
    (
        "m2_feature_v2",
        "Mốc 2",
        "Thêm 13 biến: lượng bán cùng kỳ năm trước, ngày sát lễ, mức khuyến mãi gần đây.",
        5,
    ),
    ("m3_tuned", "Mốc 3 (chốt)", "Chỉnh lại tham số và rút gọn còn 40 biến.", 5),
)

SHAP_CASE_OPTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "promo",
        "Ngày khuyến mãi lớn",
        "Hôm đó cửa hàng có 167 mặt hàng rau củ khuyến mãi. Sáu ngày trước đó chỉ có 4–9 mặt hàng mỗi ngày.",
    ),
    (
        "normal",
        "Ngày thường",
        "Không có khuyến mãi trong ngày và cả 7 ngày gần nhất.",
    ),
    (
        "holiday",
        "Ngày lễ địa phương",
        "Thành phố Guayaquil nghỉ lễ. Ca này mô hình dự báo cao hơn thực tế khoảng một phần tư.",
    ),
)


def _esc(text: object) -> str:
    return html.escape(str(text))


@st.cache_data(ttl=3600, max_entries=6)
def _read_optional_json(path_str: str, mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    payload = json.loads(Path(path_str).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


@st.cache_data(ttl=3600, max_entries=8)
def _read_cached_image_bytes(path_str: str, mtime_ns: int, size: int) -> bytes:
    del mtime_ns, size
    return Path(path_str).read_bytes()


def _load_optional_artifact_json(relative_path: str, is_mock: bool) -> dict[str, Any] | None:
    """Load optional JSON from ui_forecast.ARTIFACTS safely with mtime cache key."""
    if is_mock:
        return None
    target = Path(ui_forecast.ARTIFACTS) / relative_path
    if not target.is_file():
        return None
    try:
        stat = target.stat()
        data = _read_optional_json(str(target.resolve()), stat.st_mtime_ns, stat.st_size)
        return data or None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _resolve_cqr_context(
    metrics: dict[str, Any],
    quantile_detail: dict[str, Any] | None,
    split_name: str,
) -> dict[str, Any] | None:
    """Extract before/after CQR metrics and per-family/global offsets for split_name."""
    if quantile_detail and isinstance(quantile_detail.get("splits"), dict):
        split_meta = quantile_detail["splits"].get(split_name)
        if isinstance(split_meta, dict) and isinstance(split_meta.get("raw_before_cqr"), dict):
            raw_meta = split_meta["raw_before_cqr"]
            return {
                "after_cov": float(split_meta.get("coverage_pct", split_meta.get("empirical_coverage_pct", 0.0))),
                "after_below": float(split_meta.get("below_p10_pct", 0.0)),
                "after_above": float(split_meta.get("above_p90_pct", 0.0)),
                "before_cov": float(raw_meta.get("coverage_pct", raw_meta.get("empirical_coverage_pct", 0.0))),
                "before_below": float(raw_meta.get("below_p10_pct", 0.0)),
                "before_above": float(raw_meta.get("above_p90_pct", 0.0)),
                "cqr_mode": str(quantile_detail.get("cqr_mode", "groupwise")),
                "groupwise_offsets": split_meta.get("cqr_groupwise_offsets"),
                "global_offsets": split_meta.get("cqr_global_offsets"),
            }

    q_top = metrics.get("quantile")
    if (
        split_name == "local_test"
        and isinstance(q_top, dict)
        and isinstance(q_top.get("raw_before_cqr"), dict)
    ):
        raw_top = q_top["raw_before_cqr"]
        global_offs = None
        if "q_lo" in q_top and "q_hi" in q_top:
            global_offs = {"q_lo": float(q_top["q_lo"]), "q_hi": float(q_top["q_hi"])}
        return {
            "after_cov": float(q_top.get("coverage_pct", q_top.get("empirical_coverage_pct", 0.0))),
            "after_below": float(q_top.get("below_p10_pct", 0.0)),
            "after_above": float(q_top.get("above_p90_pct", 0.0)),
            "before_cov": float(raw_top.get("coverage_pct", 0.0)),
            "before_below": float(raw_top.get("below_p10_pct", 0.0)),
            "before_above": float(raw_top.get("above_p90_pct", 0.0)),
            "cqr_mode": str(q_top.get("cqr_mode", "groupwise")),
            "groupwise_offsets": None,
            "global_offsets": global_offs,
        }
    return None


def _reconstruct_raw_before_cqr(
    df: pd.DataFrame, cqr_ctx: dict[str, Any]
) -> pd.DataFrame:
    """Invert log1p Asymmetric CQR offsets to recover pre-CQR [p10, p50, p90] bounds."""
    if df.empty:
        return df
    group_offs = cqr_ctx.get("groupwise_offsets")
    global_offs = cqr_ctx.get("global_offsets")
    cqr_mode = cqr_ctx.get("cqr_mode", "groupwise")

    if cqr_mode == "groupwise" and isinstance(group_offs, dict) and group_offs:
        default_lo = float((global_offs or {}).get("q_lo", 0.0))
        default_hi = float((global_offs or {}).get("q_hi", 0.0))
        q_lo = df["family"].map(
            lambda f: float(group_offs.get(str(f), {}).get("q_lo", default_lo))
        ).to_numpy(dtype=float)
        q_hi = df["family"].map(
            lambda f: float(group_offs.get(str(f), {}).get("q_hi", default_hi))
        ).to_numpy(dtype=float)
    elif isinstance(global_offs, dict) and "q_lo" in global_offs and "q_hi" in global_offs:
        q_lo = np.full(len(df), float(global_offs["q_lo"]), dtype=float)
        q_hi = np.full(len(df), float(global_offs["q_hi"]), dtype=float)
    else:
        return df

    p10_post = np.maximum(df["p10"].to_numpy(dtype=float), 0.0)
    p50_post = np.maximum(df["p50"].to_numpy(dtype=float), 0.0)
    p90_post = np.maximum(df["p90"].to_numpy(dtype=float), 0.0)

    p10_raw = np.clip(np.expm1(np.log1p(p10_post) + q_lo), 0.0, None)
    p90_raw = np.clip(np.expm1(np.log1p(p90_post) - q_hi), 0.0, None)
    stacked = np.sort(np.vstack([p10_raw, p50_post, p90_raw]), axis=0)

    out = df.copy()
    out["p10"] = stacked[0]
    out["p50"] = stacked[1]
    out["p90"] = stacked[2]
    return out


def _compute_tail_rates(df: pd.DataFrame) -> tuple[float, float]:
    if df.empty:
        return 0.0, 0.0
    y = np.maximum(df["y_true"].to_numpy(dtype=float), 0.0)
    p10 = np.maximum(df["p10"].to_numpy(dtype=float), 0.0)
    p90 = np.maximum(df["p90"].to_numpy(dtype=float), 0.0)
    below_pct = float(100.0 * np.mean(y < p10))
    above_pct = float(100.0 * np.mean(y > p90))
    return below_pct, above_pct


def _drop_text(best: float, base: float) -> str:
    """Mức lệch giảm hay tăng bao nhiêu phần trăm so với cách đem ra so."""
    change = 100 * (best / base - 1) if base > 0 else 0.0
    return f"{'giảm' if change <= 0 else 'tăng'} {number(abs(change), 1)}%"


@card("overall")
def _render_header(metrics: dict[str, Any]) -> None:
    """Câu trả lời và 3 số toàn cục, không đổi theo bộ lọc."""
    champion = str(metrics["champion_model"])
    champ = metrics["models"][champion]
    naive = metrics["models"]["seasonal_naive"]
    coverage = float(metrics["quantile"]["empirical_coverage_pct"])

    best, repeated = float(champ["test_mae"]), float(naive["test_mae"])
    st.html(
        '<p class="answer">Mô hình dự báo lệch trung bình '
        f"{number(best)} sản phẩm/ngày, {_drop_text(best, repeated)} so với cách lặp lại tuần vừa qua "
        f"(lệch {number(repeated)}).</p>"
    )
    st.caption(
        "Đây là mức lệch của một ngành hàng tại một cửa hàng trong một ngày, trung bình trên cả 33 ngành hàng. "
        "Lặp lại tuần vừa qua là lấy lượng bán cùng thứ của tuần vừa qua làm dự báo cho 16 ngày tới."
    )
    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Cách dự báo được chọn",
        MODEL_DISPLAY_NAMES.get(champion, champion),
        help="Chọn theo điểm thi thử trung bình của 5 đợt, không chọn theo 16 ngày kiểm thử.",
    )
    k2.metric(
        "Điểm sai số (RMSLE)",
        number(float(champ["test_rmsle"]), 4),
        help="Sai số theo tỷ lệ, càng thấp càng tốt. Tính trên 16 ngày kiểm thử, đủ 33 ngành.",
    )
    k3.metric(
        "Nằm trong khoảng thấp–cao",
        number(coverage) + "%",
        help="Trong 100 lần dự báo, có chừng này lần lượng bán thật nằm trong khoảng. Mục tiêu 80%. Chỉ tính 10 ngành bán chạy nhất.",
    )
    enough = ""
    if not reorder.missing_files():
        rate = reorder.measured_rates(
            16, reorder.LEVELS["Vừa phải"], tuple(load_core_families())
        )[0]
        enough = (
            f" Vì vậy nó khác với tỷ lệ đủ hàng {number(rate, 1)}% ở trang Bài toán, "
            "vốn tính cho tổng lượng bán của cả 16 ngày."
        )
    st.caption(
        f"- **RMSLE {number(float(champ['test_rmsle']), 4)}** là sai số theo tỷ lệ, càng thấp càng tốt. "
        f"Cách lặp lại tuần vừa qua là {number(float(naive['test_rmsle']), 4)}.\n"
        "- Hai số đầu tính trên **cả 33 ngành hàng**. Số thứ ba là khoảng dự báo theo từng ngày, "
        f"chỉ tính trên **10 ngành bán chạy nhất**.{enough}\n"
        "- Cả ba đo trên 16 ngày kiểm thử, 31/07–15/08/2017, không đổi theo bộ lọc. Nhóm đã xem lỗi của bản "
        "đầu tiên trên chính 16 ngày này rồi mới thiết kế các biến mới, nên đây không phải bài thi kín "
        "(bài thi kín là tập kiểm tra chưa từng mở xem)."
    )


def _render_band(
    filtered_df: pd.DataFrame,
    split_df: pd.DataFrame,
    selected_split: str,
    metrics: dict[str, Any],
    quantile_detail: dict[str, Any] | None,
    main_rows: pd.DataFrame | None,
) -> None:
    """Khoảng thấp–cao: biểu đồ 16 ngày, trước và sau khi chỉnh, chi tiết theo nhóm."""
    presenter_notes(
        [
            "Đường đen là số bán thật, đường xanh là mức giữa của dự báo, vùng xanh nhạt là khoảng thấp–cao.",
            "Nhóm chỉnh cho khoảng này rộng ra để ít bị thiếu hàng hơn. Đổi lại phải trữ thêm khoảng 30% hàng dự phòng.",
        ],
        [
            (
                "Sao không làm khoảng rộng hẳn ra cho chắc?",
                "Khoảng càng rộng thì càng ít thiếu hàng, nhưng hàng trữ cũng nhiều hơn và dễ hỏng. Mục tiêu 80% là mức nhóm tự chọn để cân hai việc đó.",
            ),
            (
                "Khoảng này và dự báo chính có cùng một mô hình không?",
                "Không. Dự báo chính dùng 40 biến cho 33 ngành. Khoảng thấp–cao dùng 42 biến, thêm cụm cửa hàng và số ngày bất thường, và chỉ làm cho 10 ngành bán chạy nhất.",
            ),
        ],
    )

    with card("band"):
        cqr_ctx = _resolve_cqr_context(metrics, quantile_detail, selected_split)
        active_filtered_df = filtered_df
        active_split_df = split_df
        before_after = ""

        st.subheader("Lượng bán thật có nằm trong khoảng dự báo không?")
        if cqr_ctx is not None:
            opt_after = f"Sau khi chỉnh ({number(cqr_ctx['after_cov'])}%)"
            opt_before = f"Trước khi chỉnh ({number(cqr_ctx['before_cov'])}%)"
            raw_split_df = _reconstruct_raw_before_cqr(split_df, cqr_ctx)
            buffer_after = compute_error_metrics(split_df)["mean_safety_stock"]
            buffer_before = compute_error_metrics(raw_split_df)["mean_safety_stock"]
            buffer_change = ""
            if buffer_before > 0:
                change = 100 * (buffer_after / buffer_before - 1)
                buffer_change = (
                    f" Cái giá là hàng dự phòng {'tăng' if change >= 0 else 'giảm'} "
                    f"khoảng {number(abs(change), 0)}%."
                )
            st.markdown(
                "Với mỗi ngành hàng tại một cửa hàng trong một ngày, mô hình đưa ra một mức thấp và một mức cao. "
                f"{number(cqr_ctx['after_cov'])}% số lần dự báo có lượng bán thật nằm trong khoảng đó, "
                f"mục tiêu là 80%. {number(cqr_ctx['after_above'])}% vượt mức cao."
            )
            st.markdown(
                "**“Chỉnh” nghĩa là gì?** Nhóm nới rộng khoảng dự báo dựa trên sai số các đợt trước, "
                f"để giảm thiếu hàng và tiến sát mục tiêu 80%.{buffer_change}"
            )
            before_after = (
                "\n".join(
                    [
                        "| 10 ngành bán chạy nhất, mọi cửa hàng | Trước khi chỉnh | Sau khi chỉnh |",
                        "|:--|--:|--:|",
                        f"| Nằm trong khoảng | {number(cqr_ctx['before_cov'])}% | {number(cqr_ctx['after_cov'])}% |",
                        f"| Vượt mức cao (dễ thiếu hàng) | {number(cqr_ctx['before_above'])}% | {number(cqr_ctx['after_above'])}% |",
                        f"| Dưới mức thấp | {number(cqr_ctx['before_below'])}% | {number(cqr_ctx['after_below'])}% |",
                        f"| Hàng dự phòng trung bình (sản phẩm/ngày) | {number(buffer_before)} | {number(buffer_after)} |",
                    ]
                )
            )
            selected_mode = (
                st.segmented_control(
                    "Khoảng đang vẽ",
                    options=[opt_after, opt_before],
                    default=opt_after,
                    required=True,
                )
                or opt_after
            )
            if selected_mode == opt_before:
                active_filtered_df = _reconstruct_raw_before_cqr(filtered_df, cqr_ctx)
                active_split_df = raw_split_df

        start, end = active_filtered_df.date.min(), active_filtered_df.date.max()
        count = len(active_filtered_df[["store_nbr", "family"]].drop_duplicates())
        st.caption(
            f"Dự báo thử trên quá khứ, {start:%d/%m/%Y} – {end:%d/%m/%Y}. "
            f"Đang cộng {number(count, 0)} cặp cửa hàng và ngành theo bộ lọc bên trái."
        )

        daily_df = (
            active_filtered_df.groupby("date", as_index=False)[
                ["y_true", "p10", "p50", "p90"]
            ]
            .sum()
            .sort_values("date")
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["p90"],
                mode="lines",
                line={"width": 1.0, "color": ACCENT_EDGE, "dash": "dot"},
                name="Mức cao (P90)",
                hovertemplate="%{y:,.2f}<extra>Mức cao</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["p10"],
                mode="lines",
                line={"width": 1.0, "color": ACCENT_EDGE, "dash": "dot"},
                fill="tonexty",
                fillcolor=ACCENT_BAND,
                name="Mức thấp (P10)",
                hovertemplate="%{y:,.2f}<extra>Mức thấp</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["p50"],
                mode="lines+markers",
                line={"color": ACCENT, "width": 2.6},
                marker={"size": 6},
                name="Mức giữa (P50)",
                hovertemplate="%{y:,.2f}<extra>Mức giữa</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["y_true"],
                mode="lines+markers",
                line={"color": INK, "width": 2.4},
                marker={"size": 6},
                name="Bán thật",
                hovertemplate="%{y:,.2f}<extra>Bán thật</extra>",
            )
        )
        fig.update_layout(
            xaxis_tickformat="%d/%m/%Y",
            separators=",.",
            legend={"orientation": "h", "y": -0.18},
            template=LOOK,
            hovermode="x unified",
            height=390,
            margin={"l": 16, "r": 16, "t": 22, "b": 28},
            xaxis_title=None,
            yaxis_title="Lượng bán (sản phẩm)",
            yaxis_tickformat=",.0f",
        )
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(
            "**P10** là mức thấp, **P50** là mức giữa, **P90** là mức cao. "
            "**Hàng dự phòng = Mức cao (P90) − Mức giữa (P50).**"
        )
        stats = compute_error_metrics(active_filtered_df)
        below_pct, above_pct = _compute_tail_rates(active_filtered_df)
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Hàng dự phòng trung bình",
            number(stats["mean_safety_stock"]),
            help="Mức cao (P90) trừ mức giữa (P50), tính bằng sản phẩm mỗi ngày cho một ngành hàng tại một cửa hàng.",
        )
        m2.metric(
            "Nằm trong khoảng",
            number(stats["coverage_pct"]) + "%",
            help="Trong phần đang lọc, tỷ lệ số lần lượng bán thật nằm trong khoảng thấp–cao.",
        )
        m3.metric(
            "Mức giữa lệch trung bình",
            number(stats["mae"]),
            help=f"Tính bằng sản phẩm mỗi ngày cho một ngành hàng tại một cửa hàng. RMSLE của phần đang lọc: {number(stats['rmsle'], 4)}",
        )
        st.caption(
            f"Ba số này đổi theo bộ lọc, chỉ gồm 10 ngành bán chạy nhất. {number(above_pct)}% số lần dự báo vượt "
            f"mức cao, {number(below_pct)}% thấp hơn mức thấp."
        )
        main_mae = float(metrics["models"][str(metrics["champion_model"])]["test_mae"])
        if stats["mae"] > main_mae:
            sizes = ""
            if main_rows is not None:
                core = main_rows["family"].isin(load_core_families())
                sizes = (
                    f" Các ngành này bán trung bình {number(main_rows.y_true[core].mean(), 0)} sản phẩm/ngày tại mỗi cửa hàng, "
                    f"{main_rows.family[~core].nunique()} ngành còn lại chỉ {number(main_rows.y_true[~core].mean(), 0)}, "
                    "nên số sản phẩm lệch cũng lớn hơn."
                )
            st.caption(
                f"Vì sao mức lệch {number(stats['mae'])} cao hơn {number(main_mae)} ở đầu trang? Chủ yếu vì ở đây chỉ tính "
                f"10 ngành bán chạy nhất.{sizes} Ngoài ra đây là mô hình dự báo khoảng riêng, không phải dự báo chính."
            )
    with st.expander("Xem thêm: P10, P50, P90 và cách chỉnh khoảng"):
        if before_after:
            st.markdown(before_after)
        st.markdown(
            "P90 là mức mà mô hình kỳ vọng khoảng 9 trên 10 lần khách mua không vượt quá. P10 là mức mà khoảng "
            "1 trên 10 lần khách mua ít hơn. P50 là mức giữa.\n\n"
            "Khoảng này dùng 42 biến: 40 biến của dự báo chính, thêm cụm cửa hàng và số ngày bất thường.\n\n"
            "Khi chọn nhiều cửa hàng hoặc ngành, biểu đồ cộng riêng từng mức để thấy quy mô. "
            "Tỷ lệ nằm trong khoảng thì luôn chấm riêng từng ngành hàng, từng cửa hàng, từng ngày.\n\n"
            "Trang Thử làm quản lý không dùng khoảng này. Trang đó lấy hàng dự phòng từ sai số của hai đợt "
            "thi thử, tính cho tổng nhiều ngày, nên hai trang ra số khác nhau."
        )
        st.markdown(
            "**Cách chỉnh khoảng (CQR):** đo xem ở các đợt trước lượng bán thật vượt ra ngoài khoảng bao xa, "
            "rồi nới khoảng theo mức đó, riêng cho từng ngành."
        )
        pinball = ", ".join(
            f"P{p} {number(metrics['quantile']['pinball_p' + p], 2)}" for p in ("10", "50", "90")
        )
        st.markdown(
            f"**Sai số của từng mức (Pinball Loss), sau khi chỉnh, trên 16 ngày kiểm thử:** {pinball}. Càng thấp càng tốt."
        )
    with st.expander("Xem thêm: khoảng này theo từng ngành và cụm cửa hàng"):
        _render_band_groups(active_filtered_df, active_split_df)


def _render_band_groups(filtered_df: pd.DataFrame, split_df: pd.DataFrame) -> None:
    """Sai số của mô hình khoảng theo ngành hoặc cụm cửa hàng."""
    compare = st.toggle("So sánh toàn bộ cửa hàng và ngành trong tập đánh giá")
    analysis_df = split_df if compare else filtered_df
    scope_note = "10 ngành bán chạy nhất, mọi cửa hàng" if compare else "Theo bộ lọc bên trái"
    scope_note += f" · {number(len(analysis_df), 0)} quan sát"

    c1, c2 = st.columns(2)
    group_choice = c1.radio(
        "Nhóm theo", ["Ngành hàng", "Cụm cửa hàng"], horizontal=True
    )
    metric_choice = c2.radio(
        "Chỉ số so sánh",
        ["RMSLE", "MAE"],
        horizontal=True,
        format_func=lambda m: (
            "Theo tỷ lệ" if m == "RMSLE" else "Theo số sản phẩm"
        ),
    )
    group_col = "family" if group_choice == "Ngành hàng" else "ml_cluster_id"

    if analysis_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc đã chọn.")
        return

    grouped_rows = []
    for key, grp in analysis_df.groupby(group_col, dropna=False):
        m = compute_error_metrics(grp)
        if group_col == "ml_cluster_id":
            label = f"Cụm cửa hàng #{key}" if str(key) != "Chưa phân cụm" else str(key)
        else:
            label = with_code(key)
        grouped_rows.append(
            {
                "segment": label,
                "RMSLE": m["rmsle"],
                "MAE": m["mae"],
                "Dự phòng TB (P90 - P50)": m["mean_safety_stock"],
                "Độ phủ (%)": m["coverage_pct"],
            }
        )

    err_df = pd.DataFrame(grouped_rows).sort_values(metric_choice, ascending=True)
    axis_label = (
        "RMSLE, thanh ngắn là dự báo sát"
        if metric_choice == "RMSLE"
        else "Số sản phẩm lệch trung bình mỗi ngày"
    )

    err_fig = go.Figure(
        go.Bar(
            x=err_df[metric_choice],
            y=err_df["segment"],
            orientation="h",
            marker_color=ACCENT,
            customdata=err_df[
                ["RMSLE", "MAE", "Dự phòng TB (P90 - P50)", "Độ phủ (%)"]
            ].to_numpy(),
            hovertemplate=(
                "%{y}<br>RMSLE: %{customdata[0]:.4f}"
                "<br>Lệch trung bình: %{customdata[1]:,.2f} sản phẩm"
                "<br>Hàng dự phòng: %{customdata[2]:,.2f} sản phẩm"
                "<br>Nằm trong khoảng: %{customdata[3]:.2f}%<extra></extra>"
            ),
        )
    )
    err_fig.update_yaxes(type="category", automargin=True)
    err_fig.update_layout(
        template=LOOK,
        height=max(260, 36 * len(err_df) + 70),
        margin={"l": 16, "r": 20, "t": 18, "b": 24},
        yaxis_title=None,
        xaxis_title=axis_label,
        separators=",.",
    )
    st.caption(scope_note)
    st.plotly_chart(err_fig, width="stretch", theme=None)


def _load_main_forecast(is_mock: bool) -> pd.DataFrame | None:
    """Dự báo chính của 16 ngày kiểm thử, đủ các ngành có trong file."""
    target = Path(ui_forecast.ARTIFACTS) / "predictions" / "lightgbm.parquet"
    if is_mock or not target.is_file():
        return None
    rows = errors.load_test_rows(str(target.resolve()), target.stat().st_mtime_ns)
    return rows if len(rows) else None


def _render_errors(rows: pd.DataFrame | None, band_df: pd.DataFrame) -> None:
    """Dự báo chính sai ở ngành nào, theo tỷ lệ và theo số sản phẩm."""
    presenter_notes(
        [
            "Nói thẳng chỗ yếu: đồ dùng học tập bán tăng vọt đầu tháng 8, mô hình dự báo thiếu hơn 40%.",
            "Đồ uống lệch nhiều sản phẩm nhất vì bán rất nhiều. Xét theo tỷ lệ thì dự báo khá sát.",
        ],
        [
            (
                "Vì sao mô hình không biết sắp tựu trường?",
                "Mô hình có xem số bán cùng kỳ năm trước, nhưng năm nay hàng bán mạnh sớm hơn nhiều: tuần 31/07–06/08/2017 bán khoảng 3.375 sản phẩm mỗi ngày, tuần 01–07/08/2016 chỉ khoảng 179. Mùa tựu trường là lời giải thích hợp lý, nhóm chưa chứng minh.",
            )
        ],
    )
    with card("worst"):
        st.subheader("Mô hình dự báo sai ở đâu?")
        if rows is None:
            st.info("Chưa có file dự báo nên chưa tính được sai số theo ngành.")
            return

        table = errors.by_family(rows)
        worst, largest = table.rmsle.idxmax(), table.mae.idxmax()
        bias = float(table.bias_pct[worst])
        reason = (
            " Mùa tựu trường là lời giải thích hợp lý, chưa phải nguyên nhân đã chứng minh."
            if worst == "SCHOOL AND OFFICE SUPPLIES"
            else ""
        )
        st.markdown(
            f"Sai theo tỷ lệ nhiều nhất là **{with_code(worst)}**: mô hình dự báo {'thiếu' if bias < 0 else 'dư'} "
            f"{number(abs(bias), 1)}% tổng lượng bán.{reason}"
        )
        daily = rows[rows.family == worst].groupby("date")[["y_true", "y_pred"]].sum()
        fig = go.Figure()
        for column, name, color in (("y_true", "Bán thật", INK), ("y_pred", "Dự báo", ACCENT)):
            fig.add_trace(
                go.Scatter(
                    x=daily.index,
                    y=daily[column],
                    mode="lines+markers",
                    line={"color": color, "width": 2.4},
                    name=name,
                    hovertemplate="%{y:,.0f}<extra>" + name + "</extra>",
                )
            )
        fig.update_layout(
            template=LOOK,
            separators=",.",
            height=300,
            hovermode="x unified",
            margin={"l": 16, "r": 16, "t": 24, "b": 16},
            legend={"orientation": "h", "y": -0.18},
            xaxis_tickformat="%d/%m",
            yaxis={"title": "Sản phẩm mỗi ngày", "tickformat": ",.0f"},
            yaxis_range=[0, float(daily.to_numpy().max()) * 1.12],
        )
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption(f"{with_code(worst)}, cộng mọi cửa hàng, 31/07–15/08/2017.")

        st.markdown(
            f"Lệch nhiều sản phẩm nhất là **{with_code(largest)}**: {number(float(table.mae[largest]), 0)} sản phẩm "
            f"mỗi ngày tại một cửa hàng, vì ngành này bán rất nhiều. Theo tỷ lệ thì khá sát, RMSLE "
            f"{number(float(table.rmsle[largest]))}."
        )
        test_band = band_df[band_df["split_name"] == "local_test"]
        if not test_band.empty:
            inside = test_band["y_true"].between(test_band["p10"], test_band["p90"])
            inside = 100 * inside.groupby(test_band["family"].astype(str)).mean()
            st.markdown(
                f"Khoảng thấp–cao yếu nhất ở **{with_code(inside.idxmin())}**: chỉ {number(float(inside.min()), 1)}% "
                "số lần lượng bán thật nằm trong khoảng, mục tiêu là 80%."
            )

    with card("ranking"):
        st.subheader("Xếp hạng các ngành dự báo sai nhiều")
        st.markdown(
            "Có hai cách xếp hạng. **Theo tỷ lệ** làm lộ các ngành nhỏ nhưng lệch mạnh theo phần trăm. "
            "**Theo số sản phẩm** làm lộ các ngành bán cực nhiều, lệch ít phần trăm vẫn ra hàng trăm sản phẩm."
        )
        by_ratio = (
            st.radio(
                "Xếp theo",
                ["Theo tỷ lệ", "Theo số sản phẩm"],
                horizontal=True,
                label_visibility="collapsed",
            )
            == "Theo tỷ lệ"
        )
        column, digits = ("rmsle", 3) if by_ratio else ("mae", 0)
        top = table.nlargest(10, column).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=top[column],
                y=[NAMES.get(f, f) for f in top.index],
                orientation="h",
                marker_color=ACCENT,
                text=[number(v, digits) for v in top[column]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{text}<extra></extra>",
            )
        )
        fig.update_yaxes(type="category", automargin=True)
        fig.update_xaxes(visible=False)
        fig.update_layout(
            template=LOOK, height=360, margin={"l": 10, "r": 60, "t": 8, "b": 8}
        )
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption(
            f"{len(top)} ngành sai nhiều nhất trong {len(table)} ngành. "
            + (
                "Số là RMSLE, sai số theo tỷ lệ, càng thấp càng tốt."
                if by_ratio
                else "Số là lượng sản phẩm lệch trung bình mỗi ngày tại một cửa hàng."
            )
        )
    with st.expander(f"Xem thêm: sai số của cả {len(table)} ngành"):
        lines = [
            "| Ngành | RMSLE | Lệch trung bình (sản phẩm/ngày) | Bán thật 16 ngày | Dự báo dư (+) hoặc thiếu (−) |",
            "|:--|--:|--:|--:|--:|",
        ]
        for family, row in table.sort_values("rmsle", ascending=False).iterrows():
            gap = "—"
            if pd.notna(row.bias_pct):
                gap = ("+" if row.bias_pct >= 0 else "−") + number(abs(row.bias_pct), 1) + "%"
            lines.append(
                f"| {with_code(family)} | {number(row.rmsle, 3)} | {number(row.mae)} "
                f"| {number(row.sold, 0)} | {gap} |"
            )
        st.markdown("\n".join(lines))
        st.caption("Ngành bán quá ít, như sách, có phần trăm rất lớn dù chỉ lệch vài sản phẩm.")


def _extract_lightgbm_milestones(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    raw_rows = metrics.get("milestone_comparison")
    if not isinstance(raw_rows, list) or not raw_rows:
        return []

    lgb_by_ms: dict[str, dict[str, Any]] = {}
    for item in raw_rows:
        if not isinstance(item, dict):
            continue
        ms = str(item.get("milestone", ""))
        model = str(item.get("model_name", ""))
        if model == "lightgbm":
            lgb_by_ms[ms] = item

    cards: list[dict[str, Any]] = []
    for ms_key, title_vn, desc_vn, n_folds in MILESTONE_META_VN:
        row = lgb_by_ms.get(ms_key)
        if not row or "test_rmsle" not in row or "test_mae" not in row:
            continue
        cards.append(
            {
                "key": ms_key,
                "title": title_vn,
                "desc": desc_vn,
                "n_folds": n_folds,
                "cv_rmsle": float(row.get("cv_mean_rmsle", 0.0)),
                "test_rmsle": float(row["test_rmsle"]),
                "test_mae": float(row["test_mae"]),
            }
        )
    return cards


def _render_comparison(
    metrics: dict[str, Any], quantile_detail: dict[str, Any] | None
) -> None:
    """So 4 cách dự báo, 4 mốc nâng cấp và phần số liệu sâu."""
    presenter_notes(
        [
            "Trên 16 ngày kiểm thử, LightGBM lệch 57,00 sản phẩm/ngày, cách lặp lại tuần vừa qua lệch 96,54.",
            "Mốc 3 kém Mốc 2 một chút về điểm kiểm thử. Nhóm vẫn chọn Mốc 3 vì nhóm chọn theo điểm thi thử.",
        ],
        [
            (
                "Nhóm có nhìn trước 16 ngày kiểm thử không?",
                "Có xem lỗi của Mốc 0 trên đó rồi mới thiết kế biến mới. Vì vậy nhóm gọi đây là kiểm chứng sau khi phân tích lỗi, không phải bài thi kín.",
            ),
            (
                "Làm phân cụm và tìm ngày bất thường rồi sao không dùng?",
                "Thêm hai biến đó chỉ làm điểm thi thử khác 0,00013, nhỏ hơn mức 0,0005 mà nhóm coi là đáng kể. Nên nhóm chọn bản gọn hơn.",
            ),
        ],
    )

    with card("models"):
        st.subheader("Mô hình dự báo hơn cách lặp lại tuần vừa qua bao nhiêu?")
        st.markdown(
            "Nhóm so sánh 3 mô hình học máy (LightGBM, CatBoost, Ridge) với cách làm đơn giản là lặp lại lượng bán "
            "tuần vừa qua."
        )
        champion = str(metrics["champion_model"])
        models_dict: dict[str, dict[str, Any]] = metrics["models"]
        ordered_keys = sorted(MODEL_KEYS, key=lambda k: float(models_dict[k]["test_mae"]))
        rows = [
            "| Cách dự báo | Lệch trung bình (sản phẩm/ngày) | RMSLE kiểm thử | Điểm thi thử | Số đợt thi thử |",
            "|:--|--:|--:|--:|--:|",
        ]
        for key in ordered_keys:
            info = models_dict[key]
            five = "cv_5fold_mean_rmsle" in info
            score = float(info["cv_5fold_mean_rmsle"] if five else info["val_mean_rmsle"])
            name = MODEL_DISPLAY_NAMES.get(key, key)
            if key == champion:
                name = f"**{name} (chọn)**"
            rows.append(
                f"| {name} | {number(float(info['test_mae']))} | {number(float(info['test_rmsle']), 4)} "
                f"| {number(score, 4)} | {5 if five else 2} |"
            )
        shown = ordered_keys[::-1]
        fig = go.Figure(
            go.Bar(
                x=[float(models_dict[k]["test_mae"]) for k in shown],
                y=[MODEL_DISPLAY_NAMES.get(k, k) for k in shown],
                orientation="h",
                marker_color=[ACCENT if k == champion else GREY for k in shown],
                text=[number(float(models_dict[k]["test_mae"])) for k in shown],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: lệch %{text} sản phẩm/ngày<extra></extra>",
            )
        )
        fig.update_yaxes(type="category", automargin=True)
        fig.update_xaxes(visible=False)
        fig.update_layout(
            template=LOOK, height=230, margin={"l": 10, "r": 60, "t": 8, "b": 8}
        )
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption(
            "Số sản phẩm lệch trung bình mỗi ngày cho một ngành hàng tại một cửa hàng, 31/07–15/08/2017, đủ 33 ngành. "
            "Thanh ngắn là dự báo sát."
        )
    score_note = (
        "Lệch trung bình và RMSLE kiểm thử tính trên 31/07–15/08/2017, đủ 33 ngành. Điểm thi thử là RMSLE "
        "trung bình của các đợt thi trước đó. Điểm 2 đợt và 5 đợt không so trực tiếp với nhau được."
    )
    milestone_table = ""

    milestones = _extract_lightgbm_milestones(metrics)
    if milestones:
        with card("milestones"):
            st.subheader("Mỗi đợt nâng cấp góp bao nhiêu?")
            first, last = milestones[0]["test_mae"], milestones[-1]["test_mae"]
            drop = 100.0 * (first - last) / first if first > 0 else 0.0
            best = float(models_dict[champion]["test_mae"])
            repeated = float(models_dict["seasonal_naive"]["test_mae"])
            st.markdown(
                f"Riêng LightGBM tự cải tiến qua {len(milestones)} mốc: mức lệch giảm từ {number(first)} xuống "
                f"{number(last)} sản phẩm/ngày, tức giảm {number(drop, 0)}%. Đây là so với chính bản đầu tiên của nó, "
                f"khác với mức {_drop_text(best, repeated)} so với cách lặp lại tuần vừa qua ở trên. "
                "Các mốc đều chấm trên cùng 16 ngày, và nhóm đã xem lỗi của Mốc 0 trên đó."
            )
            fig = go.Figure(
                go.Bar(
                    x=[m["title"] for m in milestones],
                    y=[m["test_mae"] for m in milestones],
                    marker_color=[GREY] * (len(milestones) - 1) + [ACCENT],
                    text=[number(m["test_mae"]) for m in milestones],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{x}<br>Lệch trung bình: %{y:,.2f} sản phẩm/ngày<extra></extra>",
                )
            )
            fig.update_layout(
                template=LOOK,
                separators=",.",
                height=275,
                margin={"l": 16, "r": 16, "t": 24, "b": 16},
                yaxis_title="Sản phẩm lệch mỗi ngày",
                yaxis_range=[0, max(m["test_mae"] for m in milestones) * 1.18],
            )
            st.plotly_chart(
                fig, width="stretch", theme=None, config={"displayModeBar": False}
            )
            milestone_table = (
                "\n".join(
                    [
                        "| Mốc | Thay đổi | RMSLE kiểm thử | Điểm thi thử | Số đợt |",
                        "|:--|:--|--:|--:|--:|",
                        *(
                            f"| {m['title']} | {m['desc']} | {number(m['test_rmsle'], 4)} "
                            f"| {number(m['cv_rmsle'], 4)} | {m['n_folds']} |"
                            for m in milestones
                        ),
                    ]
                )
            )
            if len(milestones) == 4:
                st.markdown(
                    "**Mốc 0:** bản đầu → **Mốc 1:** thi thử 5 đợt, cho mô hình học lâu hơn và học lại trên toàn bộ dữ liệu → "
                    "**Mốc 2:** thêm 13 biến mới → "
                    "**Mốc 3:** tinh chỉnh tham số và rút gọn còn 40 biến."
                )
                st.caption(
                    f"RMSLE kiểm thử của Mốc 3 ({number(milestones[3]['test_rmsle'], 4)}) kém Mốc 2 "
                    f"({number(milestones[2]['test_rmsle'], 4)}) một chút. Nhóm chọn theo điểm thi thử, "
                    "nơi Mốc 3 tốt hơn. Điểm thi thử của Mốc 0 chỉ có 2 đợt nên không so thẳng với ba mốc sau."
                )

    ablation: dict[str, Any] = metrics["ablation_multiseed"]
    with card("ablation"):
        st.subheader("Phân cụm cửa hàng và ngày bất thường có giúp không?")
        without, with_both = float(ablation["base_mean"]), float(ablation["full_mean"])
        st.markdown(
            "Nhóm thử đưa thêm cho mô hình 2 nhóm thông tin:\n"
            "- **Nhóm cửa hàng:** gom các cửa hàng có đặc điểm bán hàng giống nhau vào một nhóm.\n"
            "- **Số ngày bất thường:** đếm những ngày gần đây cửa hàng bán khác hẳn bình thường."
        )
        st.markdown(
            f"Kết quả: gần như không giúp thêm. Điểm sai số RMSLE trung bình của 5 đợt thi thử chỉ giảm từ "
            f"{number(without, 5)} xuống {number(with_both, 5)}, tức {number(abs(without - with_both), 5)}. Mức này nhỏ hơn "
            "0,0005 mà nhóm coi là đáng kể, nên nhóm chọn bản gọn 40 biến đầu vào (so với 42 biến khi thêm 2 nhóm trên)."
            if with_both < without
            else "Kết quả: không giúp thêm. Nhóm chọn bản gọn 40 biến đầu vào (so với 42 biến khi thêm 2 nhóm trên)."
        )

    with st.expander("Xem thêm: bảng điểm đầy đủ"):
        st.markdown("\n".join(rows))
        st.caption(score_note)
        if milestone_table:
            st.markdown(milestone_table)
    with st.expander("Xem thêm: điểm từng đợt thi thử"):
        tech_rows = []
        for key in MODEL_KEYS:
            info = models_dict[key]
            tech_rows.append(
                {
                    "Cách dự báo": MODEL_DISPLAY_NAMES.get(key, key),
                    "Đợt 29/06–14/07": number(float(info["val_f1_rmsle"]), 4),
                    "Đợt 15/07–30/07": number(float(info["val_f2_rmsle"]), 4),
                    "Trung bình 2 đợt": number(float(info["val_mean_rmsle"]), 4),
                    "Trung bình 5 đợt": (
                        number(float(info["cv_5fold_mean_rmsle"]), 4)
                        if "cv_5fold_mean_rmsle" in info
                        else "—"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(tech_rows), hide_index=True, width="stretch")
        st.caption(
            "Bảng liệt kê riêng hai đợt thi thử gần nhất vì cả bốn cách đều được chấm ở hai đợt này. Cột cuối là trung bình "
            "của cả 5 đợt, gồm thêm ba đợt nằm xa hơn trong quá khứ. Cách lặp lại tuần vừa qua không chấm ở ba đợt đó "
            "nên để trống."
        )
        st.markdown(
            f"**Thử {len(ablation['seeds'])} lần với số ngẫu nhiên khác nhau.** "
            f"40 biến: {number(ablation['base_mean'], 4)} ± {number(ablation['base_std'], 4)}. "
            f"42 biến: {number(ablation['full_mean'], 4)} ± {number(ablation['full_std'], 4)}."
        )
        if quantile_detail or metrics.get("audit_metadata"):
            st.markdown(f"**Trung thực về bài kiểm thử:** {HONESTY_NOTE}")


def _format_contributor_value(feature: str, raw_value: object) -> str:
    val_str = str(raw_value)
    if feature == "family":
        return with_code(val_str)
    if feature == "onpromotion":
        return f"{val_str} mặt hàng"
    if feature.startswith("sales_"):
        return f"{val_str} sản phẩm"
    if feature.startswith("promo_roll") or feature.startswith("promo_lag"):
        return f"{val_str} mặt hàng"
    if feature == "promo_ratio_28d":
        return f"Gấp {val_str} lần trung bình 28 ngày"
    return val_str

def _render_shap_bars_html(contributors: list[dict[str, Any]]) -> str:
    """Thanh ngang, độ dài theo độ lớn ảnh hưởng. Số gốc nằm trong phần Xem thêm."""
    largest = max((abs(float(c["shap_value"])) for c in contributors), default=1.0) or 1.0
    parts = []
    for title, css, keep in (
        ("Kéo dự báo lên", "up", lambda v: v >= 0),
        ("Kéo dự báo xuống", "down", lambda v: v < 0),
    ):
        items = [c for c in contributors if keep(float(c["shap_value"]))]
        if not items:
            continue
        parts.append(f'<div class="shap-title">{title}</div>')
        for item in items:
            width = 100.0 * abs(float(item["shap_value"])) / largest
            value = item.get("value")
            shown = (
                f"<span>{_esc(_format_contributor_value(str(item['feature']), value))}</span>"
                if value is not None
                else ""
            )
            parts.append(
                f'<div class="shap-row"><div class="shap-name">{_esc(item["label_vn"])}{shown}</div>'
                f'<div><div class="shap-fill {css}" style="width:{width:.1f}%"></div></div></div>'
            )
    return "".join(parts)


def _plain_label(text: str) -> str:
    """Viết đủ chữ cho nhãn lấy từ file SHAP."""
    return (
        text.replace("TB bán", "Trung bình bán")
        .replace("TB mặt hàng KM", "Mặt hàng khuyến mãi trung bình")
        .replace("KM", "khuyến mãi")
        .replace("TB", "trung bình")
    )


def _with_remainder(case: dict[str, Any], n_features: int) -> list[dict[str, Any]]:
    """Thêm một thanh gộp các yếu tố không hiện, để tổng khớp với dự báo."""
    shown = [
        {**c, "label_vn": _plain_label(str(c["label_vn"]))}
        for c in case.get("top_contributors", [])
        if isinstance(c, dict)
    ]
    hidden = n_features - len(shown)
    if hidden <= 0 or "f_x_log1p" not in case or "base_value_log1p" not in case:
        return shown
    rest = (
        float(case["f_x_log1p"])
        - float(case["base_value_log1p"])
        - sum(float(c["shap_value"]) for c in shown)
    )
    return [
        *shown,
        {"feature": "rest", "label_vn": f"{hidden} yếu tố còn lại", "shap_value": rest},
    ]


def _factor_groups(shap_data: dict[str, Any]) -> list[tuple[str, float]]:
    """Tỷ trọng theo nhóm. Khuyến mãi và lễ được tách riêng vì hai phần rất khác nhau."""
    names = {
        "H2": "Lượng bán trước đó",
        "H3": "Cửa hàng và ngành",
        "H1": "Thứ, tháng và kỳ lương",
        "H5": "Giá dầu",
    }
    totals: dict[str, float] = {}
    for item in shap_data.get("feature_ranking") or []:
        feature, group = str(item["feature"]), str(item["hypothesis"])
        if group == "H4":
            name = "Khuyến mãi" if "promo" in feature else "Lễ và sự kiện"
        else:
            name = names.get(group, group)
        totals[name] = totals.get(name, 0.0) + float(item["mean_abs_shap"])
    whole = sum(totals.values()) or 1.0
    shares = {name: 100.0 * value / whole for name, value in totals.items()}
    return sorted(shares.items(), key=lambda kv: kv[1])


def _render_explanations(shap_data: dict[str, Any] | None, is_mock: bool) -> None:
    """Nhóm yếu tố trên toàn hệ thống và 3 ca thật."""
    presenter_notes(
        [
            "Mô hình dựa nhiều nhất vào lượng bán 2–6 tuần trước. Khuyến mãi đứng thứ hai. Lễ rất nhỏ vì giai đoạn này chỉ có vài ngày lễ địa phương.",
            "Mở ca ngày lễ để nói thẳng chỗ yếu: dự báo 127, bán thật 100.",
        ],
        [
            (
                "Thanh dài có nghĩa là yếu tố đó gây ra lượng bán không?",
                "Không. Nó chỉ cho biết mô hình dựa vào đâu để ra con số, không chứng minh nguyên nhân ngoài đời.",
            )
        ],
    )
    if not shap_data or not isinstance(shap_data.get("waterfall_cases"), dict):
        st.info(
            "Chưa có file shap_summary.json nên chưa hiện được phần giải thích dự báo."
        )
        return

    st.markdown(
        "Phần này đo trên **hai đợt thi thử trước đó (29/06–30/07/2017)**, để giữ riêng giai đoạn kiểm thử "
        "31/07–15/08/2017. Vì vậy cả ba ca ví dụ bên dưới đều rơi vào tháng 7."
    )
    groups = _factor_groups(shap_data)
    if groups:
        with card("factors"):
            st.subheader("Mô hình dựa vào đâu nhiều nhất?")
            fig = go.Figure(
                go.Bar(
                    x=[v for _, v in groups],
                    y=[k for k, _ in groups],
                    orientation="h",
                    marker_color=ACCENT,
                    text=[f"{number(v, 1)}%" for _, v in groups],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
                )
            )
            fig.update_yaxes(type="category", automargin=True)
            fig.update_xaxes(visible=False)
            fig.update_layout(
                template=LOOK,
                separators=",.",
                height=240,
                margin={"l": 10, "r": 60, "t": 8, "b": 8},
            )
            st.plotly_chart(
                fig, width="stretch", theme=None, config={"displayModeBar": False}
            )
            st.caption(
                "Phần ảnh hưởng của từng nhóm tới dự báo. Trong hai đợt thi thử này chỉ có vài ngày lễ địa phương, nên phần của lễ rất nhỏ."
            )

    cases: dict[str, dict[str, Any]] = shap_data["waterfall_cases"]
    available = [opt for opt in SHAP_CASE_OPTIONS if opt[0] in cases]
    if not available:
        st.warning("File shap_summary.json chưa có ca bán hàng nào.")
        return

    with card("cases"):
        st.subheader("Ba ca thật: vì sao mô hình dự báo con số đó?")
        labels = [label for _, label, _ in available]
        chosen = (
            st.segmented_control(
                "Chọn ca",
                options=labels,
                default=labels[0],
                required=True,
                label_visibility="collapsed",
            )
            or labels[0]
        )
        key, _, description = available[labels.index(chosen)]
        case = cases[key]
        date = pd.to_datetime(str(case.get("date", "")))
        y_pred, y_true = float(case.get("y_pred", 0.0)), float(case.get("y_true", 0.0))
        st.markdown(
            f"Cửa hàng {case.get('store_nbr')} ({case.get('city')}), {with_code(case.get('family'))}, "
            f"{str(case.get('day_of_week', '')).lower()} {date:%d/%m/%Y}. "
            f"Dự báo **{number(y_pred, 0)}**, bán thật **{number(y_true, 0)}**."
        )
        st.caption(description)

        contributors = _with_remainder(case, int(shap_data.get("n_features", 0)))
        st.html(_render_shap_bars_html(contributors))
        st.caption(
            "Kéo dự báo lên hoặc kéo dự báo xuống là so với mức nền chung của toàn chuỗi. "
            "Thanh càng dài thì yếu tố đó ảnh hưởng càng mạnh tới dự báo. "
            "Nó giải thích mô hình, không chứng minh nguyên nhân ngoài đời."
        )
        st.caption(
            "Vì sao các yếu tố lượng bán đều tính từ 16 ngày trước trở về trước, ví dụ 16–22 ngày trước? Mô hình dự báo cùng lúc "
            "cả 16 ngày tới, nên không được dùng lượng bán gần hơn 16 ngày, để tránh lộ dữ liệu tương lai. "
            "Khuyến mãi thì được dùng số gần đây, vì lịch khuyến mãi đã biết trước."
        )

    with st.expander("Xem thêm: số gốc và ảnh SHAP"):
        st.markdown(
            f"Cách tính là TreeSHAP trên {number(int(shap_data.get('total_sampled_rows', 0)), 0)} mẫu lấy từ hai đợt thi thử. "
            "Các số dưới đây nằm trên thang log, không phải số sản phẩm. Cộng mức nền với mọi dòng trong bảng "
            "thì ra dự báo trên thang log."
        )
        table = [("Mức nền", float(case.get("base_value_log1p", 0.0)))]
        table += [(c["label_vn"], float(c["shap_value"])) for c in contributors]
        st.markdown(
            "\n".join(
                [
                    "| Yếu tố | Đóng góp (thang log) |",
                    "|:--|--:|",
                    *(f"| {name} | {f'{v:+.2f}'.replace('.', ',')} |" for name, v in table),
                ]
            )
        )
        if not is_mock:
            st.divider()
            figures = (
                (str(case.get("figure", "")), f"Ảnh SHAP của ca: {chosen}"),
                ("docs/figures/shap_summary.png", "12 yếu tố ảnh hưởng mạnh nhất"),
            )
            for relative, caption in figures:
                path = REPO_ROOT / relative
                if path.is_file():
                    info = path.stat()
                    st.image(
                        _read_cached_image_bytes(
                            str(path), info.st_mtime_ns, info.st_size
                        ),
                        caption=caption,
                        width="stretch",
                    )
            st.caption("Hai ảnh trên là ảnh tĩnh, trục số dùng dấu chấm thập phân theo định dạng của thư viện gốc.")


def main() -> None:
    head = page_head()
    with head:
        st.title("Kết quả dự báo")
        answers("Trả lời câu hỏi 2, 3 và phần đầu câu hỏi 4")
    try:
        metrics, full_df, is_mock = load_ml_artifacts()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        st.error(f"Không thể tải dữ liệu ML · {exc}")
        return

    if is_mock:
        with head:
            st.info(
                "Dữ liệu giả lập · Các con số trên trang dùng để thử giao diện trước khi tích hợp mô hình.",
                icon=":material/info:",
            )

    shap_data = _load_optional_artifact_json("shap_summary.json", is_mock=is_mock)
    quantile_detail = _load_optional_artifact_json(
        "metrics/quantile.json", is_mock=is_mock
    )

    available_splits = [
        s for s in ("local_test", "fold_2", "fold_1") if s in set(full_df["split_name"])
    ]

    with st.sidebar:
        st.divider()
        st.markdown("**Bộ lọc (chỉ áp dụng cho tab Khoảng thấp–cao)**")
        selected_split = st.selectbox(
            "Giai đoạn",
            options=available_splits,
            format_func=lambda s: SPLIT_LABELS_VN.get(str(s), str(s)),
        )

        split_df = full_df[full_df["split_name"] == selected_split]
        cluster_vals = sorted(
            split_df["ml_cluster_id"].astype(str).unique().tolist(),
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        selected_cluster = st.selectbox(
            "Cụm cửa hàng",
            options=["Tất cả cụm", *cluster_vals],
            format_func=lambda c: (
                c
                if c in ("Tất cả cụm", "Chưa phân cụm")
                else f"Cụm cửa hàng #{c}"
            ),
        )

        cluster_scoped_df = (
            split_df[split_df["ml_cluster_id"] == selected_cluster]
            if selected_cluster != "Tất cả cụm"
            else split_df
        )
        store_vals = sorted(cluster_scoped_df["store_nbr"].unique().tolist())
        selected_store = st.selectbox(
            "Cửa hàng",
            options=["Tất cả cửa hàng", *store_vals],
            format_func=lambda v: v if isinstance(v, str) else f"Cửa hàng #{v}",
        )

        filtered_df = cluster_scoped_df
        if selected_store != "Tất cả cửa hàng":
            filtered_df = filtered_df[filtered_df["store_nbr"] == int(selected_store)]
        available_families = set(filtered_df["family"])
        core_families = [
            fam for fam in load_core_families() if fam in available_families
        ]

        selected_family = st.selectbox(
            "Ngành hàng",
            options=["10 ngành bán chạy nhất", *core_families],
            format_func=lambda f: (
                f if f == "10 ngành bán chạy nhất" else with_code(f)
            ),
        )

    if selected_family != "10 ngành bán chạy nhất":
        filtered_df = filtered_df[filtered_df["family"] == str(selected_family)]

    if filtered_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc đã chọn.")
        st.stop()

    with head:
        lead(
            "Đây là lần dự báo thử trên quá khứ: mô hình chỉ được học tới 30/07/2017, "
            "rồi dự báo 16 ngày kế tiếp để so với số bán thật."
        )
    _render_header(metrics)

    compare_tab, band_tab, error_tab, why_tab = st.tabs(
        ["So các cách dự báo", "Khoảng thấp–cao", "Sai ở đâu", "Vì sao mô hình dự báo vậy"]
    )
    main_rows = _load_main_forecast(is_mock)
    with compare_tab:
        _render_comparison(metrics, quantile_detail)
    with band_tab:
        _render_band(
            filtered_df, split_df, selected_split, metrics, quantile_detail, main_rows
        )
    with error_tab:
        _render_errors(main_rows, full_df)
    with why_tab:
        _render_explanations(shap_data, is_mock)


if __name__ == "__main__":
    main()
