"""Storytelling & interactive demo tests for T035 (INT-01 · Page 3 upgrade)."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pytest
from streamlit.testing.v1 import AppTest

FORECAST = "pages/3_DuBao_ML_SafetyStock.py"


@pytest.fixture(autouse=True)
def dashboard_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("dashboard").resolve()))


def _all_html(app: AppTest) -> str:
    return "\n".join(el.body for el in app.get("html"))


def _all_text(app: AppTest) -> str:
    parts = [el.body for el in app.get("html")]
    parts.extend(m.value for m in app.markdown)
    parts.extend(c.value for c in app.caption)
    parts.extend(i.value for i in app.info)
    return "\n".join(parts)


def _check_no_errors(app: AppTest) -> list[str]:
    assert not app.exception and not app.error, [
        e.value for e in [*app.exception, *app.error]
    ]
    return [m.value for m in app.metric]


def test_real_artifacts_load_speed_and_global_kpis():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    t0 = perf_counter()
    metrics_vals = _check_no_errors(app.switch_page(FORECAST).run())
    cold_sec = perf_counter() - t0

    t1 = perf_counter()
    _check_no_errors(app.run())
    warm_sec = perf_counter() - t1

    assert cold_sec < 2.0, f"Page 3 cold load exceeded 2s SLA: {cold_sec:.3f}s"
    assert warm_sec < 0.8, f"Page 3 warm rerun too slow: {warm_sec:.3f}s"

    assert not any("giả lập" in item.value for item in app.info)
    assert metrics_vals[:3] == ["LightGBM", "0,3858", "78,66%"]

    # Must NEVER embed old Milestone 0 error_*.png charts
    full_dump = _all_text(app)
    assert "error_" not in full_dump
    for img in app.get("imgs"):
        for pic in img.proto.imgs:
            assert "error_" not in pic.url


def test_cqr_before_after_toggle_and_split_switching():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    _check_no_errors(app)

    cqr_group = app.button_group[0]
    opt_after, opt_before = cqr_group.options
    assert "78,66%" in opt_after
    assert "75,58%" in opt_before

    # Default is post-CQR (official 78,66%)
    assert app.metric[3].value == "301,12"
    assert app.metric[4].value == "78,66%"
    text = _all_text(app)
    assert "| Nằm trong khoảng | 75,58% | 78,66% |" in text
    assert "| 8,40% | 6,47% |" in text
    assert "| 16,02% | 14,87% |" in text
    # The cost of widening the band must sit next to the gain
    assert "| 231,25 | 301,12 |" in text and "tăng khoảng 30%" in text

    # Switch to raw pre-CQR mode -> filtered metrics & chart update, global top-3 stay invariant
    cqr_group.select(opt_before).run()
    vals_raw = _check_no_errors(app)
    assert vals_raw[:3] == ["LightGBM", "0,3858", "78,66%"]
    assert app.metric[3].value == "231,25"
    assert app.metric[4].value == "75,58%"

    # Edge case: unselecting active segmented_control pill falls back safely without None crash
    app.button_group[0].unselect(opt_before).run()
    _check_no_errors(app)
    assert app.metric[4].value == "78,66%"

    # Switch evaluation split to fold_2 and verify dynamic CQR split comparison
    app.selectbox[0].set_value("fold_2").run()
    _check_no_errors(app)
    assert "| Nằm trong khoảng | 72,52% | 76,39% |" in _all_text(app)


def test_milestones_and_shap_three_cases():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    _check_no_errors(app)

    text = _all_text(app)
    # Four milestones, each with its own number of trial rounds
    for row in (
        "| 0,4286 | 0,3983 | 2 |",
        "| 0,3973 | 0,3993 | 5 |",
        "| 0,3854 | 0,3972 | 5 |",
        "| 0,3858 | 0,3965 | 5 |",
    ):
        assert row in text
    # Four methods, two-round and five-round scores labelled apart
    for row in (
        "| 57,00 | 0,3858 | 0,3965 | 5 |",
        "| 60,30 | 0,3882 | 0,3994 | 5 |",
        "| 95,94 | 0,5207 | 0,4527 | 5 |",
        "| 96,54 | 0,6170 | 0,5194 | 2 |",
    ):
        assert row in text
    assert "73,98" in text
    assert "không phải bài thi kín" in text

    shap_group = app.button_group[1]
    assert len(shap_group.options) == 3
    for value in ("Cửa hàng 25", "**2.520**", "**2.673**", "167 mặt hàng"):
        assert value in text
    assert "31 yếu tố còn lại" in text

    shap_group.select(shap_group.options[1]).run()
    _check_no_errors(app)
    text = _all_text(app)
    for value in ("Cửa hàng 7", "**727**", "-0,09"):
        assert value in text

    app.button_group[1].select(shap_group.options[2]).run()
    _check_no_errors(app)
    text = _all_text(app)
    for value in ("Cửa hàng 26", "Guayaquil", "**127**", "**100**"):
        assert value in text
    # Raw code identifiers must not reach the audience
    assert "onpromotion" not in text and "promo_roll_mean_7" not in text


def test_error_section_covers_every_family():
    """Weak spots come from the main forecast file, for all 33 families."""
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    _check_no_errors(app)
    text = _all_text(app)
    assert "(SCHOOL AND OFFICE SUPPLIES)**: mô hình dự báo thiếu 42,8%" in text
    assert "chưa phải nguyên nhân đã chứng minh" in text
    assert "(BEVERAGES)**: 494 sản phẩm" in text and "RMSLE 0,20." in text
    assert "(CLEANING)**: chỉ 67,5%" in text
    table = next(m.value for m in app.markdown if "| Bán thật 16 ngày |" in m.value)
    assert len(table.splitlines()) == 2 + 33

    # Weighted back together, the 33 rows give the published score
    import numpy as np
    import pandas as pd
    from common import errors
    from common.families import NAMES

    path = Path("data/artifacts/predictions/lightgbm.parquet")
    rows = errors.load_test_rows(str(path), path.stat().st_mtime_ns)
    result = errors.by_family(rows)
    assert set(result.index) == set(NAMES)
    assert np.sqrt((result.rmsle**2).mean()) == pytest.approx(0.3858, abs=5e-5)
    assert result.mae.mean() == pytest.approx(57.00, abs=5e-3)
    assert pd.notna(result.bias_pct).all()


def test_error_section_follows_the_chosen_ranking():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    ranking = next(r for r in app.radio if r.label == "Xếp theo")
    assert any("Số là RMSLE" in c.value for c in app.caption)
    ranking.set_value("Theo số sản phẩm").run()
    _check_no_errors(app)
    assert any("Số là lượng sản phẩm lệch" in c.value for c in app.caption)


def test_shap_bars_add_up_to_the_forecast():
    """The remainder bar closes the gap between the 9 shown factors and the forecast."""
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    table = next(m.value for m in app.markdown if "Đóng góp (thang log)" in m.value)
    values = [
        float(line.split("|")[2].strip().replace(",", "."))
        for line in table.splitlines()[2:]
    ]
    case = json.loads(
        Path("data/artifacts/shap_summary.json").read_text(encoding="utf-8")
    )["waterfall_cases"]["promo"]
    assert sum(values) == pytest.approx(case["f_x_log1p"], abs=0.06)


@pytest.mark.parametrize(
    "page", [None, "pages/1_TongQuan.py", "pages/2_KhuyenMai_Le.py", FORECAST]
)
def test_no_retired_claims(page):
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.sidebar.checkbox[-1].check().run()
    if page:
        app.switch_page(page).run()
    _check_no_errors(app)
    text = _all_text(app).lower()
    for phrase in (
        "đủ hàng trong biên",
        "ngày đủ hàng",
        "kiểm chứng độc lập",
        "gấp hơn 3 lần",
        "khớp chính xác tuyệt đối",
        "khuyến mãi 7 ngày liên tiếp",
        "hộp đen",
        "top 20",
        "đà bán tuần trước",
    ):
        assert phrase not in text, phrase


def test_promo_gap_shown_with_matched_comparison():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page("pages/2_KhuyenMai_Le.py").run()
    _check_no_errors(app)
    text = _all_text(app)
    assert "+618,94%" in text and "+9,42%" in text and "35,0%" in text
    assert "không chứng minh" in text


def test_home_states_result_with_scope():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    _check_no_errors(app)
    text = _all_text(app)
    for value in ("57,00", "96,54", "31/07–15/08/2017", "3.000.888"):
        assert value in text
    # Câu hỏi nghiên cứu chỉ có một bản, giống hệt bản Word và slide
    assert (
        "mô hình học máy có dự báo lượng bán 16 ngày tới chính xác hơn cách lấy lượng bán "
        "tuần vừa qua lặp lại cho 16 ngày tới không" in text
    )
    assert "dự báo chính xác hơn cách lấy lượng bán tuần vừa qua lặp lại cho 16 ngày tới bao nhiêu" in text
    assert "số bán tuần trước" not in text and "số tuần trước" not in text
    assert not app.expander
    # Kết quả trả lời cả hai vế, số lấy từ metrics.json
    saved = json.loads(Path("data/artifacts/metrics.json").read_text(encoding="utf-8"))
    best = saved["models"][saved["champion_model"]]["test_mae"]
    drop = 100 * (1 - best / saved["models"]["seasonal_naive"]["test_mae"])
    shown_drop = f"{drop:.1f}".replace(".", ",")
    assert any(h.value == "Tóm tắt kết quả" for h in app.subheader)
    assert "trên tập dữ liệu local_test, gồm 16 ngày 31/07–15/08/2017 trong bộ dữ liệu gốc" in text
    # Chỉ câu hỏi in đậm, câu trả lời là chữ thường
    assert "lặp lại cho 16 ngày tới không?</strong>" in text
    assert "<strong>Nên dự trữ thêm bao nhiêu cho 16 ngày?</strong>" in text
    assert f"<p>Có — giảm {shown_drop}% sai lệch</p>" in text
    assert "lệch trung bình 96,54 sản phẩm/ngày" in text
    assert "Dùng học máy sẽ giúp mức lệch giảm còn 57,00 sản phẩm/ngày." in text
    # Cả hai cột cùng khung 16 ngày
    assert (
        "<strong>Nên dự trữ thêm bao nhiêu cho 16 ngày?</strong>"
        "<p>Thử trên 10 ngành bán chạy nhất ở 54 cửa hàng: nếu chỉ nhập đúng bằng mức học máy dự báo, "
        "chỉ 63,9% cặp cửa hàng–ngành đủ hàng suốt 16 ngày (phần còn lại bị thiếu); còn khi nhập thêm "
        "trung bình 10,6% so với mức dự báo đó (nhiều hay ít tùy độ biến động từng ngành), "
        "tỷ lệ đủ hàng tăng lên 90,0%.</p></div>" in text
    )
    # Khoảng thấp–cao theo ngày chỉ nói ở trang Kết quả
    assert "78,66%" not in text and "6,47%" not in text
    assert app.metric[0].label == "Tổng sản lượng bán"
    assert "hơn 4,5 năm (01/01/2013–15/08/2017)" in text
    assert "3.000.888 bản ghi" in text and "54 cửa hàng × 33 ngành hàng × 1.684 ngày" in text
    assert 54 * 33 * 1684 == 3_000_888
    for label in ("Quy luật mua sắm", "Độ chính xác dự báo", "Hiệu quả dữ liệu bổ sung", "Gợi ý dự trữ hàng"):
        assert f"**{label}:**" in text


def test_each_question_points_to_the_pages_that_answer_it():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    _check_no_errors(app)
    links = [link.proto.label for link in app.main.get("page_link")]
    assert links[:6] == [
        "Nhịp mua hàng", "Khuyến mãi và lễ", "Kết quả", "Kết quả", "Kết quả", "Thử làm quản lý",
    ]
    for page, line in (
        ("pages/1_TongQuan.py", "Trả lời câu hỏi 1: Quy luật mua sắm"),
        ("pages/2_KhuyenMai_Le.py", "Trả lời câu hỏi 1: Quy luật mua sắm"),
        ("pages/4_MayHoc.py", "Cách kiểm tra, làm cơ sở cho câu hỏi 2 và 3"),
        (FORECAST, "Trả lời câu hỏi 2, 3 và phần đầu câu hỏi 4"),
        ("pages/5_QuanLyCuaHang.py", "Trả lời phần sau câu hỏi 4: nên dự trữ thêm bao nhiêu"),
    ):
        app.switch_page(page).run()
        _check_no_errors(app)
        assert app.caption[0].value == line


def test_question_three_explains_terms_and_measured_gap():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    _check_no_errors(app)
    text = _all_text(app)
    assert "**Nhóm cửa hàng:**" in text and "**Số ngày bất thường:**" in text
    saved = json.loads(Path("data/artifacts/metrics.json").read_text(encoding="utf-8"))
    runs = saved["ablation_multiseed"]
    without, with_both = (f"{runs[k]:.5f}".replace(".", ",") for k in ("base_mean", "full_mean"))
    assert f"chỉ giảm từ {without} xuống {with_both}, tức 0,00013" in text


@pytest.mark.parametrize("level", ["Vừa phải", "Cao"])
def test_manager_page_explains_why_reserve_differs_from_home(level):
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page("pages/5_QuanLyCuaHang.py").run()
    group = next(g for g in app.button_group if "Cao" in g.options)
    group.select(level).run()
    _check_no_errors(app)
    assert "7 ngày cần thêm trung bình 8,6%, cho 16 ngày là 10,6%" in _all_text(app)


def test_home_survives_missing_result_files(tmp_path, monkeypatch):
    from common import forecast as ui_forecast
    from common import reorder

    with monkeypatch.context() as patch:
        patch.setattr(ui_forecast, "ARTIFACTS", tmp_path)
        app = AppTest.from_file(
            str(Path("dashboard/app.py").resolve()), default_timeout=30
        ).run()
        _check_no_errors(app)
        assert any("Chưa có file kết quả" in item.value for item in app.info)

    monkeypatch.setattr(reorder, "REQUIRED", (tmp_path / "khong_co.parquet",))
    app.run()
    _check_no_errors(app)
    assert "57,00" in _all_text(app) and "Nên dự trữ thêm bao nhiêu cho 16 ngày" not in _all_text(app)


def test_presenter_notes_toggle_default_off_and_on():
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    assert "Gợi ý lời dẫn" not in _all_html(app)
    presenter_cb = [
        cb for cb in app.checkbox if "gợi ý thuyết trình" in cb.label.lower()
    ]
    assert len(presenter_cb) == 1
    presenter_cb[0].check().run()
    assert _all_html(app).count("Gợi ý lời dẫn") == 1

    # The choice follows the presenter to the next page
    app.switch_page(FORECAST).run()
    _check_no_errors(app)
    assert _all_html(app).count("Gợi ý lời dẫn") == 4


def test_graceful_degradation_partial_artifacts(tmp_path, monkeypatch):
    from common import forecast as ui_forecast

    metrics, frame, _ = ui_forecast.generate_mock_artifacts()
    frame = frame.iloc[:8640].copy()
    # Add top-level raw_before_cqr + global offsets WITHOUT metrics/quantile.json or shap_summary.json
    metrics["quantile"]["q_lo"] = 0.01
    metrics["quantile"]["q_hi"] = 0.02
    metrics["quantile"]["raw_before_cqr"] = {
        "pinball_p10": 12.0,
        "pinball_p50": 25.0,
        "pinball_p90": 15.0,
        "below_p10_pct": 14.0,
        "above_p90_pct": 10.0,
        "coverage_pct": 76.0,
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    frame.to_parquet(tmp_path / "quantile_predictions.parquet")
    preds_dir = tmp_path / "predictions"
    preds_dir.mkdir()
    point = frame[ui_forecast.KEYS + ["y_true", "p50"]].rename(
        columns={"p50": "y_pred"}
    )
    for model in ui_forecast.MODEL_KEYS:
        point.to_parquet(preds_dir / f"{model}.parquet")

    monkeypatch.setattr(ui_forecast, "ARTIFACTS", tmp_path)
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.switch_page(FORECAST).run()
    _check_no_errors(app)

    # Global CQR fallback works even without metrics/quantile.json
    assert len(app.button_group) == 1
    opt_after, opt_before = app.button_group[0].options
    app.button_group[0].select(opt_before).run()
    _check_no_errors(app)

    # Missing shap_summary.json degrades gracefully to info banner
    assert any("shap_summary.json" in item.value for item in app.info)


def test_results_page_wording_matches_home_and_saved_numbers():
    """Chữ đồng bộ với trang Bài toán, số lấy từ metrics.json, và đỉnh biểu đồ không bị cắt."""
    app = AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()
    app.sidebar.checkbox[-1].check().run()
    app.switch_page(FORECAST).run()
    _check_no_errors(app)
    text = _all_text(app)
    for old in ("máy đoán", "Máy đoán", "số tuần trước", "mỗi dòng"):
        assert old not in text, old

    saved = json.loads(Path("data/artifacts/metrics.json").read_text(encoding="utf-8"))
    best, naive = (saved["models"][k] for k in (saved["champion_model"], "seasonal_naive"))
    drop = f"{100 * (1 - best['test_mae'] / naive['test_mae']):.1f}".replace(".", ",")
    assert f"57,00 sản phẩm/ngày, giảm {drop}% so với cách lặp lại tuần vừa qua (lệch 96,54)" in text
    assert "là 0,6170" in text and "**10 ngành bán chạy nhất**" in text
    assert "tỷ lệ đủ hàng 90,0% ở trang Bài toán" in text
    assert "tức giảm 23%" in text and "so với 42 biến khi thêm 2 nhóm trên" in text
    assert text.count("cho mô hình học lâu hơn và học lại trên toàn bộ dữ liệu") == 2
    assert "Vì sao mức lệch 154,25 cao hơn 57,00 ở đầu trang?" in text
    assert "bán trung bình 1.435 sản phẩm/ngày tại mỗi cửa hàng, 23 ngành còn lại chỉ 46" in text
    assert any("chỉ áp dụng cho tab Khoảng thấp–cao" in m.value for m in app.sidebar.markdown)

    # Pinball Loss và CQR nằm ở mục của tab Khoảng thấp–cao, không còn ở mục điểm từng đợt
    boxes = {box.label: "\n".join(m.value for m in box.markdown) for box in app.expander}
    assert "Pinball Loss" in boxes["Xem thêm: P10, P50, P90 và cách chỉnh khoảng"]
    assert "Pinball Loss" not in boxes["Xem thêm: điểm từng đợt thi thử"]

    # Ba ca ví dụ đúng là đều trong tháng 7
    cases = json.loads(Path("data/artifacts/shap_summary.json").read_text(encoding="utf-8"))
    assert all(c["date"].startswith("2017-07") for c in cases["waterfall_cases"].values())

    charts = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    school = next(
        c for c in charts if [t.get("name") for t in c["data"]] == ["Bán thật", "Dự báo"]
    )
    assert school["layout"]["yaxis"]["range"][1] > 5415 * 1.1
