"""Trang Thử làm quản lý cửa hàng: công thức, hệ số, giới hạn và giao diện."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PAGE = "pages/5_QuanLyCuaHang.py"


@pytest.fixture(autouse=True)
def dashboard_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("dashboard").resolve()))


@pytest.fixture
def reorder():
    from common import reorder

    return reorder


@pytest.fixture
def page():
    app = AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=60)
    app.run()
    return ok(app.switch_page(PAGE).run())


def ok(app):
    assert not app.exception and not app.error, [e.value for e in app.exception]
    return app


def text(app):
    return "\n".join(
        [e.value for e in [*app.markdown, *app.caption]] + [e.body for e in app.get("html")]
    )


@pytest.mark.parametrize(
    ("expected", "factor", "stock", "order"),
    [
        (100, 1.1, 50, 61),  # 110,00000000000001 - 50 làm tròn lên
        (100, 1.05, 0, 105),
        (100, 1.05, None, 105),
        (100, 1.05, float("nan"), 105),
        (100, 1.05, -20, 105),
        (100, 1.05, 500, 0),
        (100, 0.8, 0, 100),  # hệ số không bao giờ dưới 1
        (0, 1.2, 0, 0),
        (10.2, 1.0, 0, 11),
    ],
)
def test_order_quantity(reorder, expected, factor, stock, order):
    assert reorder.order_quantity(expected, factor, stock)[1] == order


def test_run_out_date(reorder):
    daily = pd.Series(10.0, index=pd.date_range("2017-08-16", periods=16))
    assert reorder.run_out_date(daily, 0) == pd.Timestamp("2017-08-16")
    assert reorder.run_out_date(daily, 30) == pd.Timestamp("2017-08-19")
    assert reorder.run_out_date(daily, 160) is None


def test_daily_cover_matches_run_out_day(reorder):
    daily = pd.Series(10.0, index=pd.date_range("2017-08-16", periods=16))
    assert reorder.daily_cover(daily, 25).tolist() == [1, 1, 0.5] + [0] * 13
    assert reorder.run_out_date(daily, 25) == daily.index[2]
    assert reorder.daily_cover(daily, None).tolist() == [0] * 16
    assert reorder.daily_cover(daily, 160).tolist() == [1] * 16


@pytest.mark.parametrize(
    ("typed", "value"),
    [
        ("62000", 62000), ("62.000", 62000), ("62,000", 62000), ("1.234.567", 1234567),
        (" 62 000 ", 62000), ("12,5", 12), ("0", 0), ("", 0), ("-20", 0), ("-1.000", 0),
        ("abc", None), ("62k", None), ("1.2.3", None),
    ],
)  # fmt: skip
def test_typed_stock_is_read_the_vietnamese_way(reorder, typed, value):
    assert reorder.read_count(typed) == value


def test_promo_is_kept_between_zero_and_past_maximum(reorder):
    plan = reorder.planned_promo
    assert plan([5, 30], 10, 35).tolist() == [15, 35]
    assert plan([5, 30], -10, 35).tolist() == [0, 20]
    assert plan([5, 30], None, 35).tolist() == [5, 30]
    # Lịch gốc đã vượt mức từng có thì không tự ý cắt
    assert plan([50], 0, 35).tolist() == [50]
    assert plan([50], 10, 35).tolist() == [50]


def test_factors_use_trial_rounds_only_and_never_below_one(reorder):
    predictions = reorder.load_predictions()
    spoiled = predictions.copy()
    spoiled.loc[spoiled.split_name == "local_test", "y_true"] *= 100
    for days in reorder.HORIZONS:
        normal = reorder.factors_from(predictions, days, 0.8)
        assert (normal >= 1).all() and np.isfinite(normal).all()
        pd.testing.assert_series_equal(normal, reorder.factors_from(spoiled, days, 0.8))
        assert (reorder.factors_from(predictions, days, 0.9) >= normal).all()


@pytest.mark.parametrize(
    ("days", "level", "rates"),
    [
        (3, 0.8, (75.9, 47.8, 7.8)),
        (3, 0.9, (85.2, 47.8, 13.3)),
        (7, 0.8, (84.4, 59.6, 8.6)),
        (7, 0.9, (91.7, 59.6, 13.3)),
        (16, 0.8, (90.0, 63.9, 10.6)),
        (16, 0.9, (94.3, 63.9, 16.0)),
    ],
)
def test_measured_rates(reorder, days, level, rates):
    from common.forecast import load_core_families

    found = reorder.measured_rates(days, level, tuple(load_core_families()))
    assert found == pytest.approx(rates, abs=0.051)


def test_store_44_reference_example(reorder):
    families = ["GROCERY I", "PRODUCE", "DAIRY", "BEVERAGES"]
    sheet = reorder.order_sheet(
        reorder.store_forecast(44),
        dict.fromkeys(families, 0),
        reorder.safety_factors(7, 0.8),
        7,
    )
    assert sheet.expected.round().tolist() == [73922, 70451, 18191, 76941]
    assert sheet.need.round().tolist() == [78068, 73304, 18298, 89142]


def test_every_store_gets_a_full_forecast(reorder):
    for store in (1, 25, 52, 54):
        frame = reorder.store_forecast(store)
        assert len(frame) == 33 * 16
        assert np.isfinite(frame.p).all() and (frame.p >= 0).all()


def test_page_runs_and_states_its_limits(page):
    shown = text(page)
    for phrase in (
        "Nên đặt thêm 4 trên 4 ngành",
        "| 73.922 |",
        "84,4%",
        "59,6%",
        "số ví dụ",
        "không theo từng món",
        "Cửa hàng mới",
        "không phải hôm nay ngoài đời",
        "tới 30/07/2017",
        "không có tồn kho",
        "Chưa có số bán thật",
    ):
        assert phrase in shown, phrase


def calendar(app):
    """Các hàng của lịch hết hàng, từ trên xuống."""
    return [t for t in app.text_input if t.key.startswith("shop_stock_")]


def type_stock(app, family, value):
    next(t for t in calendar(app) if t.key == f"shop_stock_{family}").set_value(value).run()
    return ok(app)


def test_calendar_follows_typed_stock(page):
    for family, value in {
        "GROCERY I": "62000", "PRODUCE": "24.000", "DAIRY": "19500", "BEVERAGES": "45000",
    }.items():  # fmt: skip
        type_stock(page, family, value)
    shown = text(page)
    assert "Nên đặt thêm 3 trên 4 ngành. Rau củ quả cần gấp nhất, dự kiến hết hàng ngày 18/08." in shown
    assert [t.label for t in calendar(page)] == ["Rau củ quả", "Đồ uống", "Tạp hóa khô", "Sữa"]
    assert [t.value for t in calendar(page)] == ["24.000", "45.000", "62.000", "19.500"]
    for order in ("49.304", "44.142", "16.068"):
        assert f"<strong>{order}</strong>" in shown and f"**{order}**" in shown
    assert shown.count('class="bar"') == 4 * 16
    # Người xem tự cộng trừ trên phiếu phải ra đúng số nên đặt
    assert "| Tạp hóa khô | 73.922 | 4.146 | 62.000 | **16.068** |" in shown
    assert "| Đồ uống | 76.941 | 12.201 | 45.000 | **44.142** |" in shown

    type_stock(page, "PRODUCE", "hai tấn")
    assert any("chỉ nhận số" in w.value for w in page.warning)
    assert calendar(page)[0].value == "24.000"

    # Thêm ngành khác thì số đã gõ vẫn còn
    page.multiselect[0].set_value(["PRODUCE", "DAIRY", "CLEANING"]).run()
    assert {"24.000", "19.500"} <= {t.value for t in calendar(ok(page))}


def examples(app):
    return next(g for g in app.button_group if g.key == "shop_example")


def pick(app, name):
    """Chọn một ví dụ, hoặc bỏ chọn khi `name` là None (giống bấm lại nút đang chọn)."""
    examples(app).set_value(name).run()
    return ok(app)


def test_scenarios_and_controls(page):
    promo_title = "Đổi khuyến mãi thì lượng bán thay đổi bao nhiêu?"
    pick(page, "Kho gần cạn")
    shown = text(page)
    assert "ngành cùng dự kiến hết hàng ngày" in shown
    assert "cần đặt nhiều nhất" in shown

    pick(page, "Sắp khuyến mãi lớn")
    assert promo_title in [s.value for s in page.subheader]
    pick(page, "Tuần bình thường")
    assert promo_title not in [s.value for s in page.subheader]

    page.selectbox[0].set_value(52).run()
    assert "Cửa hàng 52" in text(ok(page))
    page.multiselect[0].set_value([]).run()
    assert any("ít nhất một ngành" in w.value for w in ok(page).warning)


def test_selected_example_is_shown_and_can_be_cancelled(page):
    def stock():
        return {t.key: t.value for t in calendar(page)}

    start = stock()
    assert examples(page).value == "Tuần bình thường"
    pick(page, "Kho gần cạn")
    assert examples(page).value == "Kho gần cạn" and stock() != start
    assert "Đang dùng số ví dụ “Kho gần cạn”" in text(page)
    pick(page, None)
    assert examples(page).value == "Tuần bình thường" and stock() == start

    # Tự gõ số thì không còn ví dụ nào được chọn, thử ví dụ rồi bỏ thì số đã gõ quay lại
    type_stock(page, "DAIRY", "19.500")
    mine = stock()
    assert examples(page).value is None and "Không chọn số ví dụ nào" in text(page)
    pick(page, "Kho gần cạn")
    pick(page, "Sắp khuyến mãi lớn")
    assert stock() != mine
    pick(page, None)
    assert examples(page).value is None and stock() == mine

    # Đổi cửa hàng thì điền lại số ví dụ của cửa hàng mới
    page.selectbox[0].set_value(52).run()
    assert examples(ok(page)).value == "Tuần bình thường" and stock() != mine


def test_sections_explain_themselves(page):
    shown = text(page)
    for phrase in (
        "Nên đặt thêm = Dự kiến bán + Dự phòng − Đang có",
        "không phải phần trăm giảm giá",
        "Hai đường càng sát nhau",
        "| **Mức “Vừa phải”** | **8,6%** | **84,4%** |",
        "| Mức “Cao” | 13,3% | 91,7% |",
    ):
        assert phrase in shown, phrase
    assert "máy đoán" not in shown.lower()


def test_missing_model_does_not_crash(page, reorder, monkeypatch, tmp_path):
    monkeypatch.setattr(reorder, "REQUIRED", (tmp_path / "lightgbm_models.joblib",))
    page.run()
    assert any("lightgbm_models.joblib" in i.value for i in ok(page).info)
