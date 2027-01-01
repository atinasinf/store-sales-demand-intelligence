"""Câu kết luận của hai trang lịch sử phải khớp số tính thẳng từ kho dữ liệu."""

from datetime import date
from pathlib import Path

import duckdb
import pytest
from streamlit.testing.v1 import AppTest

RHYTHM, PROMO = "pages/1_TongQuan.py", "pages/2_KhuyenMai_Le.py"
DB = "data/warehouse/store_sales.duckdb"


@pytest.fixture(autouse=True)
def dashboard_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("dashboard").resolve()))


@pytest.fixture
def app():
    return AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()


def text(app):
    assert not app.exception and not app.error
    parts = [e.body for e in app.get("html")]
    parts += [e.value for e in [*app.markdown, *app.caption]]
    return "\n".join(parts)


def test_rhythm_page_answer(app):
    page = text(app.switch_page(RHYTHM).run())
    for value in (
        "Cuối tuần bán cao hơn 39,35%",
        "Khách mua nhiều nhất vào cuối tuần, đầu tháng và tháng 12.",
        "**Đúng ngày lương:** bán cao hơn 1,41% so với ngày thường, tức gần như không khác",
        "**Ba ngày sau ngày 15:** gần như bằng các ngày còn lại",
        "chưa chứng minh được là do tiền lương",
        "Chủ nhật bán nhiều nhất, Thứ Năm ít nhất",
        "năm 2017 bán trung bình mỗi ngày cao hơn 10,48%",
    ):
        assert value in page, value


def test_three_rhythms_match_the_warehouse(app):
    """Tính lại nhịp tháng, nhịp năm và hai ngày ví dụ bằng SQL."""
    from common.data import load_filter_metadata, warehouse
    from common.formatting import number

    path, version = warehouse()
    source, *_ = load_filter_metadata(path, version)
    with duckdb.connect(DB, read_only=True) as con:
        con.execute(f"""CREATE TEMP TABLE d AS SELECT date_key AS day, sum(sales) AS sold
            FROM {source} WHERE NOT is_missing_day GROUP BY 1""")

        def lift(chosen, where="true"):
            return con.execute(f"""SELECT 100 * (avg(sold) FILTER ({chosen})
                / avg(sold) FILTER (NOT ({chosen})) - 1) FROM d WHERE {where}""").fetchone()[0]

        early = lift("day(day) <= 3")
        december = lift("month(day) = 12", "year(day) <= 2016")
        middle = lift("day(day) BETWEEN 16 AND 18")
        busy, quiet = (
            con.execute("SELECT sold FROM d WHERE day = ?", [d]).fetchone()[0]
            for d in (date(2016, 12, 3), date(2016, 2, 25))
        )
        produce = dict(
            con.execute(f"""SELECT month(date_key), sum(sales) / count(DISTINCT date_key) FROM {source}
                WHERE family = 'PRODUCE' AND year(date_key) = 2014 AND NOT is_missing_day GROUP BY 1""").fetchall()
        )
    page = text(app.switch_page(RHYTHM).run())
    assert f"bán cao hơn {number(early)}% so với các ngày còn lại" in page
    assert f"bán cao hơn {number(december)}% so với các tháng khác" in page
    assert abs(middle) < 3
    assert f"**{number(busy, 0)}**" in page and f"**{number(quiet, 0)}**" in page
    assert f"gấp khoảng {number(busy / quiet, 1)} lần" in page
    # Lời giải thích về khúc nhảy năm 2014 phải đúng với số liệu
    assert produce[2] < 1000 and produce[3] > 100_000
    assert "rau củ quả gần như bằng 0" in page


def test_payday_labels_sit_on_the_right_bars(app):
    import json

    app.switch_page(RHYTHM).run()
    charts = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    chart = next(c for c in charts if len(c["layout"].get("annotations", [])) == 2)
    days = chart["data"][0]["x"]
    marked = {a["text"]: days[a["x"]] for a in chart["layout"]["annotations"]}
    assert marked == {"Lương ngày 15": "15", "Lương cuối tháng": "31"}


def test_rhythm_page_with_one_month_or_one_family(app):
    app.switch_page(RHYTHM).run()
    app.date_input[0].set_value((date(2017, 7, 1), date(2017, 7, 31))).run()
    page = text(app)
    assert "Chọn ít nhất hai tháng" in page and "Chọn ít nhất một năm" in page
    assert "| 2. Trong tháng |" not in page and "| 3. Trong năm |" not in page
    assert "Khách mua nhiều nhất" not in page

    app.button[0].click().run()
    app.multiselect[1].set_value(["SCHOOL AND OFFICE SUPPLIES"]).run()
    page = text(app)
    # Ngành này không đông vào tháng 12 nên câu kết luận chung không được hiện
    assert "rau củ quả gần như bằng 0" not in page


def test_rhythm_page_follows_the_filter(app):
    app.switch_page(RHYTHM).run()
    # Chỉ có ngày trong tuần: không được nói gì về cuối tuần hay so với năm trước
    app.date_input[0].set_value((date(2017, 7, 3), date(2017, 7, 7))).run()
    page = text(app)
    assert "chưa đủ ngày để so cuối tuần" in page
    assert "Cuối tuần bán" not in page and "cùng kỳ năm" not in page


@pytest.mark.parametrize("page", [RHYTHM, PROMO])
def test_reset_clears_the_filter_boxes_on_screen(app, page):
    """Ô lọc phải là ô mới. Cùng mã ô thì trình duyệt giữ nguyên lựa chọn cũ trên màn hình."""
    app.switch_page(page).run()
    app.date_input[0].set_value((date(2014, 1, 24), date(2015, 1, 7)))
    app.multiselect[0].set_value([5, 7])
    app.multiselect[1].set_value(["BOOKS"])
    app.checkbox[0].check().run()
    before = {box.proto.id for box in (app.date_input[0], *app.multiselect, app.checkbox[0])}
    next(b for b in app.button if b.label == "Đặt lại bộ lọc").click().run()
    text(app)
    boxes = [app.date_input[0], *app.multiselect, app.checkbox[0]]
    assert [box.value for box in boxes] == [
        (date(2013, 1, 1), date(2017, 8, 15)), [], [], False,
    ]
    assert not before & {box.proto.id for box in boxes}


def test_promo_page_answer(app):
    page = text(app.switch_page(PROMO).run())
    for value in (
        "hàng có khuyến mãi bán cao hơn 9,42%",
        "ngày nghỉ lễ bán cao hơn 12,67%",
        "+618,94%",
        "+18,82%",
        "không chứng minh",
    ):
        assert value in page, value


def test_promo_page_without_promotions(app):
    app.switch_page(PROMO).run()
    app.multiselect[1].set_value(["BOOKS"]).run()
    page = text(app)
    assert "hàng có khuyến mãi bán cao hơn" not in page
    assert "hàng có khuyến mãi bán thấp hơn" not in page
    assert "chưa đủ ngày có và không có khuyến mãi" in page


def test_promo_page_explains_what_is_mixed(app):
    """Lẫn ngày lễ bao nhiêu, bỏ ra thì còn bao nhiêu, và hai bảng ví dụ: tính lại bằng SQL."""
    from common.data import load_filter_metadata, warehouse
    from common.formatting import number

    path, version = warehouse()
    source, *_ = load_filter_metadata(path, version)
    with duckdb.connect(DB, read_only=True) as con:
        con.execute(f"""CREATE TEMP TABLE s AS SELECT store_nbr, family, sales, day_of_week AS dw,
            date_key AS day, strftime(date_key, '%Y-%m') AS ym, onpromotion > 0 AS promo,
            coalesce(is_holiday_off, 0) = 1 AS off,
            coalesce(is_work_day, 0) + coalesce(is_event, 0) > 0 AS other
            FROM {source} WHERE NOT is_missing_day""")

        def matched(case, base, keys="store_nbr, family, ym, dw"):
            return con.execute(f"""WITH b AS (SELECT {keys}, avg(sales) AS usual FROM s WHERE {base} GROUP BY ALL)
                SELECT 100 * (sum(sales) / sum(usual) - 1) FROM s JOIN b USING ({keys}) WHERE {case}""").fetchone()[0]

        plain = matched("promo AND NOT off AND NOT other", "NOT promo AND NOT off AND NOT other")
        same = matched(
            "off AND NOT other", "NOT off AND NOT other", "store_nbr, family, ym, dw, promo"
        )
        shares = con.execute("""SELECT 100.0 * count(*) FILTER (off AND promo) / count(*) FILTER (promo),
            100.0 * count(*) FILTER (off AND NOT promo) / count(*) FILTER (NOT promo) FROM s""").fetchone()
        bread = con.execute("""SELECT day, promo, sales FROM s WHERE store_nbr = 24
            AND family = 'BREAD/BAKERY' AND ym = '2016-02' AND dw = 6 ORDER BY day""").fetchall()
        food = con.execute("""SELECT day, off, sales FROM s WHERE store_nbr = 44
            AND family = 'GROCERY I' AND ym = '2016-08' AND dw = 5 ORDER BY day""").fetchall()
    page = text(app.switch_page(PROMO).run())
    assert f"chênh lệch là **+{number(plain)}%**" in page
    assert f"chênh lệch là **+{number(same)}%**" in page
    assert f"{number(shares[0])}% số dòng có khuyến mãi và {number(shares[1])}% số dòng không có" in page
    for rows, tags in (
        (bread, ("Không khuyến mãi", "Có khuyến mãi")),
        (food, ("Ngày thường", "Nghỉ lễ")),
    ):
        assert len(rows) == 4
        for day, on, sold in rows:
            assert f"| {day:%d/%m/%Y} | {tags[on]} | {number(sold, 0)} |" in page


def test_holiday_match_by_hand():
    """Tính lại bằng cách ghép từng dòng nghỉ lễ với trung bình ngày thường cùng điều kiện."""
    from common.data import load_filter_metadata, warehouse
    from common.matched import matched_holiday

    path, version = warehouse()
    source, bounds, *_ = load_filter_metadata(path, version)
    with duckdb.connect(DB, read_only=True) as con:
        expected = con.execute(f"""
            WITH s AS (
                SELECT store_nbr, family, sales, day_of_week,
                       year(date_key) * 100 + month(date_key) AS ym,
                       coalesce(is_holiday_off, 0) AS h,
                       coalesce(is_work_day, 0) + coalesce(is_event, 0) AS other
                FROM {source} WHERE NOT is_missing_day
            ), plain AS (
                SELECT store_nbr, family, ym, day_of_week, avg(sales) AS usual
                FROM s WHERE h = 0 AND other = 0 GROUP BY ALL
            )
            SELECT 100 * (sum(sales) / sum(usual) - 1)
            FROM s JOIN plain USING (store_nbr, family, ym, day_of_week)
            WHERE h = 1 AND other = 0
        """).fetchone()[0]
    got, share = matched_holiday(path, version, source, *bounds, (), ())
    assert got == pytest.approx(expected, abs=1e-6)
    assert 0 < share <= 100


def test_promo_page_details_match_the_warehouse(app):
    """Ba mục xem thêm: số theo ngành, theo loại ngày và tỷ lệ bán bằng 0 phải khớp SQL tính riêng."""
    from common.data import load_filter_metadata, warehouse
    from common.matched import by_day_type, promo_by_family, zero_rows

    path, version = warehouse()
    source, bounds, *_ = load_filter_metadata(path, version)
    scope = (path, version, source, *bounds, (), ())
    with duckdb.connect(DB, read_only=True) as con:
        con.execute(f"""CREATE TEMP TABLE s AS SELECT store_nbr, family, sales, day_of_week AS dw, date_key AS day,
            strftime(date_key, '%Y-%m') AS ym, onpromotion > 0 AS promo,
            concat(coalesce(is_holiday_off, 0), coalesce(is_work_day, 0), coalesce(is_event, 0)) AS kind
            FROM {source} WHERE NOT is_missing_day""")
        keys = "store_nbr, family, ym, dw"

        def matched(base, case, by):
            return dict(con.execute(f"""WITH b AS (SELECT {keys}, avg(sales) AS usual FROM s WHERE {base} GROUP BY ALL)
                SELECT {by}, 100 * (sum(sales) / sum(usual) - 1) FROM s JOIN b USING ({keys})
                WHERE {case} GROUP BY 1""").fetchall())

        families = matched("NOT promo", "promo", "family")
        kinds = matched("kind = '000'", "kind <> '000'", "kind")
        books = con.execute("SELECT 100.0 * count(*) FILTER (sales = 0) / count(*) FROM s WHERE family = 'BOOKS'").fetchone()[0]
        late = con.execute("""SELECT count(*) FROM (SELECT store_nbr, min(day) FILTER (sales > 0) AS first
            FROM s GROUP BY 1) WHERE first > DATE '2013-01-11'""").fetchone()[0]
    got = promo_by_family(*scope).dropna(subset=["lift"]).set_index("family").lift.to_dict()
    assert got == pytest.approx(families, abs=1e-6)
    assert by_day_type(*scope).lift.to_dict() == pytest.approx(kinds, abs=1e-6)
    zeros = zero_rows(*scope).groupby("family")[["n", "before", "after"]].sum().loc["BOOKS"]
    assert 100 * (zeros.before + zeros.after) / zeros.n == pytest.approx(books)

    page = text(app.switch_page(PROMO).run())
    assert f"có {late} cửa hàng như vậy" in page
    assert "làm bù (5 ngày)" in page and "sách 97,0%" in page
    assert "Không có khuyến mãi lần nào: sách." in page
    assert "Hỏi sâu" not in page and "Trung vị" not in page


@pytest.mark.parametrize(
    ("dates", "stores", "families"),
    [
        ((date(2016, 12, 25), date(2016, 12, 26)), [], []),
        ((date(2017, 7, 3), date(2017, 7, 9)), [52], ["GROCERY I"]),
        ((date(2013, 1, 1), date(2014, 1, 1)), [52], []),
        ((date(2013, 1, 1), date(2017, 8, 15)), [44], ["BOOKS"]),
    ],
)
def test_promo_page_details_with_narrow_filters(app, dates, stores, families):
    app.switch_page(PROMO).run()
    app.date_input[0].set_value(dates)
    app.multiselect[0].set_value(stores)
    app.multiselect[1].set_value(families).run()
    page = text(app)
    assert "nan" not in page.lower().split() and "None" not in page
