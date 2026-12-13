"""Regression checks for DA-06 through DA-09. Run from the repository root."""

import json
from datetime import date
from pathlib import Path
from time import perf_counter

import duckdb
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def dashboard_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("dashboard").resolve()))


OVERVIEW = "pages/1_TongQuan.py"
PROMO = "pages/2_KhuyenMai_Le.py"
FORECAST = "pages/3_DuBao_ML_SafetyStock.py"


def check(app):
    assert not app.exception and not app.error, [
        e.value for e in [*app.exception, *app.error]
    ]
    return [m.value for m in app.metric]


def switch(app, page):
    return check(app.switch_page(page).run())


def select(app, start, end, stores, families):
    app.date_input[0].set_value((date.fromisoformat(start), date.fromisoformat(end)))
    app.multiselect[0].set_value(stores)
    app.multiselect[1].set_value(families)
    return check(app.run())


@pytest.fixture
def app():
    return AppTest.from_file(
        str(Path("dashboard/app.py").resolve()), default_timeout=30
    ).run()


def test_navigation_and_history(app):
    assert check(app)[1:] == ["54", "33", "1.684"]
    assert len(app.sidebar.get("page_link")) == 4
    assert switch(app, OVERVIEW)[3] == "20,37%"
    start = perf_counter()
    result = select(app, "2017-07-01", "2017-07-31", [], [])
    print("July filter", perf_counter() - start)
    assert result[1] == "871.337,99"
    select(app, "2017-07-01", "2017-07-31", [40], ["GROCERY I"])
    switch(app, PROMO)
    assert app.multiselect[0].value == [40]
    assert app.multiselect[1].value == ["GROCERY I"]
    assert app.date_input[0].value == (date(2017, 7, 1), date(2017, 7, 31))
    select(app, "2017-07-14", "2017-07-15", [40], ["BABY CARE"])
    switch(app, OVERVIEW)
    assert any("Mức nền bằng 0" in c.value and "—" in c.value for c in app.caption)
    switch(app, FORECAST)
    switch(app, PROMO)
    assert app.multiselect[1].value == ["BABY CARE"]
    assert app.multiselect[0].value == [40]
    app.button[0].click().run()
    assert check(app)[:2] == ["3.000.888", "20,37%"]
    assert switch(app, OVERVIEW)[0] == "1,07 tỷ"
    assert all(m.value == [] for m in app.multiselect)


def test_history_edges(app):
    for page in (OVERVIEW, PROMO):
        default = switch(app, page)
        app.checkbox[0].check().run()
        assert check(app) == default
        assert any("7.128" in c.value and "4 ngày" in c.value for c in app.caption)
        assert not select(app, "2016-12-25", "2016-12-25", [], [])
        assert app.warning
        app.button[0].click().run()
    start = perf_counter()
    app.multiselect[1].set_value(["GROCERY I"]).run()
    print("Grocery filter", perf_counter() - start)
    assert check(app)[2] == "+62,31%"
    app.multiselect[1].set_value(["BOOKS"]).run()
    assert check(app)[2] == "—"


def test_forecast_scope(app, tmp_path, monkeypatch):
    # Isolate the mock path even after the team delivers production artifacts.
    from common import forecast as ui_forecast

    monkeypatch.setattr(ui_forecast, "ARTIFACTS", tmp_path)
    switch(app, FORECAST)
    assert any("giả lập" in item.value for item in app.info)
    global_metrics = check(app)[:3]
    app.selectbox[2].set_value(1)
    app.selectbox[3].set_value("GROCERY I").run()
    assert check(app)[:3] == global_metrics
    assert any("16 quan sát" in c.value for c in app.caption)
    app.toggle[0].set_value(True).run()
    assert any("8.640 quan sát" in c.value for c in app.caption)


def test_ml_contract_and_refresh(tmp_path):
    from common import forecast

    metrics, frame, _ = forecast.generate_mock_artifacts()
    frame = frame.iloc[:8640].copy()
    assert forecast.load_ml_artifacts(tmp_path)[2]
    meta = tmp_path / "metrics.json"
    meta.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="quantile_predictions"):
        forecast.load_ml_artifacts(tmp_path)
    quantiles = tmp_path / "quantile_predictions.parquet"
    frame.to_parquet(quantiles)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    point = frame[forecast.KEYS + ["y_true", "p50"]].rename(columns={"p50": "y_pred"})
    for model in forecast.MODEL_KEYS:
        point.to_parquet(predictions / f"{model}.parquet")
    assert not forecast.load_ml_artifacts(tmp_path)[2]
    point.drop(columns="y_pred").to_parquet(predictions / "ridge.parquet")
    with pytest.raises(ValueError, match="ridge.parquet.*y_pred"):
        forecast.load_ml_artifacts(tmp_path)
    frame.loc[0, "p10"] = frame.loc[0, "p90"] + 1
    frame.to_parquet(quantiles)
    with pytest.raises(ValueError, match="P10"):
        forecast.load_ml_artifacts(tmp_path)


def test_gold_mart_and_refresh(tmp_path, monkeypatch):
    from common import data

    db = tmp_path / "test.duckdb"
    monkeypatch.setattr(data, "DB", db)
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE SCHEMA gold")
        con.execute(
            "CREATE TABLE gold.dim_store AS SELECT 1 store_nbr, 'Quito' city, 'A' store_type"
        )
        con.execute(
            "CREATE TABLE gold.dim_date AS SELECT DATE '2017-01-02' date_key,1 day_of_week,0 is_payday_cycle"
        )
        con.execute(
            "CREATE TABLE gold.dim_product_family AS SELECT 1 family_id,'BOOKS' family_name"
        )
        con.execute(
            "CREATE TABLE gold.dim_holiday_store_daily AS SELECT date_key,1 store_nbr,0 is_holiday_off,0 is_work_day,0 is_event FROM gold.dim_date"
        )
        con.execute(
            "CREATE TABLE gold.fact_sales_daily AS SELECT date_key,1 store_nbr,1 family_id,'BOOKS' AS family,0 onpromotion,5 sales,false is_missing_day FROM gold.dim_date"
        )
    for source, expected in [(data.FACT, 5), (data.MART, 10)]:
        path, version = data.warehouse()
        table, (lo, hi), _, _ = data.load_filter_metadata(path, version)
        assert table == source
        args = path, version, source, lo, hi, (), ()
        assert data.daily_sales(*args).daily_sales.sum() == expected
        assert data.load_page_data(*args)[2].iloc[0].volume == expected
        if source == data.FACT:
            with duckdb.connect(str(db)) as con:
                con.execute("""CREATE TABLE gold.mart_kpi_daily AS
                    SELECT * REPLACE(10 AS sales) FROM gold.fact_sales_daily
                    JOIN gold.dim_date USING(date_key)
                    JOIN gold.dim_holiday_store_daily USING(date_key,store_nbr)""")


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("duplicate", "trùng khóa"),
        ("short", "16 ngày"),
        ("missing", "thiếu giá trị"),
        ("wrong_type", "store_nbr"),
        ("negative", "y_pred"),
    ],
)
def test_invalid_model_output(issue, message):
    import pandas as pd
    from common.forecast import validate_predictions

    frame = pd.DataFrame(
        {
            "split_name": "local_test",
            "store_nbr": 1,
            "family": "GROCERY I",
            "date": pd.date_range("2017-07-31", periods=16),
            "y_true": 10.0,
            "y_pred": 11.0,
        }
    )
    if issue == "duplicate":
        frame.loc[1, "date"] = frame.loc[0, "date"]
    elif issue == "short":
        frame = frame.iloc[:-1]
    elif issue == "missing":
        frame.loc[2, "y_true"] = float("nan")
    elif issue == "wrong_type":
        frame["store_nbr"] = "1"
    else:
        frame.loc[3, "y_pred"] = -1
    with pytest.raises(ValueError, match=message):
        validate_predictions(frame, "ridge.parquet")
