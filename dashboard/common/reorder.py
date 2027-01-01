"""Dự báo 16–31/08/2017 và công thức đặt hàng cho trang Thử làm quản lý cửa hàng."""

import math
import re
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.features.features_base import build_base_features  # noqa: E402

DATASET = ROOT / "data/artifacts/ml_base_dataset.parquet"
MODEL = ROOT / "data/artifacts/models/lightgbm_models.joblib"
PREDICTIONS = ROOT / "data/artifacts/predictions/lightgbm.parquet"
SCHEDULE = ROOT / "data/raw/test.csv"
WAREHOUSE = ROOT / "data/warehouse/store_sales.duckdb"
CONFIG = ROOT / "config/config.yaml"
REQUIRED = (DATASET, MODEL, PREDICTIONS, SCHEDULE, WAREHOUSE, CONFIG)

FIRST_DAY = pd.Timestamp("2017-08-16")
LAST_DAY = pd.Timestamp("2017-08-31")
HISTORY_FROM = pd.Timestamp("2016-05-01")  # đủ cho biến cùng kỳ năm trước
LEVELS = {"Vừa phải": 0.8, "Cao": 0.9}
HORIZONS = (3, 7, 16)
FLAGS = ["is_holiday_off", "is_work_day", "is_event"]


def missing_files():
    return [p.name for p in REQUIRED if not p.is_file()]


# ---------- Công thức đặt hàng, không phụ thuộc Streamlit ----------


def clean_input(value):
    """Ô trống hoặc số âm tính là 0."""
    return 0.0 if value is None or pd.isna(value) else max(0.0, float(value))


def order_quantity(expected, factor, stock):
    """Số nên đặt thêm, làm tròn lên. Hệ số an toàn không bao giờ dưới 1."""
    need = expected * max(1.0, factor)
    return need, max(0, math.ceil(need - clean_input(stock)))


def run_out_date(daily, stock):
    """Ngày đầu tiên tổng dự báo cộng dồn vượt hàng đang có. None nếu đủ cả 16 ngày."""
    over = daily.sort_index().cumsum() > clean_input(stock)
    return over.idxmax() if over.any() else None


def daily_cover(daily, stock):
    """Phần lượng bán dự kiến mỗi ngày mà kho còn đáp ứng được, từ 0 tới 1."""
    daily = daily.sort_index()
    left = clean_input(stock) - daily.cumsum().shift(1, fill_value=0)
    return (left / daily.where(daily > 0)).clip(0, 1).fillna(1.0)


def read_count(text):
    """Đọc số người dùng gõ: 62000, 62.000 hay 62,000. Trả None nếu không phải số."""
    text = re.sub(r"\s", "", text or "")
    if not text:
        return 0
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", text):
        text = re.sub(r"[.,]", "", text)
    elif not re.fullmatch(r"-?\d+([.,]\d+)?", text):
        return None
    return max(0, round(float(text.replace(",", "."))))


def planned_promo(scheduled, extra, ceiling):
    """Lịch khuyến mãi sau khi người dùng thêm bớt, chặn trong khoảng 0 tới mức từng có.

    Lịch gốc cao hơn mức từng có thì giữ nguyên lịch gốc.
    """
    extra = 0 if extra is None or pd.isna(extra) else extra
    scheduled = np.asarray(scheduled, dtype=float)
    return np.clip(scheduled + extra, 0, np.maximum(scheduled, ceiling))


def order_sheet(forecast, stock, factors, days):
    """Mỗi ngành một dòng, theo thứ tự trong `stock`."""
    last = FIRST_DAY + pd.Timedelta(days=days - 1)
    rows = []
    for family, on_hand in stock.items():
        daily = forecast[forecast.family == family].set_index("date").p
        expected = daily[daily.index <= last].sum()
        need, order = order_quantity(expected, factors[family], on_hand)
        rows.append(
            {
                "family": family,
                "expected": expected,
                "buffer": need - expected,
                "need": need,
                "stock": clean_input(on_hand),
                "order": order,
                "run_out": run_out_date(daily, on_hand),
            }
        )
    return pd.DataFrame(rows)


# ---------- Hệ số an toàn từ sai số thật ----------


def window_totals(predictions, days):
    """Tổng bán thật và tổng dự báo của `days` ngày đầu, theo đợt, cửa hàng, ngành."""
    start = predictions.groupby("split_name").date.transform("min")
    inside = predictions[(predictions.date - start).dt.days < days]
    return (
        inside.groupby(["split_name", "store_nbr", "family"], observed=True)[
            ["y_true", "y_pred"]
        ]
        .sum()
        .reset_index()
    )


def factors_from(predictions, days, level):
    """Bách phân vị của bán thật / dự báo ở hai đợt thi thử, không nhỏ hơn 1."""
    totals = window_totals(predictions, days)
    trial = totals[totals.split_name.isin(["fold_1", "fold_2"])]
    ratio = trial.y_true / trial.y_pred.clip(lower=1)
    return ratio.groupby(trial.family, observed=True).quantile(level).clip(lower=1)


@st.cache_data
def load_predictions():
    frame = pd.read_parquet(PREDICTIONS)
    frame["date"] = pd.to_datetime(frame.date)
    frame["family"] = frame.family.astype(str)
    return frame


@st.cache_data
def safety_factors(days, level):
    return factors_from(load_predictions(), days, level)


@st.cache_data
def measured_rates(days, level, families):
    """Thử lại trên 16 ngày kiểm thử: (% đủ hàng, % đủ khi không dự phòng, % hàng dự phòng)."""
    totals = window_totals(load_predictions(), days)
    test = totals[(totals.split_name == "local_test") & totals.family.isin(families)]
    factor = test.family.map(safety_factors(days, level))
    return (
        100 * (test.y_true <= test.y_pred * factor).mean(),
        100 * (test.y_true <= test.y_pred).mean(),
        100 * (((factor - 1) * test.y_pred).sum() / test.y_pred.sum()),
    )


# ---------- Dự báo cho một cửa hàng ----------


@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_model():
    return joblib.load(MODEL)["local_test"]


@st.cache_data
def load_config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@st.cache_data(max_entries=54)
def store_history(store):
    frame = pd.read_parquet(
        DATASET, filters=[("store_nbr", "==", store)]
    )
    frame["date"] = pd.to_datetime(frame.date)
    return frame[frame.date >= HISTORY_FROM].reset_index(drop=True)


@st.cache_data(max_entries=54)
def store_schedule(store):
    """Lịch khuyến mãi và lịch lễ 16–31/08/2017 của một cửa hàng."""
    schedule = pd.read_csv(SCHEDULE, parse_dates=["date"])
    schedule = schedule[schedule.store_nbr == store]
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        holidays = con.execute(
            f"""SELECT date_key AS date, {", ".join(FLAGS)}
            FROM gold.dim_holiday_store_daily
            WHERE store_nbr = ? AND date_key BETWEEN ? AND ?""",
            [store, FIRST_DAY.date(), LAST_DAY.date()],
        ).df()
    holidays["date"] = pd.to_datetime(holidays.date)
    frame = schedule.merge(holidays, on="date", how="left")
    frame[FLAGS] = frame[FLAGS].fillna(0)  # chỉ ngày đặc biệt mới có dòng lịch
    day = frame.date.dt
    return frame.assign(
        year=day.year,
        quarter=day.quarter,
        month=day.month,
        day=day.day,
        day_of_week=day.dayofweek + 1,
        is_weekend=(day.dayofweek >= 5).astype(int),
        is_payday_cycle=((day.day == 15) | day.is_month_end).astype(int),
        sales=np.nan,
        dcoilwtico_ffill=np.nan,
        transactions_day=np.nan,
    )


@st.cache_data(max_entries=54)
def promo_ceiling(store):
    """Số mặt hàng khuyến mãi nhiều nhất trong một ngày, 12 tháng gần nhất."""
    history = store_history(store)
    recent = history[history.date > FIRST_DAY - pd.DateOffset(years=1)]
    return recent.groupby(recent.family.astype(str)).onpromotion.max()


@st.cache_data(max_entries=54)
def last_week_sales(store):
    history = store_history(store)
    recent = history[history.date >= FIRST_DAY - pd.Timedelta(days=7)]
    return recent.groupby(recent.family.astype(str)).sales.sum()


@st.cache_data(max_entries=200)
def store_forecast(store, extra_promo=()):
    """Dự báo từng ngày, từng ngành. `extra_promo` là các cặp (ngành, số mặt hàng thêm)."""
    bundle = load_model()
    history, future = store_history(store), store_schedule(store).copy()
    for column in ("city", "state", "store_type"):
        future[column] = history[column].iloc[0]
    ceiling = promo_ceiling(store)
    promo = future.onpromotion.astype(float)
    for family, extra in extra_promo:
        rows = future.family == family
        promo[rows] = planned_promo(promo[rows], extra, ceiling[family])
    future["onpromotion"] = promo

    columns = [c for c in history.columns if c in future.columns]
    history[FLAGS] = history[FLAGS].fillna(0)
    frame = pd.concat([history[columns], future[columns]], ignore_index=True)
    features = build_base_features(frame, load_config(), "v2")
    features = features[features.date >= FIRST_DAY]
    inputs = features[bundle["feature_columns"]].copy()
    for column in bundle["categorical_features"]:
        inputs[column] = pd.Categorical(
            inputs[column], categories=bundle["categories_map"][column]
        )
    return pd.DataFrame(
        {
            "date": features.date.to_numpy(),
            "family": features.family.astype(str).to_numpy(),
            "onpromotion": features.onpromotion.to_numpy(),
            "p": np.clip(np.expm1(bundle["model"].predict(inputs)), 0, None),
        }
    )
