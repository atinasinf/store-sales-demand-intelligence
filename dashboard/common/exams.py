"""Lịch và điểm của các đợt thi thử, đọc từ config và file kết quả."""

import json
from pathlib import Path
from statistics import mean

import pandas as pd
import streamlit as st
import yaml

from . import forecast

CONFIG = Path("config/config.yaml")
TUNING = "tuning/lightgbm_best_params.json"


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def rounds():
    """5 đợt thi thử và lần kiểm thử cuối: học tới ngày nào, thi những ngày nào."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rows = [
        {
            "key": fold["fold_name"],
            "name": f"Đợt {i}",
            "learn_until": fold["inner_val_end"],
            "start": fold["outer_val_start"],
            "end": fold["outer_val_end"],
        }
        for i, fold in enumerate(config["v41"]["cv"]["folds"], 1)
    ]
    final = config["splits"]["local_test"]
    rows.append(
        {
            "key": "local_test",
            "name": "Kiểm thử",
            "learn_until": final["train_end"],
            "start": final["test_start"],
            "end": final["test_end"],
        }
    )
    frame = pd.DataFrame(rows)
    for column in ("learn_until", "start", "end"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def scores(metrics):
    """RMSLE từng đợt: {cách dự báo: {đợt: điểm}}. LightGBM lấy trung bình 3 lần chạy."""
    found = {"lightgbm": {}, "seasonal_naive": {}}
    runs = _read_json(Path(forecast.ARTIFACTS) / TUNING).get("per_seed", {})
    runs = list(runs.get("x_base", {}).values())
    if runs:
        found["lightgbm"] = {
            key: mean(run["per_fold_metrics"][key]["rmsle"] for run in runs)
            for key in runs[0]["per_fold_metrics"]
        }
    models = (metrics or {}).get("models", {})
    if "test_rmsle" in models.get("lightgbm", {}):
        found["lightgbm"]["local_test"] = models["lightgbm"]["test_rmsle"]
    naive = models.get("seasonal_naive", {})
    for key, column in (
        ("fold_1", "val_f1_rmsle"),
        ("fold_2", "val_f2_rmsle"),
        ("local_test", "test_rmsle"),
    ):
        if column in naive:
            found["seasonal_naive"][key] = naive[column]
    return found


@st.cache_data
def daily_forecast(path, _modified):
    """Tổng dự báo và bán thật mỗi ngày của 16 ngày kiểm thử, mọi cửa hàng và ngành."""
    frame = pd.read_parquet(path)
    frame = frame[frame.split_name == "local_test"]
    daily = frame.groupby("date")[["y_true", "y_pred"]].sum().sort_index()
    daily.index = pd.to_datetime(daily.index)
    return daily
