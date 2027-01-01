"""Sai số của dự báo chính theo từng ngành, tính từ predictions/lightgbm.parquet."""

import numpy as np
import pandas as pd
import streamlit as st

SPLIT = "local_test"


@st.cache_data(ttl=3600, max_entries=3)
def load_test_rows(path, _modified):
    """Các dòng của 16 ngày kiểm thử, kèm độ lệch của từng dòng."""
    frame = pd.read_parquet(path)
    frame = frame[frame.split_name == SPLIT].copy()
    frame["family"] = frame.family.astype(str)
    frame["date"] = pd.to_datetime(frame.date)
    frame["miss"] = (frame.y_pred - frame.y_true).abs()
    frame["log_miss"] = (np.log1p(frame.y_pred) - np.log1p(frame.y_true)) ** 2
    return frame


def by_family(rows):
    """RMSLE, mức lệch trung bình và phần trăm đoán dư (+) hoặc thiếu (-) của mỗi ngành."""
    table = rows.groupby("family").agg(
        log_miss=("log_miss", "mean"),
        mae=("miss", "mean"),
        sold=("y_true", "sum"),
        forecast=("y_pred", "sum"),
    )
    table["rmsle"] = np.sqrt(table.pop("log_miss"))
    table["bias_pct"] = 100 * (table.forecast / table.sold.where(table.sold > 0) - 1)
    return table
