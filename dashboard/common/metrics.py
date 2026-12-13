import pandas as pd

from .formatting import number


def safe_lift(value, base):
    if pd.isna(base) or pd.isna(value) or base <= 0:
        return None
    return 100 * (value / base - 1)


def percent(value):
    return "—" if pd.isna(value) else ("+" if value >= 0 else "") + number(value) + "%"
