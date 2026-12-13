import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ARTIFACTS = Path("data/artifacts")
CONFIG = Path("config/config.yaml")
CORE_FAMILIES_PATH = Path("config/core_families.json")


def split_windows():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    windows = {}
    for name in ("local_test", "fold_2", "fold_1"):
        split = config["splits"][name]
        prefix = "test" if name == "local_test" else "val"
        windows[name] = (split[prefix + "_start"], split[prefix + "_end"])
    return windows


MODEL_KEYS = ("seasonal_naive", "ridge", "lightgbm", "catboost")
MODEL_METRIC_COLS = (
    "val_f1_rmsle",
    "val_f2_rmsle",
    "val_mean_rmsle",
    "test_rmsle",
    "test_mae",
    "fit_seconds",
)
REQUIRED_QUANTILE_COLS = (
    "split_name",
    "date",
    "store_nbr",
    "family",
    "y_true",
    "p10",
    "p50",
    "p90",
)


def load_core_families(path: Path = CORE_FAMILIES_PATH) -> list[str]:
    """Load Top 10 Core Families from config/core_families.json if present."""
    families = json.loads(path.read_text(encoding="utf8"))["core_families"]
    if (
        not isinstance(families, list)
        or len(set(families)) != 10
        or len(families) != 10
    ):
        raise ValueError("core_families.json cần đúng 10 ngành riêng biệt.")
    return families


def validate_metrics_schema(metrics: dict[str, object]) -> None:
    """Enforce Section 2.4 JSON contract on metrics.json."""
    if not isinstance(metrics, dict) or metrics.get("champion_model") not in MODEL_KEYS:
        raise ValueError("metrics.json thiếu hoặc sai champion_model")
    required_top = ("champion_model", "models", "ablation_multiseed", "quantile")
    for key in required_top:
        if key not in metrics:
            raise ValueError(f"metrics.json thiếu khóa bắt buộc: '{key}'")

    def check_numbers(group, fields, label):
        if not isinstance(group, dict):
            raise TypeError(f"metrics.json sai cấu trúc {label}")
        for key in fields:
            value = group.get(key)
            if type(value) not in (float, int) or not np.isfinite(value) or value < 0:
                raise ValueError(f"metrics.json thiếu hoặc sai {label}.{key}")

    models = metrics["models"]
    if not isinstance(models, dict):
        raise TypeError("metrics.json['models'] phải là dictionary.")
    for model_name in MODEL_KEYS:
        if model_name not in models:
            raise ValueError(f"metrics.json['models'] thiếu mô hình '{model_name}'")
        check_numbers(models[model_name], MODEL_METRIC_COLS, model_name)
    ablation = metrics["ablation_multiseed"]
    check_numbers(
        ablation,
        ("base_mean", "base_std", "full_mean", "full_std"),
        "ablation_multiseed",
    )
    seeds = ablation.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(i) != int for i in seeds):
        raise ValueError("metrics.json sai ablation_multiseed.seeds")
    quantile = metrics["quantile"]
    check_numbers(
        quantile,
        ("pinball_p10", "pinball_p50", "pinball_p90", "empirical_coverage_pct"),
        "quantile",
    )
    if quantile["empirical_coverage_pct"] > 100:
        raise ValueError("metrics.json sai empirical_coverage_pct")


def _compute_pinball_loss(
    y_true: np.ndarray, y_pred: np.ndarray, alpha: float
) -> float:
    """Compute pinball loss cleanly for a given quantile level."""
    if len(y_true) == 0:
        return 0.0
    diff = y_true - y_pred
    loss = np.maximum(alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def compute_error_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute RMSLE, MAE, mean safety stock, and coverage safely (denom > 0)."""
    n_rows = len(df)
    if n_rows == 0:
        return {
            "rmsle": 0.0,
            "mae": 0.0,
            "mean_safety_stock": 0.0,
            "coverage_pct": 0.0,
        }

    y_true = np.maximum(df["y_true"].to_numpy(dtype=float), 0.0)
    p10 = np.maximum(df["p10"].to_numpy(dtype=float), 0.0)
    p50 = np.maximum(df["p50"].to_numpy(dtype=float), 0.0)
    p90 = np.maximum(df["p90"].to_numpy(dtype=float), 0.0)

    rmsle = float(np.sqrt(np.mean((np.log1p(p50) - np.log1p(y_true)) ** 2)))
    mae = float(np.mean(np.abs(p50 - y_true)))
    mean_safety_stock = float(np.mean(np.maximum(p90 - p50, 0.0)))
    in_band = (y_true >= p10) & (y_true <= p90)
    coverage_pct = float(100.0 * np.sum(in_band) / n_rows)

    return {
        "rmsle": rmsle,
        "mae": mae,
        "mean_safety_stock": mean_safety_stock,
        "coverage_pct": coverage_pct,
    }


def generate_mock_artifacts() -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Generate deterministic in-memory mock artifacts matching Section 2.4 Contract."""
    rng = np.random.default_rng(42)
    core_families = load_core_families()
    stores = np.arange(1, 55, dtype=int)

    # Stable per-store and per-family scales for realistic seasonality & clusters
    store_cluster_map = {int(s): int((s - 1) % 4) for s in stores}
    store_scale = {
        int(s): float(
            0.65 + 0.22 * store_cluster_map[int(s)] + rng.uniform(-0.08, 0.12)
        )
        for s in stores
    }
    family_base = {
        fam: float(320.0 * (0.86**idx) + rng.uniform(15.0, 45.0))
        for idx, fam in enumerate(core_families)
    }

    cluster_rows: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []

    for split_name, (start_str, end_str) in split_windows().items():
        dates = pd.date_range(start_str, end_str, freq="D")
        for s in stores:
            cluster_rows.append(
                {
                    "split_name": split_name,
                    "store_nbr": int(s),
                    "ml_cluster_id": store_cluster_map[int(s)],
                }
            )

        # Build Cartesian grid: dates x stores x Top 10 Core Families (16 * 54 * 10 = 8,640 rows/split)
        grid = pd.MultiIndex.from_product(
            [dates, stores, core_families],
            names=["date", "store_nbr", "family"],
        ).to_frame(index=False)
        grid["split_name"] = split_name

        dow = grid["date"].dt.dayofweek.to_numpy()
        weekend_mult = np.where(dow >= 5, 1.28, 1.0)
        dom = grid["date"].dt.day.to_numpy()
        payday_mult = np.where((dom == 15) | (dom >= 28), 1.12, 1.0)

        s_mult = grid["store_nbr"].map(store_scale).to_numpy(dtype=float)
        f_base = grid["family"].map(family_base).to_numpy(dtype=float)

        signal = f_base * s_mult * weekend_mult * payday_mult
        p50 = np.maximum(0.0, signal * rng.uniform(0.95, 1.05, size=len(grid)))
        lower_spread = np.maximum(0.0, p50 * rng.uniform(0.16, 0.28, size=len(grid)))
        upper_spread = np.maximum(0.0, p50 * rng.uniform(0.18, 0.34, size=len(grid)))

        p10 = np.maximum(0.0, p50 - lower_spread)
        p90 = p50 + upper_spread

        # Guarantee 0 <= p10 <= p50 <= p90 strictly
        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)

        y_true = np.maximum(
            0.0,
            p50 + rng.normal(loc=0.0, scale=np.maximum(upper_spread * 0.62, 1.0)),
        )

        grid["y_true"] = np.round(y_true, 2)
        grid["p10"] = np.round(p10, 2)
        grid["p50"] = np.round(p50, 2)
        grid["p90"] = np.round(p90, 2)
        # Re-enforce monotonicity after rounding
        grid["p10"] = np.minimum(grid["p10"], grid["p50"])
        grid["p90"] = np.maximum(grid["p90"], grid["p50"])

        frames.append(grid[list(REQUIRED_QUANTILE_COLS)])

    quantile_df = pd.concat(frames, ignore_index=True)
    clusters_df = pd.DataFrame(cluster_rows)

    local_slice = quantile_df[quantile_df["split_name"] == "local_test"]
    y_arr = local_slice["y_true"].to_numpy(dtype=float)
    p10_arr = local_slice["p10"].to_numpy(dtype=float)
    p50_arr = local_slice["p50"].to_numpy(dtype=float)
    p90_arr = local_slice["p90"].to_numpy(dtype=float)
    cov_pct = (
        float(100.0 * np.mean((y_arr >= p10_arr) & (y_arr <= p90_arr)))
        if len(y_arr) > 0
        else 0.0
    )

    metrics: dict[str, object] = {
        "champion_model": "lightgbm",
        "models": {
            "seasonal_naive": {
                "val_f1_rmsle": 0.6120,
                "val_f2_rmsle": 0.5980,
                "val_mean_rmsle": 0.6050,
                "test_rmsle": 0.6015,
                "test_mae": 71.40,
                "fit_seconds": 0.85,
            },
            "ridge": {
                "val_f1_rmsle": 0.5140,
                "val_f2_rmsle": 0.5060,
                "val_mean_rmsle": 0.5100,
                "test_rmsle": 0.5082,
                "test_mae": 56.15,
                "fit_seconds": 4.20,
            },
            "lightgbm": {
                "val_f1_rmsle": 0.4190,
                "val_f2_rmsle": 0.4110,
                "val_mean_rmsle": 0.4150,
                "test_rmsle": 0.4128,
                "test_mae": 41.90,
                "fit_seconds": 38.60,
            },
            "catboost": {
                "val_f1_rmsle": 0.4270,
                "val_f2_rmsle": 0.4195,
                "val_mean_rmsle": 0.4233,
                "test_rmsle": 0.4210,
                "test_mae": 43.05,
                "fit_seconds": 94.50,
            },
        },
        "ablation_multiseed": {
            "base_mean": 0.4218,
            "base_std": 0.0024,
            "full_mean": 0.4150,
            "full_std": 0.0019,
            "seeds": [42, 100, 2026],
        },
        "quantile": {
            "pinball_p10": round(_compute_pinball_loss(y_arr, p10_arr, 0.10), 4),
            "pinball_p50": round(_compute_pinball_loss(y_arr, p50_arr, 0.50), 4),
            "pinball_p90": round(_compute_pinball_loss(y_arr, p90_arr, 0.90), 4),
            "empirical_coverage_pct": round(cov_pct, 2),
        },
    }

    validate_metrics_schema(metrics)

    return metrics, quantile_df, clusters_df


KEYS = ["split_name", "date", "store_nbr", "family"]


def validate_predictions(frame, name, quantiles=False):
    values = ["y_true", "p10", "p50", "p90"] if quantiles else ["y_true", "y_pred"]
    missing = set(KEYS + values).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} thiếu cột {', '.join(sorted(missing))}")
    if frame.empty or frame[KEYS + values].isna().any().any():
        raise ValueError(f"{name} trống hoặc thiếu giá trị")
    if (
        not pd.api.types.is_integer_dtype(frame.store_nbr)
        or not frame.store_nbr.between(1, 54).all()
    ):
        raise ValueError(f"{name} sai store_nbr")
    if not frame.family.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError(f"{name} sai family")
    for key in values:
        if (
            frame[key].dtype.kind not in "fiu"
            or not np.isfinite(frame[key]).all()
            or (frame[key] < 0).any()
        ):
            raise ValueError(f"{name} sai {key}")
    if quantiles:
        if not frame.p50.between(frame.p10, frame.p90).all():
            raise ValueError(f"{name} cần P10 ≤ P50 ≤ P90")
        if not frame.family.isin(load_core_families()).all():
            raise ValueError(f"{name} có ngành ngoài danh sách cốt lõi")
    frame["date"] = pd.to_datetime(frame.date, errors="coerce")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{name} trùng khóa ngày, cửa hàng, ngành và tập đánh giá")
    windows = split_windows()
    if not frame.split_name.isin(windows).all():
        raise ValueError(f"{name} sai split_name")
    for split, rows in frame.groupby("split_name"):
        dates = pd.date_range(*windows[split])
        sizes = rows.groupby(["store_nbr", "family"], observed=True).size()
        if not rows.date.isin(dates).all() or not sizes.eq(len(dates)).all():
            raise ValueError(f"{name} sai cửa sổ 16 ngày của {split}")


def load_ml_artifacts(root=None):
    root = root or ARTIFACTS
    required = [
        root / "metrics.json",
        root / "quantile_predictions.parquet",
        *(root / "predictions" / f"{model}.parquet" for model in MODEL_KEYS),
    ]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing and len(missing) != len(required):
        raise ValueError("Thiếu tệp kết quả ML · " + ", ".join(missing))
    clusters = root / "store_clusters_per_fold.parquet"
    paths = [*required, clusters, CONFIG, CORE_FAMILIES_PATH]
    version = tuple(
        (p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None for p in paths
    )
    return read_artifacts(root, version, bool(missing))


@st.cache_data(ttl=3600, max_entries=3)
def read_artifacts(root, version, mock):
    if mock:
        metrics, frame, clusters = generate_mock_artifacts()
    else:
        try:
            metrics = json.loads((root / "metrics.json").read_text(encoding="utf8"))
        except json.JSONDecodeError as exc:
            raise ValueError("metrics.json sai định dạng JSON") from exc
        validate_metrics_schema(metrics)
        frame = read_parquet(root / "quantile_predictions.parquet")
        cluster_path = root / "store_clusters_per_fold.parquet"
        clusters = read_parquet(cluster_path) if cluster_path.exists() else None
    validate_predictions(frame, "quantile_predictions.parquet", quantiles=True)
    if not mock:
        actual = frame.set_index(KEYS).y_true
        for model in MODEL_KEYS:
            path = root / "predictions" / f"{model}.parquet"
            predictions = read_parquet(path)
            validate_predictions(predictions, path.name)
            matched = predictions.set_index(KEYS).y_true.reindex(actual.index)
            if not np.allclose(matched, actual):
                raise ValueError(
                    f"{path.name} thiếu khóa hoặc lệch y_true so với dự báo phân vị"
                )
    if "ml_cluster_id" not in frame:
        if clusters is None:
            frame["ml_cluster_id"] = "Chưa phân cụm"
        else:
            keys = ["store_nbr"]
            if "split_name" in clusters:
                keys.append("split_name")
            cols = [*keys, "ml_cluster_id"]
            if not set(cols).issubset(clusters) or clusters.duplicated(keys).any():
                raise ValueError(
                    "store_clusters_per_fold.parquet thiếu cột hoặc trùng khóa"
                )
            frame = frame.merge(
                clusters[cols], on=keys, how="left", validate="many_to_one"
            )
    frame["ml_cluster_id"] = frame.ml_cluster_id.astype("string").fillna(
        "Chưa phân cụm"
    )
    return metrics, frame, mock


def read_parquet(path):
    try:
        return pd.read_parquet(path)
    except (ValueError, OSError) as exc:
        raise ValueError(f"Không đọc được {path.name} · {exc}") from exc
