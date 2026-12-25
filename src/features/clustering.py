"""DS-03: Unsupervised Learning — Per-Fold K-Means Store Profiling.

Owner: TV3 | Reviewer: TV1 / TV2
Rules:
  - Fit StandardScaler and K-Means strictly on each fold's Train split (`date <= train_end`)
    so zero validation/test information leaks into `ml_cluster_id`.
  - Filter `is_missing_day == False` and keep active store-days (`daily_sales > 0`) when
    profiling store behavior so newly opened stores (e.g., Store 52) are not distorted by
    pre-opening zero-sales days.
  - Enforce `min_cluster_size >= 4` and verify stability against Ward Hierarchical Clustering.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "artifacts" / "store_clusters_per_fold.parquet"
DEFAULT_TUNING_PATH = REPO_ROOT / "data" / "artifacts" / "tuning" / "kmeans_best_params.json"
DEFAULT_FIGURE_PATH = REPO_ROOT / "docs" / "figures" / "ds03_kmeans_elbow_silhouette.png"

EVAL_SPLITS: tuple[str, ...] = ("fold_1", "fold_2", "local_test")
PROFILE_FEATURES: list[str] = [
    "avg_daily_sales",
    "cv_sales",
    "weekend_share",
    "promo_lift",
]
READ_COLUMNS: list[str] = [
    "date",
    "store_nbr",
    "sales",
    "onpromotion",
    "is_missing_day",
    "is_weekend",
]


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load project YAML configuration using UTF-8 encoding."""
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_store_profiles(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 4 clean store behavioral features strictly from a fold's Train rows."""
    required = {"date", "store_nbr", "sales", "onpromotion"}
    if not required.issubset(train_df.columns):
        missing = sorted(required.difference(train_df.columns))
        raise KeyError(f"train_df missing required columns: {missing}")
    if train_df.empty:
        raise ValueError("train_df must not be empty")

    all_stores = sorted(int(s) for s in train_df["store_nbr"].dropna().unique())
    work = train_df[
        [
            c
            for c in ("date", "store_nbr", "sales", "onpromotion", "is_missing_day", "is_weekend")
            if c in train_df.columns
        ]
    ].copy()

    if "is_missing_day" in work.columns:
        work = work.loc[~work["is_missing_day"].fillna(False).astype(bool)].copy()

    if "is_weekend" not in work.columns:
        work["is_weekend"] = (pd.to_datetime(work["date"]).dt.dayofweek >= 5).astype(int)

    sales_vals = pd.to_numeric(work["sales"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    promo_vals = pd.to_numeric(work["onpromotion"], errors="coerce").fillna(0).to_numpy(dtype=int)
    is_promo = promo_vals > 0
    is_no_promo = promo_vals == 0

    work["_promo_sales"] = np.where(is_promo, sales_vals, 0.0)
    work["_promo_rows"] = is_promo.astype(np.int64)
    work["_no_promo_sales"] = np.where(is_no_promo, sales_vals, 0.0)
    work["_no_promo_rows"] = is_no_promo.astype(np.int64)

    daily = work.groupby(["store_nbr", "date"], as_index=False).agg(
        daily_sales=("sales", "sum"),
        is_weekend=("is_weekend", "max"),
        promo_sales=("_promo_sales", "sum"),
        promo_rows=("_promo_rows", "sum"),
        no_promo_sales=("_no_promo_sales", "sum"),
        no_promo_rows=("_no_promo_rows", "sum"),
    )

    # Keep active operating days (> 0) so pre-opening zero-sales days do not distort store CV/lift.
    active = daily.loc[daily["daily_sales"] > 0].copy()
    active["_weekend_sales"] = np.where(active["is_weekend"] == 1, active["daily_sales"], 0.0)

    agg_active = active.groupby("store_nbr", as_index=False).agg(
        active_days=("date", "count"),
        avg_daily_sales=("daily_sales", "mean"),
        std_daily_sales=("daily_sales", "std"),
        total_sales=("daily_sales", "sum"),
        weekend_sales=("_weekend_sales", "sum"),
        promo_sales=("promo_sales", "sum"),
        promo_rows=("promo_rows", "sum"),
        no_promo_sales=("no_promo_sales", "sum"),
        no_promo_rows=("no_promo_rows", "sum"),
    )

    profiles = pd.DataFrame({"store_nbr": all_stores}).merge(
        agg_active, on="store_nbr", how="left"
    )
    profiles["avg_daily_sales"] = profiles["avg_daily_sales"].fillna(0.0)
    profiles["std_daily_sales"] = profiles["std_daily_sales"].fillna(0.0)
    profiles["total_sales"] = profiles["total_sales"].fillna(0.0)
    profiles["weekend_sales"] = profiles["weekend_sales"].fillna(0.0)

    profiles["cv_sales"] = np.where(
        profiles["avg_daily_sales"] > 0,
        profiles["std_daily_sales"] / profiles["avg_daily_sales"],
        0.0,
    )
    profiles["weekend_share"] = np.where(
        profiles["total_sales"] > 0,
        profiles["weekend_sales"] / profiles["total_sales"],
        0.0,
    )

    avg_promo = np.where(
        profiles["promo_rows"].fillna(0) > 0,
        profiles["promo_sales"].fillna(0.0) / profiles["promo_rows"].fillna(1),
        np.nan,
    )
    avg_no_promo = np.where(
        profiles["no_promo_rows"].fillna(0) > 0,
        profiles["no_promo_sales"].fillna(0.0) / profiles["no_promo_rows"].fillna(1),
        np.nan,
    )
    profiles["promo_lift"] = np.where(
        (avg_no_promo > 0) & np.isfinite(avg_promo),
        avg_promo / avg_no_promo,
        1.0,
    )

    result = profiles[["store_nbr", *PROFILE_FEATURES]].sort_values("store_nbr").reset_index(drop=True)
    assert len(result) == len(all_stores), "Store count mismatch after profiling!"
    assert not result[PROFILE_FEATURES].isna().any().any(), "NaN found in store profile features!"
    assert np.all(np.isfinite(result[PROFILE_FEATURES].to_numpy(dtype=float))), (
        "Non-finite values found in store profile features!"
    )
    return result


def fit_fold_clusters(
    train_df: pd.DataFrame,
    k_candidates: Sequence[int] = (3, 4, 5, 6),
    n_init: int = 20,
    min_cluster_size: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit StandardScaler + K-Means on Train profiles and validate stability with Ward."""
    profiles = build_store_profiles(train_df)
    assert len(profiles) == 54, f"Expected 54 stores in Train profile, got {len(profiles)}"

    # Fit StandardScaler, K-Means, and Ward strictly on active stores (>0 sales) so
    # pre-opening inactive stores (e.g., Store 52 at cv_season) do not distort centroids
    # or create singleton clusters; assign inactive stores to lowest-sales cluster 0.
    active_mask = profiles["avg_daily_sales"] > 0.0
    inactive_stores = [int(s) for s in profiles.loc[~active_mask, "store_nbr"].tolist()]
    active_profiles = profiles.loc[active_mask].copy().reset_index(drop=True)
    if len(active_profiles) < min_cluster_size:
        raise ValueError(
            f"Only {len(active_profiles)} active stores available (< min_cluster_size={min_cluster_size})"
        )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(active_profiles[PROFILE_FEATURES].to_numpy(dtype=float))

    candidate_rows: list[dict[str, Any]] = []
    models_by_k: dict[int, np.ndarray] = {}

    for k in [int(val) for val in k_candidates]:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = km.fit_predict(x_scaled)
        sil = float(silhouette_score(x_scaled, labels))
        counts = pd.Series(labels).value_counts()
        min_sz = int(counts.min())
        max_sz = int(counts.max())
        is_valid = min_sz >= min_cluster_size

        models_by_k[k] = labels
        candidate_rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": sil,
                "min_cluster_size": min_sz,
                "max_cluster_size": max_sz,
                "is_valid": is_valid,
            }
        )

    eval_df = pd.DataFrame(candidate_rows)
    valid_df = eval_df.loc[eval_df["is_valid"]]
    if valid_df.empty:
        raise ValueError(
            f"No candidate K in {list(k_candidates)} satisfies min_cluster_size >= {min_cluster_size}"
        )

    best_idx = valid_df["silhouette"].idxmax()
    best_row = eval_df.loc[best_idx]
    best_k = int(best_row["k"])
    best_sil = float(best_row["silhouette"])
    raw_labels = models_by_k[best_k]

    # Sort cluster IDs 0..K-1 by ascending cluster mean avg_daily_sales for cross-fold interpretability.
    active_profiles["_raw_cluster"] = raw_labels
    order = (
        active_profiles.groupby("_raw_cluster")["avg_daily_sales"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    remap = {old_id: new_id for new_id, old_id in enumerate(order)}
    active_profiles["ml_cluster_id"] = active_profiles["_raw_cluster"].map(remap).astype(np.int64)
    active_profiles.drop(columns=["_raw_cluster"], inplace=True)

    ward = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    ward_labels = ward.fit_predict(x_scaled)
    ward_sil = float(silhouette_score(x_scaled, ward_labels))
    ari_vs_ward = float(adjusted_rand_score(active_profiles["ml_cluster_id"], ward_labels))

    active_cluster_map = active_profiles[["store_nbr", "ml_cluster_id"]]
    profiles = profiles.merge(active_cluster_map, on="store_nbr", how="left", validate="one_to_one")
    profiles["ml_cluster_id"] = profiles["ml_cluster_id"].fillna(0).astype(np.int64)

    personas = (
        profiles.groupby("ml_cluster_id", as_index=False)
        .agg(
            n_stores=("store_nbr", "count"),
            avg_daily_sales=("avg_daily_sales", "mean"),
            cv_sales=("cv_sales", "mean"),
            weekend_share=("weekend_share", "mean"),
            promo_lift=("promo_lift", "mean"),
        )
        .sort_values("ml_cluster_id")
        .reset_index(drop=True)
    )

    return {
        "profiles": profiles,
        "eval_df": eval_df,
        "best_k": best_k,
        "best_silhouette": best_sil,
        "ward_silhouette": ward_sil,
        "ari_vs_ward": ari_vs_ward,
        "personas": personas,
        "n_active_stores": int(active_mask.sum()),
        "inactive_stores": inactive_stores,
    }


fit_store_clusters = fit_fold_clusters


def fit_store_clusters_for_cutoff(
    df: pd.DataFrame,
    fit_end_date: str | pd.Timestamp,
    k_candidates: Sequence[int] = (3, 4, 5, 6),
    n_init: int = 100,
    min_cluster_size: int = 4,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit StandardScaler and K-Means strictly on rows with `date <= fit_end_date`.

    Contract (ML v4.1 / T018):
      - Prevents internal leakage into `inner_val` and `outer_val`.
      - Returns `(cluster_df, metadata)` where `cluster_df` has exactly
        `['store_nbr', 'ml_cluster_id']` (54 rows, int64, 0 NaNs).
    """
    if df.empty:
        raise ValueError("df must not be empty")
    cutoff = pd.Timestamp(fit_end_date).normalize()
    dates = pd.to_datetime(df["date"]).dt.normalize()
    train_df = df.loc[dates <= cutoff]
    if train_df.empty:
        raise ValueError(f"No rows found on or before fit_end_date={cutoff.date()}")
    max_train_date = pd.to_datetime(train_df["date"]).dt.normalize().max()
    assert max_train_date <= cutoff, (
        f"Leakage detected: max train date {max_train_date.date()} > cutoff {cutoff.date()}"
    )
    n_stores = int(train_df["store_nbr"].dropna().nunique())
    if n_stores != 54:
        raise ValueError(
            f"Expected 54 unique stores on or before {cutoff.date()}, got {n_stores}"
        )

    res = fit_fold_clusters(
        train_df=train_df,
        k_candidates=k_candidates,
        n_init=int(n_init),
        min_cluster_size=int(min_cluster_size),
        seed=int(random_state),
    )
    cluster_df = res["profiles"][["store_nbr", "ml_cluster_id"]].copy()
    cluster_df["store_nbr"] = cluster_df["store_nbr"].astype(np.int64)
    cluster_df["ml_cluster_id"] = cluster_df["ml_cluster_id"].astype(np.int64)
    cluster_df = cluster_df.sort_values("store_nbr").reset_index(drop=True)

    assert len(cluster_df) == 54, f"Expected 54 cluster rows, got {len(cluster_df)}"
    assert int(cluster_df.isna().sum().sum()) == 0, "NaNs detected in cluster_df"

    k_eval = [
        {
            "k": int(row["k"]),
            "inertia": float(row["inertia"]),
            "silhouette": float(row["silhouette"]),
            "min_cluster_size": int(row["min_cluster_size"]),
            "max_cluster_size": int(row["max_cluster_size"]),
            "is_valid": bool(row["is_valid"]),
        }
        for row in res["eval_df"].to_dict(orient="records")
    ]
    metadata: dict[str, Any] = {
        "fit_end_date": cutoff.strftime("%Y-%m-%d"),
        "best_k": int(res["best_k"]),
        "silhouette": float(res["best_silhouette"]),
        "ward_silhouette": float(res["ward_silhouette"]),
        "ward_ari": float(res["ari_vs_ward"]),
        "n_init": int(n_init),
        "min_cluster_size": int(min_cluster_size),
        "random_state": int(random_state),
        "n_active_stores": int(res["n_active_stores"]),
        "inactive_stores": list(res["inactive_stores"]),
        "k_eval": k_eval,
    }
    return cluster_df, metadata


def _describe_persona(row: pd.Series, max_cluster_id: int) -> str:
    """Assign a concise Vietnamese business persona label for terminal reporting."""
    cid = int(row["ml_cluster_id"])
    if cid == max_cluster_id:
        return "Cụm Flagship Doanh số đỉnh & Cuối tuần cao"
    if float(row["promo_lift"]) >= 9.0:
        return "Cụm Nhạy cảm Khuyến mãi mạnh (High Promo-Lift)"
    if float(row["cv_sales"]) >= 0.40:
        return "Cụm Trung bình Biến động cao (High CV & Weekend)"
    return "Cụm Cơ sở Ổn định (Low CV & Ngày thường)"


def plot_elbow_silhouette(
    eval_results: dict[str, pd.DataFrame],
    best_k_map: dict[str, int],
    ari_map: dict[str, float],
    min_cluster_size: int,
    figure_path: Path = DEFAULT_FIGURE_PATH,
) -> None:
    """Plot 2-panel Elbow (Inertia) and Silhouette Score chart and save PNG."""
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    fig.suptitle(
        "DS-03: Lựa chọn Số cụm K-Means Tối ưu (Fit riêng trên Train từng Fold)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    split_styles = {
        "fold_1": {"color": "#7f7f7f", "ls": "--", "lw": 1.4, "alpha": 0.75, "label": "fold_1"},
        "fold_2": {"color": "#17becf", "ls": "-.", "lw": 1.5, "alpha": 0.80, "label": "fold_2"},
        "local_test": {"color": "#1f77b4", "ls": "-", "lw": 2.6, "alpha": 1.0, "label": "local_test"},
    }

    ax_elbow, ax_sil = axes
    for split_name in EVAL_SPLITS:
        edf = eval_results[split_name]
        st_cfg = split_styles[split_name]
        ax_elbow.plot(
            edf["k"],
            edf["inertia"],
            linestyle=st_cfg["ls"],
            linewidth=st_cfg["lw"],
            color=st_cfg["color"],
            alpha=st_cfg["alpha"],
            marker="o",
            markersize=6 if split_name == "local_test" else 4.5,
            label=st_cfg["label"],
        )
        ax_sil.plot(
            edf["k"],
            edf["silhouette"],
            linestyle=st_cfg["ls"],
            linewidth=st_cfg["lw"],
            color=st_cfg["color"],
            alpha=st_cfg["alpha"],
            label=st_cfg["label"],
        )

    lt_df = eval_results["local_test"]
    best_k_lt = best_k_map["local_test"]
    best_lt_row = lt_df.loc[lt_df["k"] == best_k_lt].iloc[0]

    # Annotate Elbow on local_test
    ax_elbow.axvline(best_k_lt, color="#2ca02c", linestyle=":", linewidth=1.4)
    ax_elbow.scatter(
        [best_k_lt],
        [best_lt_row["inertia"]],
        s=150,
        color="#2ca02c",
        edgecolors="black",
        zorder=5,
    )
    ax_elbow.annotate(
        f"K* = {best_k_lt}\nInertia = {best_lt_row['inertia']:.1f}",
        xy=(best_k_lt, best_lt_row["inertia"]),
        xytext=(best_k_lt + 0.25, best_lt_row["inertia"] + 10.0),
        fontsize=9.5,
        fontweight="bold",
        color="#1b6b1b",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
    )
    ax_elbow.set_xticks(lt_df["k"].tolist())
    ax_elbow.set_ylim(50, max(lt_df["inertia"].max(), 125) + 8)
    ax_elbow.grid(True, linestyle="--", alpha=0.35)
    ax_elbow.set_title("Phương pháp Elbow (Inertia theo K)")
    ax_elbow.set_xlabel("Số cụm K")
    ax_elbow.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax_elbow.legend(loc="upper right", frameon=True)

    # Plot validity markers on Silhouette panel for local_test
    valid_pts = lt_df.loc[lt_df["is_valid"]]
    invalid_pts = lt_df.loc[~lt_df["is_valid"]]
    ax_sil.scatter(
        valid_pts["k"],
        valid_pts["silhouette"],
        s=75,
        color="#2ca02c",
        zorder=4,
        label=f"Hợp lệ (min_size >= {min_cluster_size})",
    )
    if not invalid_pts.empty:
        ax_sil.scatter(
            invalid_pts["k"],
            invalid_pts["silhouette"],
            s=95,
            marker="X",
            color="#d62728",
            zorder=5,
            label=f"Loại (min_size < {min_cluster_size})",
        )
        for _, r in invalid_pts.iterrows():
            ax_sil.annotate(
                f"Loại (min_sz={int(r['min_cluster_size'])})",
                xy=(r["k"], r["silhouette"]),
                xytext=(r["k"] - 0.55, r["silhouette"] - 0.018),
                fontsize=8.5,
                color="#b2182b",
                fontweight="bold",
            )

    ax_sil.scatter(
        [best_k_lt],
        [best_lt_row["silhouette"]],
        s=190,
        facecolors="none",
        edgecolors="#ff7f0e",
        linewidth=2.3,
        zorder=6,
    )
    ax_sil.annotate(
        f"Chọn K* = {best_k_lt}\nSil = {best_lt_row['silhouette']:.4f}\nARI vs Ward = {ari_map['local_test']:.3f}",
        xy=(best_k_lt, best_lt_row["silhouette"]),
        xytext=(best_k_lt - 0.88, best_lt_row["silhouette"] + 0.012),
        fontsize=9.2,
        fontweight="bold",
        color="#1b6b1b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f6fff6", ec="#2ca02c", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.3),
    )

    sil_min = min(df["silhouette"].min() for df in eval_results.values())
    sil_max = max(df["silhouette"].max() for df in eval_results.values())
    ax_sil.set_xticks(lt_df["k"].tolist())
    ax_sil.set_ylim(sil_min - 0.03, sil_max + 0.045)
    ax_sil.grid(True, linestyle="--", alpha=0.35)
    ax_sil.set_title("Silhouette Score & Ràng buộc Kích thước Cụm")
    ax_sil.set_xlabel("Số cụm K")
    ax_sil.set_ylabel("Silhouette Score")
    ax_sil.legend(loc="lower left", frameon=True, fontsize=8.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def run_store_clustering(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    figure_path: str | Path = DEFAULT_FIGURE_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run leak-free K-Means profiling per fold and export Parquet + figure artifacts."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    km_cfg = cfg["unsupervised"]["kmeans"]
    k_candidates = [int(k) for k in km_cfg["k_candidates"]]
    n_init = int(km_cfg["n_init"])
    min_cluster_size = int(km_cfg["min_cluster_size"])

    df = pd.read_parquet(dataset_path, columns=READ_COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

    print(
        f"DS-03 Config: k_candidates={k_candidates}, n_init={n_init}, "
        f"min_cluster_size={min_cluster_size}, seed={seed}"
    )

    cluster_frames: list[pd.DataFrame] = []
    eval_results: dict[str, pd.DataFrame] = {}
    best_k_map: dict[str, int] = {}
    ari_map: dict[str, float] = {}
    fold_details: dict[str, dict[str, Any]] = {}

    for split_name in EVAL_SPLITS:
        sp = cfg["splits"][split_name]
        train_start = pd.Timestamp(sp["train_start"])
        train_end = pd.Timestamp(sp["train_end"])

        # Strict anti-leakage filter: ONLY rows in [train_start, train_end].
        train_df = df.loc[(df["date"] >= train_start) & (df["date"] <= train_end)]
        assert not train_df.empty, f"Empty Train slice for '{split_name}'"
        assert train_df["date"].max() <= train_end, f"Leakage beyond train_end in '{split_name}'!"

        res = fit_fold_clusters(
            train_df=train_df,
            k_candidates=k_candidates,
            n_init=n_init,
            min_cluster_size=min_cluster_size,
            seed=seed,
        )
        eval_results[split_name] = res["eval_df"]
        best_k_map[split_name] = res["best_k"]
        ari_map[split_name] = res["ari_vs_ward"]
        fold_details[split_name] = res

        fold_out = res["profiles"][["store_nbr", "ml_cluster_id"]].copy()
        fold_out.insert(0, "split_name", split_name)
        cluster_frames.append(fold_out)

        print(f"\n=== [{split_name}] Train: {sp['train_start']} .. {sp['train_end']} ===")
        print(res["eval_df"].round({"inertia": 2, "silhouette": 4}).to_string(index=False))
        print(
            f"  -> Selected K*={res['best_k']} | K-Means Sil={res['best_silhouette']:.4f} | "
            f"Ward Sil={res['ward_silhouette']:.4f} | ARI(KMeans vs Ward)={res['ari_vs_ward']:.4f}"
        )

    out_df = pd.concat(cluster_frames, ignore_index=True)[
        ["split_name", "store_nbr", "ml_cluster_id"]
    ]
    out_df["split_name"] = out_df["split_name"].astype(str)
    out_df["store_nbr"] = out_df["store_nbr"].astype(np.int64)
    out_df["ml_cluster_id"] = out_df["ml_cluster_id"].astype(np.int64)

    # Final artifact integrity checks
    assert len(out_df) == len(EVAL_SPLITS) * 54, f"Expected 162 rows, got {len(out_df)}"
    assert int(out_df.isna().sum().sum()) == 0, "NULL values found in cluster mapping!"
    assert not out_df.duplicated(subset=["split_name", "store_nbr"]).any(), (
        "Duplicate (split_name, store_nbr) keys found!"
    )
    min_cnt = int(out_df.groupby(["split_name", "ml_cluster_id"])["store_nbr"].count().min())
    assert min_cnt >= min_cluster_size, (
        f"Cluster size {min_cnt} < min_cluster_size={min_cluster_size}"
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    fig_path = Path(figure_path)
    plot_elbow_silhouette(
        eval_results=eval_results,
        best_k_map=best_k_map,
        ari_map=ari_map,
        min_cluster_size=min_cluster_size,
        figure_path=fig_path,
    )

    # Cross-fold consistency check
    f1_lbl = out_df.loc[out_df["split_name"] == "fold_1"].sort_values("store_nbr")["ml_cluster_id"]
    f2_lbl = out_df.loc[out_df["split_name"] == "fold_2"].sort_values("store_nbr")["ml_cluster_id"]
    lt_lbl = out_df.loc[out_df["split_name"] == "local_test"].sort_values("store_nbr")["ml_cluster_id"]
    print(
        f"\nCross-fold Stability ARI: fold_1 vs fold_2 = {adjusted_rand_score(f1_lbl, f2_lbl):.4f} | "
        f"fold_2 vs local_test = {adjusted_rand_score(f2_lbl, lt_lbl):.4f}"
    )

    # Print Store Personas table for local_test (latest Train split)
    personas = fold_details["local_test"]["personas"].copy()
    max_cid = int(personas["ml_cluster_id"].max())
    personas["persona"] = personas.apply(lambda r: _describe_persona(r, max_cid), axis=1)
    print("\n=== Store Personas Table (local_test Train) ===")
    print(
        personas.round(
            {
                "avg_daily_sales": 2,
                "cv_sales": 3,
                "weekend_share": 3,
                "promo_lift": 3,
            }
        ).to_string(index=False)
    )
    print(f"\nSaved cluster mapping: {out_path} ({len(out_df):,} rows)")
    print(f"Saved figure:          {fig_path}")

    return out_df, fold_details


def run_kmeans_stability_v41(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    tuning_path: str | Path = DEFAULT_TUNING_PATH,
    figure_path: str | Path = DEFAULT_FIGURE_PATH,
) -> dict[str, Any]:
    """Run T027 v4.1 K-Means stability check across 5 CV folds + local_test (`n_init=100`)."""
    from src.models.tuning_utils import save_tuning_artifact
    from src.models.validation import get_cv_folds_v41, get_local_test_split

    cfg = load_config(config_path)
    cv_folds = get_cv_folds_v41(cfg)
    lt_split = get_local_test_split(cfg)

    km_v41 = cfg.get("v41", {}).get("unsupervised_v41", {}).get("kmeans", cfg["unsupervised"]["kmeans"])
    k_candidates = [int(k) for k in km_v41["k_candidates"]]
    n_init = int(km_v41.get("n_init", 100))
    min_cluster_size = int(km_v41.get("min_cluster_size", 4))
    seed = int(cfg.get("v41", {}).get("tuning", {}).get("seed", cfg["project"]["random_seed"]))

    df = pd.read_parquet(dataset_path, columns=READ_COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

    print(
        f"T027 K-Means v4.1 Stability: k_candidates={k_candidates}, n_init={n_init}, "
        f"min_cluster_size={min_cluster_size}, seed={seed}"
    )

    cutoffs: list[tuple[str, str]] = [
        (fold["fold_name"], fold["inner_train_end"]) for fold in cv_folds
    ] + [(lt_split["fold_name"], lt_split["train_end"])]

    labels_by_name: dict[str, np.ndarray] = {}
    fold_reports: dict[str, dict[str, Any]] = {}
    eval_results_for_plot: dict[str, pd.DataFrame] = {}
    best_k_plot: dict[str, int] = {}
    ari_plot: dict[str, float] = {}

    for name, fit_end in cutoffs:
        cluster_df, meta = fit_store_clusters_for_cutoff(
            df=df,
            fit_end_date=fit_end,
            k_candidates=k_candidates,
            n_init=n_init,
            min_cluster_size=min_cluster_size,
            random_state=seed,
        )
        labels_by_name[name] = cluster_df["ml_cluster_id"].to_numpy(dtype=np.int64)
        fold_reports[name] = meta
        print(
            f"  [{name:11s}] fit_end={fit_end} | K*={meta['best_k']} | "
            f"Sil={meta['silhouette']:.4f} | Ward Sil={meta['ward_silhouette']:.4f} | "
            f"ARI(KM vs Ward)={meta['ward_ari']:.4f}"
        )
        if name in EVAL_SPLITS:
            eval_results_for_plot[name] = pd.DataFrame(meta["k_eval"])
            best_k_plot[name] = int(meta["best_k"])
            ari_plot[name] = float(meta["ward_ari"])

    cv_names = [fold["fold_name"] for fold in cv_folds]
    cv_sils = [fold_reports[n]["silhouette"] for n in cv_names]
    cv_ward_aris = [fold_reports[n]["ward_ari"] for n in cv_names]
    cv_ks = [fold_reports[n]["best_k"] for n in cv_names]

    # Majority K across CV folds (tie-break using local_test K, then smallest K)
    k_counts = Counter(cv_ks)
    lt_k = int(fold_reports["local_test"]["best_k"])
    max_freq = max(k_counts.values())
    top_ks = [k for k, cnt in k_counts.items() if cnt == max_freq]
    selected_k = lt_k if lt_k in top_ks else min(top_ks)

    # Pairwise cross-fold ARI matrix across all 5 CV folds + consecutive + fold_2 vs local_test
    pairwise_ari: dict[str, float] = {}
    all_names = [*cv_names, "local_test"]
    for i, name_a in enumerate(all_names):
        for name_b in all_names[i + 1 :]:
            score = float(adjusted_rand_score(labels_by_name[name_a], labels_by_name[name_b]))
            pairwise_ari[f"{name_a}_vs_{name_b}"] = round(score, 6)

    consecutive_ari: dict[str, float] = {}
    for name_a, name_b in zip(cv_names, cv_names[1:]):
        consecutive_ari[f"{name_a}_vs_{name_b}"] = pairwise_ari[f"{name_a}_vs_{name_b}"]
    consecutive_ari["fold_2_vs_local_test"] = pairwise_ari["fold_2_vs_local_test"]

    cv_pair_scores = [
        pairwise_ari[f"{a}_vs_{b}"]
        for i, a in enumerate(cv_names)
        for b in cv_names[i + 1 :]
    ]

    plot_elbow_silhouette(
        eval_results=eval_results_for_plot,
        best_k_map=best_k_plot,
        ari_map=ari_plot,
        min_cluster_size=min_cluster_size,
        figure_path=Path(figure_path),
    )

    payload: dict[str, Any] = {
        "model_name": "kmeans",
        "milestone": "m3_tuned",
        "seed": seed,
        "best_params": {
            "k": int(selected_k),
            "n_init": n_init,
            "min_cluster_size": min_cluster_size,
            "k_candidates": k_candidates,
        },
        "best_iterations_per_fold": {},
        "refit_n_estimators": n_init,
        "cv_mean_rmsle": 0.0,
        "cv_std_rmsle": 0.0,
        "param_importances": {},
        "zero_truncation_verified": True,
        "selection_metric": "silhouette_score (min_cluster_size >= 4) + Ward ARI + cross-fold ARI",
        "cv_mean_silhouette": round(float(np.mean(cv_sils)), 6),
        "cv_std_silhouette": round(float(np.std(cv_sils, ddof=0)), 6),
        "cv_mean_ward_ari": round(float(np.mean(cv_ward_aris)), 6),
        "cv_std_ward_ari": round(float(np.std(cv_ward_aris, ddof=0)), 6),
        "cv_mean_cross_fold_ari": round(float(np.mean(cv_pair_scores)), 6),
        "cv_selected_k_by_fold": {n: int(fold_reports[n]["best_k"]) for n in all_names},
        "consecutive_cross_fold_ari": consecutive_ari,
        "pairwise_cross_fold_ari": pairwise_ari,
        "folds": {n: fold_reports[n] for n in cv_names},
        "local_test": fold_reports["local_test"],
        "figure_path": str(Path(figure_path).relative_to(REPO_ROOT))
        if Path(figure_path).resolve().is_relative_to(REPO_ROOT.resolve())
        else str(figure_path),
    }

    save_tuning_artifact(tuning_path, payload)
    print(
        f"\n[T027 Summary] selected_k={selected_k} | "
        f"CV Sil={payload['cv_mean_silhouette']:.4f} ± {payload['cv_std_silhouette']:.4f} | "
        f"CV Ward ARI={payload['cv_mean_ward_ari']:.4f} | "
        f"CV Cross-Fold ARI={payload['cv_mean_cross_fold_ari']:.4f}"
    )
    print(f"Consecutive ARI: {consecutive_ari}")
    print(f"Saved tuning artifact: {tuning_path}")
    print(f"Updated figure:        {figure_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS-03 / T018 / T027 K-Means Store Profiling")
    parser.add_argument(
        "--mode",
        choices=("v4", "v41"),
        default="v4",
        help="Run legacy v4 artifact export ('v4') or T027 v4.1 stability check ('v41').",
    )
    args = parser.parse_args()
    if args.mode == "v41":
        run_kmeans_stability_v41()
    else:
        run_store_clustering()
