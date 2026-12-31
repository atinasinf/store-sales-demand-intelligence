"""Generate presentation-ready comparison charts for Milestones (M0->M3), Tuning,
4-model Benchmark, 3-seed Ablation, and 5-fold Expanding CV Timeline.

Reads strictly from verified JSON/YAML artifacts on disk (zero hardcoded scores) and outputs:
  1. docs/figures/milestone_progression_m0_m3.png
  2. docs/figures/tuning_param_importances.png
  3. docs/figures/tuning_ridge_if_grids.png
  4. docs/figures/model_benchmark_all.png
  5. docs/figures/ablation_base_vs_full_3seed.png
  6. docs/figures/cv_timeline_v41.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.validation import get_cv_folds_v41, get_local_test_split, load_config  # noqa: E402
ARTIFACTS = REPO_ROOT / "data" / "artifacts"
M0_BACKUP = REPO_ROOT / "data" / "artifacts_m0_v4"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_milestone_progression(out_path: Path) -> None:
    """Plot LightGBM & CatBoost progression across M0 -> M1 -> M2 -> M3 (CV 5-fold & local_test)."""
    lgb_m0 = _read_json(M0_BACKUP / "metrics" / "lightgbm.json")
    lgb_m1 = _read_json(ARTIFACTS / "tuning" / "lightgbm_m1_protocol.json")
    lgb_m2 = _read_json(ARTIFACTS / "tuning" / "lightgbm_m2_feature_v2.json")
    lgb_m3 = _read_json(ARTIFACTS / "metrics" / "lightgbm.json")

    cb_m0 = _read_json(M0_BACKUP / "metrics" / "catboost.json")
    cb_m1 = _read_json(ARTIFACTS / "tuning" / "catboost_m1_protocol.json")
    cb_m2 = _read_json(ARTIFACTS / "tuning" / "catboost_m2_feature_v2.json")
    cb_m3 = _read_json(ARTIFACTS / "metrics" / "catboost.json")

    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.suptitle(
        "Tiến bộ mô hình qua các mốc cải tiến (v4 → v4.1: M0 → M1 → M2 → M3)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: CV 5-fold Mean RMSLE (M1 -> M2 -> M3; M0 was 2-fold CV so excluded from this axis)
    cv_labels = ["M1\n(5-fold + Refit)", "M2\n(+ Feature v2)", "M3\n(+ Optuna, 3 seed)"]
    x_cv = np.arange(len(cv_labels))
    lgb_cv = [lgb_m1["cv_mean_rmsle"], lgb_m2["cv_mean_rmsle"], lgb_m3["cv_5fold_mean_rmsle"]]
    cb_cv = [cb_m1["cv_mean_rmsle"], cb_m2["cv_mean_rmsle"], cb_m3["cv_5fold_mean_rmsle"]]

    ax1.plot(x_cv, cb_cv, marker="s", ms=7, lw=2.3, color="#d62728", label="CatBoost")
    ax1.plot(x_cv, lgb_cv, marker="o", ms=7, lw=2.3, color="#1f77b4", label="LightGBM (Champion)")
    for i in range(len(cv_labels)):
        ax1.annotate(f"{cb_cv[i]:.4f}", (x_cv[i], cb_cv[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.8, color="#b71c1c")
        ax1.annotate(f"{lgb_cv[i]:.4f}", (x_cv[i], lgb_cv[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.8, color="#0d47a1")
    ax1.set_xticks(x_cv)
    ax1.set_xticklabels(cv_labels)
    ax1.set_xlim(-0.35, 2.35)
    y_min = min(min(lgb_cv), min(cb_cv)) - 0.004
    y_max = max(max(lgb_cv), max(cb_cv)) + 0.004
    ax1.set_ylim(y_min, y_max)
    ax1.set_ylabel("CV 5-fold Mean RMSLE (càng thấp càng tốt)")
    ax1.set_title("CV 5-fold (M1 → M3; M0 chỉ có 2 fold)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    # Panel 2: Local Test RMSLE (M0 -> M1 -> M2 -> M3, seed 42)
    lt_labels = ["M0\n(v4 gốc)", "M1\n(5-fold)", "M2\n(Feature v2)", "M3\n(Optuna)"]
    x_lt = np.arange(len(lt_labels))
    lgb_lt = [lgb_m0["test_rmsle"], lgb_m1["local_test_rmsle"], lgb_m2["local_test_rmsle"], lgb_m3["test_rmsle"]]
    cb_lt = [cb_m0["test_rmsle"], cb_m1["local_test_rmsle"], cb_m2["local_test_rmsle"], cb_m3["test_rmsle"]]

    ax2.plot(x_lt, cb_lt, marker="s", ms=7, lw=2.3, color="#d62728", label="CatBoost")
    ax2.plot(x_lt, lgb_lt, marker="o", ms=7, lw=2.3, color="#1f77b4", label="LightGBM (Champion)")
    offsets_cb = [(0, 9), (0, 9), (0, 9), (0, 9)]
    offsets_lgb = [(-4, -17), (0, -15), (0, -15), (0, -15)]
    for i in range(len(lt_labels)):
        ax2.annotate(f"{cb_lt[i]:.4f}", (x_lt[i], cb_lt[i]), textcoords="offset points", xytext=offsets_cb[i], ha="center", fontsize=8.8, color="#b71c1c")
        ax2.annotate(
            f"{lgb_lt[i]:.4f}",
            (x_lt[i], lgb_lt[i]),
            textcoords="offset points",
            xytext=offsets_lgb[i],
            ha="center",
            fontsize=8.8,
            color="#0d47a1",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
        )
    ax2.set_xticks(x_lt)
    ax2.set_xticklabels(lt_labels)
    ax2.set_xlim(-0.35, 3.35)
    ax2.set_ylim(min(min(lgb_lt), min(cb_lt)) - 0.009, max(max(lgb_lt), max(cb_lt)) + 0.009)
    ax2.set_ylabel("Local Test RMSLE (seed 42)")
    ax2.set_title("Local Test 31/07–15/08/2017 (M0 → M3)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_param_importances(out_path: Path) -> None:
    """Plot Optuna fANOVA parameter importances for LightGBM T029 vs CatBoost T030."""
    lgb_bp = _read_json(ARTIFACTS / "tuning" / "lightgbm_best_params.json")
    cb_bp = _read_json(ARTIFACTS / "tuning" / "catboost_best_params.json")

    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.suptitle(
        "Mức độ quan trọng của siêu tham số trong Optuna TPE (T029 & T030)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for ax, imp_raw, color, title in (
        (ax1, lgb_bp["param_importances"], "#1f77b4", "LightGBM — T029 (60 trial, study X_full_v2)"),
        (ax2, cb_bp["param_importances"], "#d62728", "CatBoost — T030 (22 trial, dừng plateau)"),
    ):
        items = sorted(imp_raw.items(), key=lambda kv: float(kv[1]), reverse=True)
        labels = [k for k, _ in items][::-1]
        vals = np.array([100.0 * float(v) for _, v in items][::-1])
        y = np.arange(len(labels))
        bars = ax.barh(y, vals, color=color, alpha=0.86, edgecolor="black", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.2)
        ax.set_xlabel("Độ quan trọng tương đối (%)")
        ax.set_title(title)
        ax.set_xlim(0, max(float(vals.max()), 1.0) * 1.20)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for rect in bars:
            w = rect.get_width()
            ax.text(w + float(vals.max()) * 0.018, rect.get_y() + rect.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ridge_and_if_grids(out_path: Path) -> None:
    """Plot Ridge T028 alpha grid search and Isolation Forest T026 sensitivity grid."""
    ridge = _read_json(ARTIFACTS / "tuning" / "ridge_best_params.json")
    iso = _read_json(ARTIFACTS / "tuning" / "isolation_forest_best_params.json")

    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.suptitle(
        "Kết quả dò siêu tham số Ridge (T028) và Isolation Forest (T026)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Ridge log-scale alpha curve
    all_ry: list[float] = []
    for variant, color, label, xyoff, ha_align in (
        ("X_base", "#1f77b4", "X_base v4 (28 cột, chọn)", (-42, -24), "right"),
        ("X_base_v2", "#ff7f0e", "X_base_v2 (40 cột, từ 2014)", (-42, 22), "right"),
    ):
        vc = ridge["variant_comparison"][variant]
        pts = sorted((float(a), float(res["cv_mean_rmsle"])) for a, res in vc["grid_results"].items())
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        all_ry.extend(ys.tolist())
        ax1.plot(xs, ys, marker="o", ms=3.8, lw=2.0, color=color, label=label)
        best_a = float(vc["best_alpha"])
        best_y = float(vc["cv_mean_rmsle"])
        ax1.scatter([best_a], [best_y], s=95, color=color, edgecolor="black", zorder=5)
        ax1.annotate(
            f"α={best_a:,.0f}\n({best_y:.4f})",
            (best_a, best_y),
            textcoords="offset points",
            xytext=xyoff,
            ha=ha_align,
            va="center",
            fontsize=8.1,
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("Hệ số điều chuẩn α (thang log)")
    ax1.set_ylabel("CV 5-fold Mean RMSLE")
    ax1.set_title("Ridge T028: Lưới α mở rộng (28 mốc)")
    ax1.set_ylim(min(all_ry) - 0.0045, max(all_ry) + 0.002)
    ax1.grid(True, which="major", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left")

    # Panel 2: IF T026 sensitivity grid (contamination x max_samples)
    rows = iso["sensitivity_summary"]
    label_offsets = {
        (256, 0.005): -15, (256, 0.01): 9, (256, 0.02): 9, (256, 0.03): -16,
        (512, 0.005): 9, (512, 0.01): -15, (512, 0.02): -15, (512, 0.03): 9,
    }
    for ms, color, marker in ((256, "#1f77b4", "o"), (512, "#d62728", "s")):
        sub = sorted((r for r in rows if int(r["max_samples"]) == ms), key=lambda r: float(r["contamination"]))
        cs = [float(r["contamination"]) for r in sub]
        ys = [float(r["cv_mean_rmsle"]) for r in sub]
        ax2.plot(cs, ys, marker=marker, ms=7, lw=2.2, color=color, label=f"max_samples = {ms}")
        for c, y in zip(cs, ys):
            off_y = label_offsets.get((ms, c), 9)
            ax2.annotate(f"{y:.4f}", (c, y), textcoords="offset points", xytext=(0, off_y), ha="center", fontsize=8.0, color=color)

    bp = iso["best_params"]
    ax2.scatter([bp["contamination"]], [iso["cv_mean_rmsle"]], s=140, facecolors="none", edgecolors="#2ca02c", lw=2.2, zorder=6, label=f"Chọn ({bp['contamination']}, {bp['max_samples']})")
    ax2.set_xticks([0.005, 0.01, 0.02, 0.03])
    ax2.set_xticklabels(["0.005", "0.01", "0.02", "0.03"])
    ax2.set_xlabel("contamination (tỷ lệ ngày bất thường giả định)")
    ax2.set_ylabel("LightGBM CV 5-fold Mean RMSLE")
    ax2.set_title("Isolation Forest T026: 8 cấu hình (n_estimators=500)")
    all_y = [float(r["cv_mean_rmsle"]) for r in rows]
    ax2.set_ylim(min(all_y) - 0.00055, max(all_y) + 0.00055)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.6, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_model_benchmark_all(out_path: Path) -> None:
    """Plot final 4-model benchmark on local_test (Seasonal Naive -> Ridge -> CatBoost -> LightGBM)."""
    sn = _read_json(ARTIFACTS / "metrics" / "seasonal_naive.json")
    ridge = _read_json(ARTIFACTS / "metrics" / "ridge.json")
    cb = _read_json(ARTIFACTS / "metrics" / "catboost.json")
    lgb = _read_json(ARTIFACTS / "metrics" / "lightgbm.json")

    models = [
        ("Seasonal Naive\n(Baseline)", sn["test_rmsle"], sn["test_mae"], "#9e9e9e"),
        ("Ridge M3\n(T028, 28 cột)", ridge["test_rmsle"], ridge["test_mae"], "#ff9800"),
        ("CatBoost M3\n(T030, 40 cột)", cb["test_rmsle"], cb["test_mae"], "#d62728"),
        ("LightGBM M3\n(T029, Champion)", lgb["test_rmsle"], lgb["test_mae"], "#1f77b4"),
    ]
    labels = [m[0] for m in models]
    rmsles = np.array([m[1] for m in models], dtype=float)
    maes = np.array([m[2] for m in models], dtype=float)
    colors = [m[3] for m in models]
    x = np.arange(len(models))
    naive_r = rmsles[0]
    naive_m = maes[0]

    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.suptitle(
        "Xếp hạng tổng thể 4 mô hình trên Local Test (31/07–15/08/2017, 28.512 dòng)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    bars1 = ax1.bar(x, rmsles, color=colors, edgecolor="black", lw=0.7, width=0.58, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("Local Test RMSLE (càng thấp càng tốt)")
    ax1.set_title("RMSLE & % giảm so với Seasonal Naive")
    ax1.set_ylim(0, float(rmsles.max()) * 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for i, rect in enumerate(bars1):
        h = rect.get_height()
        if i == 0:
            txt = f"{h:.4f}\n(Mốc gốc)"
        else:
            gain = 100.0 * (naive_r - h) / naive_r
            txt = f"{h:.4f}\n(−{gain:.1f}%)"
        ax1.text(rect.get_x() + rect.get_width() / 2, h + float(rmsles.max()) * 0.02, txt, ha="center", va="bottom", fontsize=8.8)

    bars2 = ax2.bar(x, maes, color=colors, edgecolor="black", lw=0.7, width=0.58, alpha=0.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("Local Test MAE (đơn vị bán)")
    ax2.set_title("MAE & % giảm so với Seasonal Naive")
    ax2.set_ylim(0, float(maes.max()) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for i, rect in enumerate(bars2):
        h = rect.get_height()
        if i == 0:
            txt = f"{h:.2f}\n(Mốc gốc)"
        else:
            gain = 100.0 * (naive_m - h) / naive_m
            txt = f"{h:.2f}\n(−{gain:.1f}%)"
        ax2.text(rect.get_x() + rect.get_width() / 2, h + float(maes.max()) * 0.02, txt, ha="center", va="bottom", fontsize=8.8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ablation_base_vs_full_3seed(out_path: Path) -> None:
    """Plot 3-seed CV5 ablation comparing X_base_v2 (40) vs X_full_v2 (42) for LightGBM & CatBoost."""
    lgb = _read_json(ARTIFACTS / "tuning" / "lightgbm_best_params.json")
    cb = _read_json(ARTIFACTS / "tuning" / "catboost_best_params.json")

    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))
    fig.suptitle(
        "Ablation 3 seed (42, 100, 2026): X_base_v2 (40 cột) vs X_full_v2 (42 cột) — Nguyên lý Occam's Razor",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    seed_colors = {"42": "#2ca02c", "100": "#ff7f0e", "2026": "#9467bd"}
    panels = [
        (ax1, lgb, "x_base", "x_full", "LightGBM — T029 (chọn X_base_v2)", "#1f77b4"),
        (ax2, cb, "X_base_v2", "X_full_v2", "CatBoost — T030 (chọn X_base_v2)", "#d62728"),
    ]
    for ax, payload, k_base, k_full, title, bar_color in panels:
        fs = payload["feature_set_selection"]
        seeds = [str(s) for s in fs["seeds"]]
        base_vals = np.array([float(payload["per_seed"][k_base][s]["cv_mean_rmsle"]) for s in seeds])
        full_vals = np.array([float(payload["per_seed"][k_full][s]["cv_mean_rmsle"]) for s in seeds])

        means = [float(fs["base_mean"]), float(fs["full_mean"])]
        stds = [float(fs["base_std"]), float(fs["full_std"])]
        x = np.array([0.0, 1.0])

        ax.bar(
            x, means, yerr=stds, capsize=7, width=0.46,
            color=[bar_color, "#b0b0b0"], alpha=0.82, edgecolor="black", lw=0.7,
            error_kw=dict(ecolor="#222222", lw=1.4),
            zorder=2,
        )
        # Overlay individual seed dots
        jitter = [-0.10, 0.0, 0.10]
        for s_idx, s in enumerate(seeds):
            ax.scatter(
                [x[0] + jitter[s_idx], x[1] + jitter[s_idx]],
                [base_vals[s_idx], full_vals[s_idx]],
                color=seed_colors[s], edgecolor="black", lw=0.5, s=48, zorder=4,
                label=f"seed {s}" if ax is ax1 else None,
            )

        all_v = np.concatenate([base_vals, full_vals])
        pad_lo = max(0.0012, (all_v.max() - all_v.min()) * 0.55)
        pad_hi = max(0.0020, (all_v.max() - all_v.min()) * 0.95)
        ax.set_ylim(float(all_v.min()) - pad_lo, float(all_v.max()) + pad_hi)
        ax.set_xticks(x)
        ax.set_xticklabels(["X_base_v2\n(40 cột — ĐƯỢC CHỌN)", "X_full_v2\n(42 cột: +IF & KMeans)"], fontsize=9.2)
        ax.set_ylabel("CV 5-fold Mean RMSLE")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)

        for xi, m, sd in zip(x, means, stds):
            ax.text(
                xi, m + sd + pad_hi * 0.16,
                f"{m:.6f}\n± {sd:.6f}",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
            )

        delta = float(fs["delta_cv5_rmsle"])
        eff_thr = float(fs["effective_threshold"])
        note = (
            f"Δ (base − full) = {delta:+.6f}\n"
            f"Ngưỡng kép = max(0.0005, max std) = {eff_thr:.6f}\n"
            f"→ Không đủ vượt ngưỡng ⇒ giữ X_base_v2"
        )
        ax.text(
            0.5, 0.04, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e1", edgecolor="#ffb300", lw=0.9),
        )

    ax1.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_cv_timeline_v41(out_path: Path) -> None:
    """Plot Gantt timeline for 5-fold Expanding CV (3 roles) + local_test."""
    cfg = load_config(REPO_ROOT / "config" / "config.yaml")
    folds = get_cv_folds_v41(cfg)
    lt = get_local_test_split(cfg)

    rows: list[dict[str, Any]] = []
    for f in folds:
        rows.append(
            {
                "label": f["fold_name"],
                "segments": [
                    (f["train_start"], f["inner_train_end"], "#90caf9", "inner_train (fit IF/KM & model)"),
                    (f["inner_val_start"], f["inner_val_end"], "#ffb74d", "inner_val (32 ngày, ES)"),
                    (f["outer_val_start"], f["outer_val_end"], "#ef5350", "outer_val (16 ngày, chấm điểm)"),
                ],
            }
        )
    rows.append(
        {
            "label": "local_test",
            "segments": [
                (lt["train_start"], lt["train_end"], "#64b5f6", "Train Refit 100%"),
                (lt["test_start"], lt["test_end"], "#66bb6a", "local_test (16 ngày, chấm 1 lần)"),
            ],
        }
    )

    _style()
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Thiết kế 5-Fold Expanding CV ba vai trò & Local Test (v4.1 — 0% rò rỉ dữ liệu tương lai)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    y_pos = np.arange(len(rows))[::-1]
    seen_labels: set[str] = set()

    def _draw(ax: Any, xlim: tuple[str, str], show_dates: bool) -> None:
        x0 = mdates.date2num(pd.Timestamp(xlim[0]))
        x1 = mdates.date2num(pd.Timestamp(xlim[1]))
        for yp, row in zip(y_pos, rows):
            for s_str, e_str, color, lbl in row["segments"]:
                s_num = mdates.date2num(pd.Timestamp(s_str))
                e_num = mdates.date2num(pd.Timestamp(e_str)) + 1.0
                if e_num < x0 or s_num > x1:
                    continue
                draw_lbl = lbl if (ax is ax_full and lbl not in seen_labels) else None
                if draw_lbl:
                    seen_labels.add(lbl)
                ax.barh(
                    yp,
                    e_num - s_num,
                    left=s_num,
                    height=0.56,
                    color=color,
                    edgecolor="black",
                    lw=0.6,
                    label=draw_lbl,
                )
                if show_dates and lbl in ("inner_val (32 ngày, ES)", "outer_val (16 ngày, chấm điểm)", "local_test (16 ngày, chấm 1 lần)"):
                    mid = (max(s_num, x0) + min(e_num, x1)) / 2.0
                    short_txt = "32d" if "32 ngày" in lbl else "16d"
                    ax.text(mid, yp, short_txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=9.6)
        ax.set_xlim(x0, x1)
        ax.xaxis_date()
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    _draw(ax_full, ("2012-12-01", "2017-09-15"), show_dates=False)
    ax_full.xaxis.set_major_locator(mdates.YearLocator())
    ax_full.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_full.set_title("Toàn bộ chuỗi thời gian (2013–2017)")
    ax_full.set_xlabel("Năm")

    _draw(ax_zoom, ("2017-04-15", "2017-08-22"), show_dates=True)
    ax_zoom.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax_zoom.set_title("Phóng to 4 khối gần nhất (04/2017 → 08/2017)")
    ax_zoom.set_xlabel("Ngày (năm 2017)")
    ax_zoom.tick_params(axis="x", rotation=25)

    handles, leg_labels = ax_full.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.09, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        (FIGURES_DIR / "milestone_progression_m0_m3.png", plot_milestone_progression),
        (FIGURES_DIR / "tuning_param_importances.png", plot_param_importances),
        (FIGURES_DIR / "tuning_ridge_if_grids.png", plot_ridge_and_if_grids),
        (FIGURES_DIR / "model_benchmark_all.png", plot_model_benchmark_all),
        (FIGURES_DIR / "ablation_base_vs_full_3seed.png", plot_ablation_base_vs_full_3seed),
        (FIGURES_DIR / "cv_timeline_v41.png", plot_cv_timeline_v41),
    ]
    for path, fn in outputs:
        fn(path)
        print(f"[OK] {path} ({path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
