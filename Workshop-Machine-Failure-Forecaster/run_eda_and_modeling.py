"""End-to-end EDA, Failure Labeling, Modeling, Evaluation, Alerts & Scheduling.

Consumes genuine extracted NASA IMS features from:
  - data/features/vibration_features.csv
  - data/features/channel_features.csv

Generates:
  - Publication-quality EDA & evaluation figures in reports/figures/
  - data/features/labeled_features.csv
  - Trained models & metadata sidecars in models/
  - reports/results/label_distribution.csv
  - reports/results/model_comparison.csv
  - reports/results/detailed_evaluation.json
  - reports/results/per_experiment_predictions.csv
  - reports/results/feature_importance.csv
  - reports/results/permutation_importance.csv
  - reports/results/rf_tuning_history.csv
  - reports/results/alerts_latest.csv
  - reports/results/capacity_tradeoff.csv
  - reports/results/eda_summary.json

Run:
    python run_eda_and_modeling.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.alert_engine import AlertThresholds, generate_alerts_table
from src.anomaly_detection import VibrationAnomalyDetector
from src.baseline_model import UsageAgeBaseline
from src.classification_model import (
    FailureRiskRandomForest,
    select_compact_features,
    tune_random_forest_chronological,
)
from src.config_utils import load_config, resolve_path, setup_logger
from src.data_loader import list_experiment_recordings, load_recording_file
from src.evaluation import compute_classification_metrics, compute_reliability_bins
from src.failure_labeling import create_derived_failure_labels, summarize_label_distribution
from src.inspection_scheduler import analyze_capacity_tradeoff, build_inspection_schedule
from src.model_manager import save_model_artifact

logger = setup_logger("eda_and_modeling")

# Consistent dark-navy / cyan executive chart styling for figures
NAVY_BG = "#0B1628"
PANEL_BG = "#112240"
CYAN = "#22D3EE"
BLUE = "#3B82F6"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
EMERALD = "#10B981"
SLATE = "#94A3B8"
TEXT_COLOR = "#E2E8F0"

plt.rcParams.update(
    {
        "figure.facecolor": NAVY_BG,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": "#274060",
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": TEXT_COLOR,
        "grid.color": "#1E3A5F",
        "grid.alpha": 0.6,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _generate_eda_figures(
    feat_df: pd.DataFrame,
    ch_df: pd.DataFrame,
    cfg: Dict[str, Any],
    figures_dir: Path,
) -> Dict[str, Any]:
    """Generate genuine EDA charts directly from NASA IMS extracted features & waveforms."""
    logger.info("Generating EDA figures in %s ...", figures_dir)
    exp_colors = {"1st_test": CYAN, "2nd_test": AMBER, "3rd_test": EMERALD}
    eda_stats: Dict[str, Any] = {}

    # 1. Dataset recording distribution & timeline overview
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    counts = feat_df.groupby("experiment_id").size().reindex(["1st_test", "2nd_test", "3rd_test"]).dropna()
    bars = axes[0].bar(counts.index, counts.values, color=[exp_colors[k] for k in counts.index], edgecolor="#0B1628", linewidth=1.2)
    axes[0].set_title("Genuine NASA IMS Snapshot Count by Experiment")
    axes[0].set_ylabel("Valid 20,480-sample Recordings")
    axes[0].grid(axis="y", linestyle="--")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 80, f"{int(b.get_height()):,}", ha="center", color=TEXT_COLOR, fontweight="bold")

    # Elapsed active hours vs recording span
    spans = []
    for eid in counts.index:
        g = feat_df[feat_df["experiment_id"] == eid]
        cal_days = (g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 86400.0
        act_days = float(g["elapsed_active_hours"].max()) / 24.0
        spans.append((eid, cal_days, act_days))
        eda_stats[eid] = {
            "recordings": int(len(g)),
            "calendar_days": round(cal_days, 2),
            "active_days": round(act_days, 2),
            "rms_max_median": round(float(g["rms_max"].median()), 4),
            "rms_max_p95": round(float(g["rms_max"].quantile(0.95)), 4),
            "rms_max_peak": round(float(g["rms_max"].max()), 4),
            "kurtosis_max_median": round(float(g["kurtosis_max"].median()), 4),
            "kurtosis_max_peak": round(float(g["kurtosis_max"].max()), 4),
            "shutdown_near_zero": int(g["is_shutdown_like"].sum()) if "is_shutdown_like" in g.columns else 0,
        }
    x = np.arange(len(spans))
    w = 0.36
    axes[1].bar(x - w / 2, [s[1] for s in spans], w, label="Calendar Span (days)", color=BLUE)
    axes[1].bar(x + w / 2, [s[2] for s in spans], w, label="Active Recording Days", color=CYAN)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s[0] for s in spans])
    axes[1].set_title("Calendar Span vs Active Recording Duration")
    axes[1].set_ylabel("Days")
    axes[1].legend(facecolor=NAVY_BG, edgecolor="#274060")
    axes[1].grid(axis="y", linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "01_dataset_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. RMS degradation trends (all 3 experiments, excluding shutdown zeros for visual clarity)
    active_df = feat_df[~feat_df["is_shutdown_like"]] if "is_shutdown_like" in feat_df.columns else feat_df
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=False)
    for ax, eid in zip(axes, ["1st_test", "2nd_test", "3rd_test"]):
        g = active_df[active_df["experiment_id"] == eid].sort_values("timestamp")
        ax.plot(g["elapsed_calendar_hours"], g["rms_max"], color=exp_colors[eid], linewidth=1.0, alpha=0.85, label="Max RMS across channels")
        ax.plot(g["elapsed_calendar_hours"], g["rms_mean"], color=SLATE, linewidth=0.9, alpha=0.75, label="Mean RMS across channels")
        outcome = cfg["dataset"]["experiments"][eid]["documented_outcome"]
        ax.set_title(f"{eid} — Vibration RMS Trend ({outcome})", fontsize=10.5)
        ax.set_ylabel("RMS Amplitude")
        ax.grid(True, linestyle="--")
        ax.legend(loc="upper left", facecolor=NAVY_BG, edgecolor="#274060", fontsize=8.5)
    axes[-1].set_xlabel("Elapsed Calendar Hours from Experiment Start")
    plt.tight_layout()
    fig.savefig(figures_dir / "02_rms_degradation_trends.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Kurtosis & Crest Factor trends (impulsiveness indicators)
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 9))
    for i, eid in enumerate(["1st_test", "2nd_test", "3rd_test"]):
        g = active_df[active_df["experiment_id"] == eid].sort_values("timestamp")
        axes[i, 0].plot(g["elapsed_calendar_hours"], g["kurtosis_max"], color=exp_colors[eid], linewidth=0.9)
        axes[i, 0].set_title(f"{eid} — Max Excess Kurtosis")
        axes[i, 0].set_ylabel("Kurtosis")
        axes[i, 0].grid(True, linestyle="--")

        axes[i, 1].plot(g["elapsed_calendar_hours"], g["crest_factor_max"], color=CORAL, linewidth=0.9)
        axes[i, 1].set_title(f"{eid} — Max Crest Factor")
        axes[i, 1].set_ylabel("Crest Factor")
        axes[i, 1].grid(True, linestyle="--")
    axes[-1, 0].set_xlabel("Elapsed Calendar Hours")
    axes[-1, 1].set_xlabel("Elapsed Calendar Hours")
    plt.tight_layout()
    fig.savefig(figures_dir / "03_kurtosis_crest_trends.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Channel comparison (failed vs healthy bearings RMS across each run)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    for ax, eid in zip(axes, ["1st_test", "2nd_test", "3rd_test"]):
        g = ch_df[ch_df["experiment_id"] == eid]
        # Exclude shutdown zero files if timestamp matches
        if "is_shutdown_like" in feat_df.columns:
            bad_ts = set(feat_df.loc[(feat_df["experiment_id"] == eid) & (feat_df["is_shutdown_like"]), "filename"])
            g = g[~g["filename"].isin(bad_ts)]
        for bearing, bgrp in g.groupby("bearing_label"):
            bgrp = bgrp.sort_values("timestamp")
            is_fail = bool(bgrp["is_documented_failed_channel"].iloc[0])
            ax.plot(
                bgrp["elapsed_calendar_hours"],
                bgrp["rms"],
                label=f"{bearing} ({'FAIL' if is_fail else 'OK'})",
                linewidth=1.3 if is_fail else 0.7,
                alpha=0.95 if is_fail else 0.55,
                color=CORAL if is_fail else None,
            )
        ax.set_title(f"{eid} — Per-Bearing RMS")
        ax.set_xlabel("Elapsed Hours")
        ax.set_ylabel("RMS")
        ax.legend(fontsize=7.5, facecolor=NAVY_BG, edgecolor="#274060")
        ax.grid(True, linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "04_channel_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Raw vibration waveform & FFT spectrum (Healthy vs Late-Stage Degradation in 2nd_test B1)
    entries_2 = list_experiment_recordings("2nd_test", cfg)
    early_sig, _ = load_recording_file(entries_2[10].filepath)
    late_sig, _ = load_recording_file(entries_2[-6].filepath)  # just before shutdown zero files
    fs = float(cfg["dataset"]["sampling_rate_hz"])
    t_ms = np.arange(early_sig.shape[0]) / fs * 1000.0
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 6.5))
    axes[0, 0].plot(t_ms[:4000], early_sig[:4000, 0], color=EMERALD, linewidth=0.55)
    axes[0, 0].set_title(f"2nd_test B1 Early Healthy Waveform ({entries_2[10].filename})")
    axes[0, 0].set_ylabel("Accel (g)")
    axes[0, 0].set_xlabel("Time (ms)")
    axes[0, 0].grid(True, linestyle="--")

    axes[0, 1].plot(t_ms[:4000], late_sig[:4000, 0], color=CORAL, linewidth=0.55)
    axes[0, 1].set_title(f"2nd_test B1 Pre-Failure Waveform ({entries_2[-6].filename})")
    axes[0, 1].set_ylabel("Accel (g)")
    axes[0, 1].set_xlabel("Time (ms)")
    axes[0, 1].grid(True, linestyle="--")

    freqs = np.fft.rfftfreq(early_sig.shape[0], d=1.0 / fs)
    fft_e = np.abs(np.fft.rfft((early_sig[:, 0] - early_sig[:, 0].mean()) * np.hanning(len(early_sig)))) / len(early_sig)
    fft_l = np.abs(np.fft.rfft((late_sig[:, 0] - late_sig[:, 0].mean()) * np.hanning(len(late_sig)))) / len(late_sig)
    axes[1, 0].plot(freqs, fft_e, color=EMERALD, linewidth=0.6)
    axes[1, 0].set_title("FFT Spectrum — Early Healthy (2nd_test B1)")
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Magnitude")
    axes[1, 0].set_xlim(0, 10000)
    axes[1, 0].grid(True, linestyle="--")

    axes[1, 1].plot(freqs, fft_l, color=CORAL, linewidth=0.6)
    axes[1, 1].set_title("FFT Spectrum — Pre-Failure (2nd_test B1)")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("Magnitude")
    axes[1, 1].set_xlim(0, 10000)
    axes[1, 1].grid(True, linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "05_waveform_and_fft_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Signal/feature distributions across experiments
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col, title in zip(
        axes,
        ["rms_max", "kurtosis_max", "spectral_entropy_mean"],
        ["RMS Max Distribution", "Kurtosis Max Distribution (Clipped 99th)", "Spectral Entropy Mean Distribution"],
    ):
        for eid in ["1st_test", "2nd_test", "3rd_test"]:
            vals = active_df.loc[active_df["experiment_id"] == eid, col].dropna()
            if col == "kurtosis_max":
                vals = vals.clip(upper=vals.quantile(0.99))
            sns.kdeplot(vals, ax=ax, label=eid, color=exp_colors[eid], fill=True, alpha=0.22, linewidth=1.6)
        ax.set_title(title)
        ax.legend(facecolor=NAVY_BG, edgecolor="#274060")
        ax.grid(True, linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "06_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. Feature correlation heatmap
    corr_cols = [
        "rms_max",
        "std_max",
        "peak_to_peak_max",
        "kurtosis_max",
        "crest_factor_max",
        "impulse_factor_max",
        "shape_factor_max",
        "spectral_energy_max",
        "spectral_centroid_hz_mean",
        "spectral_bandwidth_hz_mean",
        "spectral_entropy_mean",
        "band_ratio_0_1000hz_max",
        "band_ratio_1000_3000hz_max",
        "band_ratio_3000_6000hz_max",
        "band_ratio_6000_10000hz_max",
    ]
    corr_cols = [c for c in corr_cols if c in active_df.columns]
    corr = active_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 8.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot_kws={"size": 7.5},
        cbar_kws={"label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Vibration Feature Correlation Heatmap (Genuine NASA IMS Recordings)")
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(figures_dir / "07_feature_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return eda_stats


def _generate_model_figures(
    pred_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    feat_imp_df: pd.DataFrame,
    perm_imp_df: pd.DataFrame,
    cm_dict: Dict[str, List[List[int]]],
    reliability_bins: List[Dict[str, float]],
    tradeoff_df: pd.DataFrame,
    figures_dir: Path,
    horizon_h: int,
) -> None:
    """Save evaluation, explainability, calibration, and scheduler trade-off figures."""
    # 8. Model Comparison Bar Chart (LOEO, default horizon)
    loeo_sub = comp_df[(comp_df["validation"] == "LOEO") & (comp_df["horizon_hours"] == horizon_h)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    metrics_plot = ["precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    x = np.arange(len(metrics_plot))
    w = 0.25
    colors = [SLATE, CYAN, AMBER]
    for i, (_, row) in enumerate(loeo_sub.iterrows()):
        vals = [float(row[m]) if pd.notna(row[m]) else 0.0 for m in metrics_plot]
        axes[0].bar(x + (i - 1) * w, vals, w, label=row["model"], color=colors[i % len(colors)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title(f"LOEO Model Comparison ({horizon_h}h Horizon)")
    axes[0].legend(facecolor=NAVY_BG, edgecolor="#274060")
    axes[0].grid(axis="y", linestyle="--")

    # False alarms/day (episodes) vs Event recall
    models_lbl = loeo_sub["model"].tolist()
    fa_ep = [float(v) if pd.notna(v) else 0.0 for v in loeo_sub["false_alarms_per_day_episodes"]]
    ev_rec = [float(v) * 100.0 if pd.notna(v) else 0.0 for v in loeo_sub["event_recall"]]
    ax2 = axes[1]
    b1 = ax2.bar(np.arange(len(models_lbl)) - 0.18, ev_rec, 0.35, color=EMERALD, label="Event Recall (%)")
    ax2.set_ylabel("Event Recall (%)", color=EMERALD)
    ax2.set_ylim(0, 115)
    ax2.set_xticks(np.arange(len(models_lbl)))
    ax2.set_xticklabels(models_lbl, rotation=10)
    ax2_r = ax2.twinx()
    ax2_r.bar(np.arange(len(models_lbl)) + 0.18, fa_ep, 0.35, color=CORAL, label="False Alarms / Day (episodes)")
    ax2_r.set_ylabel("False Alarm Episodes / Day", color=CORAL)
    ax2.set_title(f"Event Recall vs False Alarm Burden ({horizon_h}h Horizon)")
    ax2.grid(axis="y", linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "08_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 9. Confusion Matrices (LOEO)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (mname, cm) in zip(axes, cm_dict.items()):
        arr = np.array(cm)
        sns.heatmap(
            arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal (0)", "At-Risk (1)"],
            yticklabels=["Normal (0)", "At-Risk (1)"],
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{mname}\n(LOEO, {horizon_h}h)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Derived Actual")
    plt.tight_layout()
    fig.savefig(figures_dir / "09_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 10. Held-out Risk Timeline across all 3 experiments
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), sharex=False)
    for ax, eid in zip(axes, ["1st_test", "2nd_test", "3rd_test"]):
        g = pred_df[pred_df["experiment_id"] == eid].sort_values("timestamp")
        hrs = g["elapsed_calendar_hours"]
        ax.plot(hrs, g["rf_prob_loeo"], color=CYAN, linewidth=1.2, label="Random Forest (est. risk prob, LOEO)")
        ax.plot(hrs, g["iso_score_loeo"], color=AMBER, linewidth=1.0, alpha=0.85, label="Isolation Forest (anomaly score, LOEO)")
        ax.plot(hrs, g["baseline_score_loeo"], color=SLATE, linewidth=1.0, linestyle="--", label="Usage-Age Baseline (elapsed time)")
        # Shade actual derived at-risk horizon window
        pos = g[g[f"label_at_risk_{horizon_h}h"] == 1]
        if not pos.empty:
            ax.axvspan(pos["elapsed_calendar_hours"].min(), pos["elapsed_calendar_hours"].max(), color=CORAL, alpha=0.22, label=f"Derived {horizon_h}h at-risk window")
        ax.axhline(0.5, color="#64748B", linestyle=":", linewidth=0.9)
        ax.set_ylim(-0.04, 1.05)
        ax.set_ylabel("Score / Risk")
        ax.set_title(f"Held-Out Experiment Forecast: {eid} (Unseen During Training)")
        ax.legend(loc="upper left", fontsize=8, facecolor=NAVY_BG, edgecolor="#274060")
        ax.grid(True, linestyle="--")
    axes[-1].set_xlabel("Elapsed Calendar Hours")
    plt.tight_layout()
    fig.savefig(figures_dir / "10_loeo_risk_timelines.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 11. Feature & Permutation Importance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    top_rf = feat_imp_df.head(14).iloc[::-1]
    axes[0].barh(top_rf["feature"], top_rf["importance"], color=CYAN)
    axes[0].set_title("Random Forest Gini Importance (Top 14 Features)")
    axes[0].set_xlabel("Mean Decrease in Impurity")
    axes[0].grid(axis="x", linestyle="--")

    if not perm_imp_df.empty:
        top_p = perm_imp_df.head(14).iloc[::-1]
        axes[1].barh(top_p["feature"], top_p["importance_mean"], xerr=top_p["importance_std"], color=BLUE, ecolor=SLATE)
        axes[1].set_title("Held-Out Permutation Importance (PR-AUC Drop)")
        axes[1].set_xlabel("Mean PR-AUC Decrease (association, not causation)")
        axes[1].grid(axis="x", linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "11_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 12. Calibration & Capacity Trade-off
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    if reliability_bins:
        mp = [b["mean_predicted_prob"] for b in reliability_bins]
        of = [b["observed_frequency"] for b in reliability_bins]
        axes[0].plot([0, 1], [0, 1], linestyle="--", color=SLATE, label="Perfect Calibration")
        axes[0].plot(mp, of, marker="o", color=CYAN, linewidth=2.0, label="RF LOEO Reliability")
    else:
        axes[0].text(0.5, 0.5, "Insufficient bins", ha="center", va="center")
    axes[0].set_title("Probability Calibration Reliability Curve (RF, LOEO)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed At-Risk Frequency")
    axes[0].legend(facecolor=NAVY_BG, edgecolor="#274060")
    axes[0].grid(True, linestyle="--")

    axes[1].plot(tradeoff_df["available_hours"], tradeoff_df["risk_unscheduled"], marker="o", color=CORAL, linewidth=2.0, label="Unscheduled Risk Sum")
    axes[1].plot(tradeoff_df["available_hours"], tradeoff_df["risk_covered"], marker="s", color=EMERALD, linewidth=2.0, label="Scheduled Risk Covered")
    axes[1].set_title("Technician Capacity vs Missed-Event Trade-Off (AT-03)")
    axes[1].set_xlabel("Available Technician Hours (hypothetical)")
    axes[1].set_ylabel("Cumulative Risk Score")
    axes[1].legend(facecolor=NAVY_BG, edgecolor="#274060")
    axes[1].grid(True, linestyle="--")
    plt.tight_layout()
    fig.savefig(figures_dir / "12_calibration_and_capacity_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    features_csv = resolve_path(cfg["paths"]["features_csv"])
    ch_csv = resolve_path(cfg["paths"]["features_dir"]) / "channel_features.csv"
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    for d in (figures_dir, results_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info("Loading genuine NASA IMS extracted features...")
    feat_df = pd.read_csv(features_csv)
    feat_df["timestamp"] = pd.to_datetime(feat_df["timestamp"])
    ch_df = pd.read_csv(ch_csv)
    ch_df["timestamp"] = pd.to_datetime(ch_df["timestamp"])

    # Phase 3: EDA Figures
    eda_stats = None
    if resolve_path(cfg["paths"]["raw_zip"]).exists():
        eda_stats = _generate_eda_figures(feat_df, ch_df, cfg, figures_dir)
    if eda_stats is not None:
     with (results_dir / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(eda_stats, fh, indent=2)

    # Filter out post-shutdown near-zero recordings before run-to-failure labeling
    # (raw files remain untouched; excluded rows are transparently logged in validation_report.json)
    if "is_shutdown_like" in feat_df.columns:
        n_shutdown = int(feat_df["is_shutdown_like"].sum())
        clean_df = feat_df[~feat_df["is_shutdown_like"]].copy().reset_index(drop=True)
        logger.info("Excluded %d shutdown/near-zero snapshots from pre-failure modeling (kept raw files intact).", n_shutdown)
    else:
        n_shutdown = 0
        clean_df = feat_df.copy()

    # Phase 5: Derived Failure Labeling (1h, 3h, 6h horizons)
    horizons = cfg["labeling"].get("horizons_hours", [1, 3, 6])
    default_h = int(cfg["labeling"].get("default_horizon_hours", 6))
    ep_types = {eid: ec.get("endpoint_type", "run_to_failure") for eid, ec in cfg["dataset"]["experiments"].items()}
    labeled_df = create_derived_failure_labels(clean_df, horizons_hours=horizons, experiment_endpoint_types=ep_types)
    labeled_df.to_csv(resolve_path(cfg["paths"]["labeled_features_csv"]), index=False)

    label_summary = summarize_label_distribution(labeled_df, horizons)
    label_summary.to_csv(results_dir / "label_distribution.csv", index=False)
    logger.info("Derived label distribution:\n%s", label_summary.to_string(index=False))

    # Select strictly leak-free sensor feature columns
    feature_cols = select_compact_features(labeled_df, max_features=24)
    logger.info("Selected %d strictly sensor-derived features: %s", len(feature_cols), feature_cols)

    # Phases 6–9: Leave-One-Experiment-Out (LOEO) evaluation across horizons
    experiments = sorted(labeled_df["experiment_id"].unique())
    comp_rows: List[Dict[str, Any]] = []
    default_pred_frames: List[pd.DataFrame] = []
    cm_default: Dict[str, List[List[int]]] = {}
    detailed_eval: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "default_horizon_hours": default_h,
        "shutdown_rows_excluded_from_labeling": n_shutdown,
        "feature_columns": feature_cols,
        "n_independent_experiments": len(experiments),
        "generalization_limitation": (
            "Only 3 independent run-to-failure experiments are available in NASA IMS. "
            "Leave-One-Experiment-Out metrics estimate cross-run behavior without temporal leakage, "
            "but 3 runs are insufficient for claiming broad fleet-level generalization."
        ),
        "per_horizon": {},
    }

    seed = int(cfg["project"].get("random_seed", 42))

    # Tune RF hyperparameters on default horizon using inner LOEO CV (never touching held-out metrics carelessly)
    default_target = f"label_at_risk_{default_h}h"
    best_rf_params, tuning_history = tune_random_forest_chronological(
        labeled_df, default_target, feature_cols, random_state=seed
    )
    pd.DataFrame(tuning_history).to_csv(results_dir / "rf_tuning_history.csv", index=False)
    logger.info("Best RF params (inner LOEO PR-AUC): %s", best_rf_params)

    perm_frames: List[pd.DataFrame] = []
    for h in horizons:
        h_int = int(h)
        target_col = f"label_at_risk_{h_int}h"
        logger.info("=== Evaluating LOEO for horizon = %dh ===", h_int)

        fold_preds: List[pd.DataFrame] = []
        for test_exp in experiments:
            tr_df = labeled_df[labeled_df["experiment_id"] != test_exp].copy()
            te_df = labeled_df[labeled_df["experiment_id"] == test_exp].copy().reset_index(drop=True)

            # Nested tuning: the held-out run never influences hyperparameters
            fold_params, _ = tune_random_forest_chronological(tr_df, target_col, feature_cols, random_state=seed)

            # Model A: Usage-Age Baseline
            baseline = UsageAgeBaseline(age_column="elapsed_active_hours").fit(tr_df, target_col=target_col)
            base_score = baseline.predict_score(te_df)
            base_pred = baseline.predict(te_df, threshold=0.50)

            # Model B: Random Forest Classifier
            rf = FailureRiskRandomForest(
                feature_columns=feature_cols,
                random_state=seed,
                **fold_params,
            ).fit(tr_df, target_col=target_col)
            rf_prob = rf.predict_proba(te_df)
            rf_pred = rf.predict(te_df, threshold=0.50)

            # Model C: Isolation Forest Anomaly Detector (uses cross-machine causal ratio features
            # when available so nominal baseline differences between 4-ch and 8-ch rigs do not trigger false alarms)
            iso_ratio_cols = [c for c in labeled_df.columns if c.endswith("_ratio_to_early")]
            iso = VibrationAnomalyDetector(
                feature_columns=iso_ratio_cols if len(iso_ratio_cols) >= 3 else feature_cols,
                n_estimators=int(cfg["modeling"]["isolation_forest"]["n_estimators"]),
                contamination=float(cfg["modeling"]["isolation_forest"]["contamination"]),
                healthy_prefix_fraction=float(cfg["modeling"]["isolation_forest"]["healthy_prefix_fraction"]),
                random_state=seed,
            ).fit(tr_df)
            iso_score = iso.anomaly_score_normalized(te_df)
            # Threshold from the test machine's own first 144 recordings (past data only)
            raw = iso.anomaly_score_raw(te_df)
            warm = min(144, len(raw))
            iso_pred = (raw > np.quantile(raw[:warm], 0.995)).astype(int)
            iso_pred[:warm] = 0

            out_te = te_df[["experiment_id", "filename", "timestamp", "elapsed_calendar_hours", "elapsed_active_hours", "rms_max", "kurtosis_max", "crest_factor_max", "spectral_energy_max", "peak_to_peak_max", target_col]].copy()
            out_te["baseline_score_loeo"] = base_score
            out_te["baseline_pred_loeo"] = base_pred
            out_te["rf_prob_loeo"] = rf_prob
            out_te["rf_pred_loeo"] = rf_pred
            out_te["iso_score_loeo"] = iso_score
            out_te["iso_pred_loeo"] = iso_pred
            fold_preds.append(out_te)

            if h_int == default_h:
                p_df = rf.compute_permutation_importance(te_df, target_col=target_col, n_repeats=8)
                if not p_df.empty:
                    p_df["held_out_experiment"] = test_exp
                    perm_frames.append(p_df)

        all_te = pd.concat(fold_preds, ignore_index=True)
        all_te.to_csv(results_dir / f"per_experiment_predictions_{h_int}h.csv", index=False)
        yt = all_te[target_col].astype(int).to_numpy()

        model_specs = [
            ("Usage-Age Baseline", all_te["baseline_score_loeo"].to_numpy(), all_te["baseline_pred_loeo"].to_numpy(), False),
            ("Random Forest", all_te["rf_prob_loeo"].to_numpy(), all_te["rf_pred_loeo"].to_numpy(), True),
            ("Isolation Forest", all_te["iso_score_loeo"].to_numpy(), all_te["iso_pred_loeo"].to_numpy(), False),
        ]

        h_summary: Dict[str, Any] = {}
        for mname, sc, pr, is_prob in model_specs:
            metrics = compute_classification_metrics(all_te, yt, sc, pr, horizon_hours=float(h_int), score_is_probability=is_prob)
            h_summary[mname] = metrics
            comp_rows.append(
                {
                    "validation": "LOEO",
                    "horizon_hours": h_int,
                    "model": mname,
                    "score_is_probability": is_prob,
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "brier_score": metrics["brier_score"],
                    "event_recall": metrics["event_recall"],
                    "detected_events": metrics["detected_events"],
                    "total_events": metrics["total_events"],
                    "false_alarms_per_day_episodes": metrics["false_alarms_per_day_episodes"],
                    "false_alarms_per_day_points": metrics["false_alarms_per_day_points"],
                    "false_alarm_time_pct": metrics["false_alarm_time_pct"],
                    "mean_lead_time_hours": metrics["mean_lead_time_hours"],
                    "tn": metrics["tn"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "tp": metrics["tp"],
                }
            )
            if h_int == default_h:
                cm_default[mname] = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]

        detailed_eval["per_horizon"][f"{h_int}h"] = h_summary
        if h_int == default_h:
            default_pred_frames.append(all_te)

    # Also compute a strictly chronological cross-experiment split (train earlier runs, test strictly future run):
    # 1st_test (Oct-Nov 2003) + 2nd_test (Feb 2004) -> test on 3rd_test (Mar-Apr 2004)
    # Note: within-run 70/30 split contains 0 positive examples in the first 70% of run-to-failure tests,
    # so supervised training requires separate earlier failure runs.
    c_tr = labeled_df[labeled_df["experiment_id"].isin(["1st_test", "2nd_test"])].copy()
    c_te = labeled_df[labeled_df["experiment_id"] == "3rd_test"].copy().reset_index(drop=True)

    c_params, _ = tune_random_forest_chronological(c_tr, default_target, feature_cols, random_state=seed)
    c_rf = FailureRiskRandomForest(feature_columns=feature_cols, random_state=seed, **c_params).fit(c_tr, target_col=default_target)
    c_rf_p = c_rf.predict_proba(c_te)
    c_rf_pred = c_rf.predict(c_te, 0.50)
    c_rf_metrics = compute_classification_metrics(
        c_te, c_te[default_target].astype(int).to_numpy(), c_rf_p, c_rf_pred, horizon_hours=float(default_h), score_is_probability=True
    )
    comp_rows.append(
        {
            "validation": "Chronological_Future_Run",
            "horizon_hours": default_h,
            "model": "Random Forest",
            "score_is_probability": True,
            "accuracy": c_rf_metrics["accuracy"],
            "precision": c_rf_metrics["precision"],
            "recall": c_rf_metrics["recall"],
            "f1_score": c_rf_metrics["f1_score"],
            "roc_auc": c_rf_metrics["roc_auc"],
            "pr_auc": c_rf_metrics["pr_auc"],
            "brier_score": c_rf_metrics["brier_score"],
            "event_recall": c_rf_metrics["event_recall"],
            "detected_events": c_rf_metrics["detected_events"],
            "total_events": c_rf_metrics["total_events"],
            "false_alarms_per_day_episodes": c_rf_metrics["false_alarms_per_day_episodes"],
            "false_alarms_per_day_points": c_rf_metrics["false_alarms_per_day_points"],
            "false_alarm_time_pct": c_rf_metrics["false_alarm_time_pct"],
            "mean_lead_time_hours": c_rf_metrics["mean_lead_time_hours"],
            "tn": c_rf_metrics["tn"],
            "fp": c_rf_metrics["fp"],
            "fn": c_rf_metrics["fn"],
            "tp": c_rf_metrics["tp"],
        }
    )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(results_dir / "model_comparison.csv", index=False)
    logger.info("Model comparison table:\n%s", comp_df.to_string(index=False))

    pred_df = pd.concat(default_pred_frames, ignore_index=True)
    # Attach lead_time_hours from LOEO RF evaluation for traceability
    rf_exp_leads = {
        e["experiment_id"]: e["lead_time_hours"]
        for e in detailed_eval["per_horizon"][f"{default_h}h"]["Random Forest"]["per_experiment"]
    }
    pred_df["lead_time_hours"] = pred_df["experiment_id"].map(rf_exp_leads)
    pred_df.to_csv(results_dir / "per_experiment_predictions.csv", index=False)

    # Reliability calibration curve (RF LOEO, default horizon)
    rel_bins = compute_reliability_bins(pred_df[default_target].astype(int).to_numpy(), pred_df["rf_prob_loeo"].to_numpy(), n_bins=8)
    detailed_eval["calibration_reliability_bins"] = rel_bins
    detailed_eval["chronological_rf_reference"] = c_rf_metrics

    # Fit final deployment models on all 3 complete runs (saved with clear small-N caveat)
    final_base = UsageAgeBaseline(age_column="elapsed_active_hours").fit(labeled_df, target_col=default_target)
    final_rf = FailureRiskRandomForest(feature_columns=feature_cols, random_state=seed, **best_rf_params).fit(labeled_df, target_col=default_target)
    iso_ratio_cols = [c for c in labeled_df.columns if c.endswith("_ratio_to_early")]
    final_iso = VibrationAnomalyDetector(
        feature_columns=iso_ratio_cols if len(iso_ratio_cols) >= 3 else feature_cols,
        n_estimators=int(cfg["modeling"]["isolation_forest"]["n_estimators"]),
        contamination=float(cfg["modeling"]["isolation_forest"]["contamination"]),
        healthy_prefix_fraction=float(cfg["modeling"]["isolation_forest"]["healthy_prefix_fraction"]),
        random_state=seed,
    ).fit(labeled_df)

    save_model_artifact(final_base, "usage_age_baseline", {**final_base.get_metadata(), "horizon_hours": default_h}, models_dir=models_dir)
    save_model_artifact(
        final_rf,
        "random_forest_classifier",
        {
            "model_name": "RandomForestClassifier",
            "horizon_hours": default_h,
            "hyperparameters": best_rf_params,
            "feature_columns": feature_cols,
            "train_class_counts": final_rf.train_class_counts_,
            "n_experiments_trained": len(experiments),
            "caveat": "Trained on 3 NASA IMS run-to-failure experiments only; validate on local machines before deployment.",
        },
        models_dir=models_dir,
    )
    save_model_artifact(final_iso, "isolation_forest_detector", {**final_iso.get_metadata(), "feature_columns": feature_cols}, models_dir=models_dir)

    # Feature & Permutation Importance
    feat_imp_df = final_rf.get_feature_importances()
    feat_imp_df.to_csv(results_dir / "feature_importance.csv", index=False)

    if perm_frames:
        perm_all = pd.concat(perm_frames, ignore_index=True)
        perm_imp_df = (
            perm_all.groupby("feature", as_index=False)
            .agg(importance_mean=("importance_mean", "mean"), importance_std=("importance_std", "mean"))
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )
    else:
        perm_imp_df = pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])
    perm_imp_df.to_csv(results_dir / "permutation_importance.csv", index=False)

    # Phase 11 & 12: Alerts + Inspection Schedule + Capacity Trade-off
    a_cfg = cfg["alerts"]
    thresholds = AlertThresholds(
        normal_max=float(a_cfg["normal_max"]),
        monitor_max=float(a_cfg["monitor_max"]),
        inspection_max=float(a_cfg["inspection_max"]),
    )
    alerts_df = generate_alerts_table(
        pred_df,
        score_col="rf_prob_loeo",
        score_is_probability=True,
        horizon_hours=float(default_h),
        reference_features=["rms_max", "kurtosis_max", "crest_factor_max", "spectral_energy_max", "peak_to_peak_max"],
        thresholds=thresholds,
        has_failure_history=True,
        n_training_failures=len(experiments) - 1,
        latest_only_per_experiment=True,
    )
    alerts_df.to_csv(results_dir / "alerts_latest.csv", index=False)

    # Capacity sensitivity trade-off (AT-03)
    tradeoff_df = analyze_capacity_tradeoff(alerts_df, [0.0, 2.0, 4.0, 6.0, 8.0])
    tradeoff_df.to_csv(results_dir / "capacity_tradeoff.csv", index=False)
    default_sched = build_inspection_schedule(alerts_df, available_technician_hours=float(cfg["scheduler"]["default_technician_hours_per_day"]))
    if not default_sched["scheduled"].empty:
        default_sched["scheduled"].to_csv(results_dir / "inspection_schedule_default.csv", index=False)

    detailed_eval["default_schedule_summary"] = default_sched["summary"]
    with (results_dir / "detailed_evaluation.json").open("w", encoding="utf-8") as fh:
        json.dump(detailed_eval, fh, indent=2)

    # Save model figures
    _generate_model_figures(
        pred_df=pred_df,
        comp_df=comp_df,
        feat_imp_df=feat_imp_df,
        perm_imp_df=perm_imp_df,
        cm_dict=cm_default,
        reliability_bins=rel_bins,
        tradeoff_df=tradeoff_df,
        figures_dir=figures_dir,
        horizon_h=default_h,
    )

    logger.info("ALL EDA, MODELING, EVALUATION, ALERTS & SCHEDULING COMPLETE in %.1fs!", time.time() - t0)


if __name__ == "__main__":
    main()
