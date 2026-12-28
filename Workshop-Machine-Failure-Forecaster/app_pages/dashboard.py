"""Page 1: Overview Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app_pages.ui_theme import (
    AMBER,
    BLUE,
    CORAL,
    CYAN,
    EMERALD,
    kpi_card,
    load_csv_cached,
    load_json_cached,
    plotly_layout,
)


def render() -> None:
    st.title("Workshop Machine Failure Forecaster")
    st.caption("Real NASA IMS Bearing Experimental Data • Decision Support Only")

    st.markdown(
        '<div class="banner-box">'
        "<strong>Real-Data Policy Active:</strong> All metrics, charts, and alerts below originate directly from "
        "genuine NASA IMS accelerometer recordings (20 kHz, 20,480 samples/snapshot). Unavailable fields "
        "(temperature, variable load, operating hours, maintenance resets) are explicitly disclosed rather than fabricated."
        "</div>",
        unsafe_allow_html=True,
    )

    val_report = load_json_cached("reports/results/validation_report.json")
    feat_df = load_csv_cached("data/features/vibration_features.csv")
    alerts_df = load_csv_cached("reports/results/alerts_latest.csv")
    comp_df = load_csv_cached("reports/results/model_comparison.csv")

    if val_report is None or feat_df is None:
        st.error("Pipeline outputs not found. Please run `python run_ingestion_and_features.py` and `python run_eda_and_modeling.py`.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Experiments", str(val_report["total_experiments"]), "Independent run-to-failure tests")
    with c2:
        kpi_card(
            "Valid Recordings",
            f"{val_report['total_valid_files']:,}",
            f"of {val_report['total_files']:,} total ASCII files",
            "emerald",
        )
    with c3:
        n_invalid = int(val_report["total_invalid_files"])
        n_shut = int(val_report.get("total_shutdown_near_zero_files", 0))
        kpi_card(
            "Data Quality Status",
            "PASS" if n_invalid == 0 else f"{n_invalid} flagged",
            f"{n_shut} shutdown near-zero flagged",
            "emerald" if n_invalid == 0 else "amber",
        )
    with c4:
        rf_ev = "—"
        if comp_df is not None:
            sub = comp_df[(comp_df["validation"] == "LOEO") & (comp_df["model"] == "Random Forest") & (comp_df["horizon_hours"] == 6)]
            if not sub.empty:
                rf_ev = f"{int(sub.iloc[0]['detected_events'])}/{int(sub.iloc[0]['total_events'])}"
        kpi_card("LOEO Event Recall (6h)", rf_ev, "Held-out Random Forest", "amber")

    st.markdown("### Experiment Condition Summary & Active Alerts")
    col_l, col_r = st.columns([1.35, 1.0])

    with col_l:
        active = feat_df[~feat_df["is_shutdown_like"]] if "is_shutdown_like" in feat_df.columns else feat_df
        fig = px.line(
            active,
            x="elapsed_calendar_hours",
            y="rms_max",
            color="experiment_id",
            color_discrete_map={"1st_test": CYAN, "2nd_test": AMBER, "3rd_test": EMERALD},
            labels={"elapsed_calendar_hours": "Elapsed Calendar Hours", "rms_max": "Max RMS Vibration", "experiment_id": "Experiment"},
        )
        fig.update_layout(**plotly_layout("Real Vibration RMS Degradation Trends (All Experiments)", height=360))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        if alerts_df is not None and not alerts_df.empty:
            for _, row in alerts_df.iterrows():
                lvl = str(row["alert_level"])
                badge_cls = "badge-high" if "High" in lvl else ("badge-warn" if "Inspection" in lvl or "Monitor" in lvl else "badge-ok")
                st.markdown(
                    f"""
                    <div class="kpi-card {'coral' if 'High' in lvl else ('amber' if 'Inspection' in lvl else '')}" style="padding:12px 15px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="color:#F8FAFC; font-size:0.98rem;">{row['experiment_id']}</strong>
                            <span class="badge {badge_cls}">{lvl}</span>
                        </div>
                        <div style="font-size:0.8rem; color:#CBD5E1; margin-top:6px;">
                            <strong>Risk:</strong> {row['risk_display']} • <strong>RMS Max:</strong> {row['rms_max']} • <strong>Kurtosis:</strong> {row['kurtosis_max']}
                        </div>
                        <div style="font-size:0.75rem; color:#94A3B8; margin-top:4px;">
                            Latest: {row['timestamp']} | Confidence: {row['confidence_label']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No alert records available yet.")

    st.markdown("### Condition Indicators Snapshot by Experiment")
    active = feat_df[~feat_df["is_shutdown_like"]] if "is_shutdown_like" in feat_df.columns else feat_df
    summary_tbl = (
        active.groupby("experiment_id", as_index=False)
        .agg(
            recordings=("filename", "count"),
            channels=("n_channels", "max"),
            duration_hours=("elapsed_calendar_hours", "max"),
            rms_median=("rms_max", "median"),
            rms_peak=("rms_max", "max"),
            kurtosis_median=("kurtosis_max", "median"),
            kurtosis_peak=("kurtosis_max", "max"),
            crest_peak=("crest_factor_max", "max"),
        )
    )
    st.dataframe(summary_tbl.round(4), use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="warn-box">'
        "<strong>Model Limitation Notice:</strong> The NASA IMS dataset contains only <strong>3 independent run-to-failure experiments</strong>. "
        "While Leave-One-Experiment-Out evaluation strictly prevents temporal leakage, 3 runs cannot guarantee fleet-wide accuracy. "
        "Use all outputs strictly as human-in-the-loop decision support."
        "</div>",
        unsafe_allow_html=True,
    )
