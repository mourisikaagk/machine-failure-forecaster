"""Page 2: Sensor Analytics."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app_pages.ui_theme import (
    AMBER,
    BLUE,
    CORAL,
    CYAN,
    EMERALD,
    load_csv_cached,
    plotly_layout,
)


def render() -> None:
    st.title("Sensor Analytics & Vibration Diagnostics")
    st.caption("Time-domain and FFT frequency-domain features extracted from genuine NASA IMS 20 kHz snapshots.")

    feat_df = load_csv_cached("data/features/vibration_features.csv")
    ch_df = load_csv_cached("data/features/channel_features.csv")
    if feat_df is None or ch_df is None:
        st.error("Feature datasets missing. Run `python run_ingestion_and_features.py` first.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_exps = st.multiselect(
            "Select Experiments",
            options=sorted(feat_df["experiment_id"].unique()),
            default=sorted(feat_df["experiment_id"].unique()),
        )
    with c2:
        exclude_shutdown = st.checkbox("Exclude near-zero shutdown snapshots", value=True)
    with c3:
        metric_choice = st.selectbox(
            "Primary Trend Indicator",
            [
                "rms_max",
                "kurtosis_max",
                "crest_factor_max",
                "impulse_factor_max",
                "peak_to_peak_max",
                "spectral_energy_max",
                "spectral_centroid_hz_mean",
                "spectral_entropy_mean",
                "band_ratio_3000_6000hz_max",
                "band_ratio_6000_10000hz_max",
            ],
        )

    if not selected_exps:
        st.warning("Select at least one experiment.")
        return

    df = feat_df[feat_df["experiment_id"].isin(selected_exps)].copy()
    if exclude_shutdown and "is_shutdown_like" in df.columns:
        df = df[~df["is_shutdown_like"]]

    color_map = {"1st_test": CYAN, "2nd_test": AMBER, "3rd_test": EMERALD}

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Vibration Trends", "Per-Bearing Channel Comparison", "Distributions", "Frequency-Domain Analysis"]
    )

    with tab1:
        fig_main = px.line(
            df,
            x="elapsed_calendar_hours",
            y=metric_choice,
            color="experiment_id",
            color_discrete_map=color_map,
            labels={"elapsed_calendar_hours": "Elapsed Calendar Hours", metric_choice: metric_choice},
        )
        fig_main.update_layout(**plotly_layout(f"{metric_choice} Over Elapsed Run Time", height=370))
        st.plotly_chart(fig_main, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_r = px.line(df, x="elapsed_calendar_hours", y="rms_max", color="experiment_id", color_discrete_map=color_map)
            fig_r.update_layout(**plotly_layout("RMS Max Trend", height=300))
            st.plotly_chart(fig_r, use_container_width=True)
        with col_b:
            fig_k = px.line(df, x="elapsed_calendar_hours", y="kurtosis_max", color="experiment_id", color_discrete_map=color_map)
            fig_k.update_layout(**plotly_layout("Excess Kurtosis Max Trend (Impulsiveness)", height=300))
            st.plotly_chart(fig_k, use_container_width=True)

    with tab2:
        exp_one = st.selectbox("Inspect Bearing Channels for Experiment", options=selected_exps)
        sub_ch = ch_df[ch_df["experiment_id"] == exp_one].copy()
        if exclude_shutdown and "is_shutdown_like" in feat_df.columns:
            bad_files = set(feat_df.loc[(feat_df["experiment_id"] == exp_one) & (feat_df["is_shutdown_like"]), "filename"])
            sub_ch = sub_ch[~sub_ch["filename"].isin(bad_files)]
        ch_metric = st.selectbox("Channel Metric", ["rms", "kurtosis", "crest_factor", "peak_to_peak", "spectral_energy", "dominant_freq_hz"])
        sub_ch["bearing_tag"] = sub_ch.apply(
            lambda r: f"{r['bearing_label']} ({'FAIL ENDPOINT' if r['is_documented_failed_channel'] else 'OK'})", axis=1
        )
        fig_ch = px.line(sub_ch, x="elapsed_calendar_hours", y=ch_metric, color="bearing_tag")
        fig_ch.update_layout(**plotly_layout(f"{exp_one} — Per-Bearing {ch_metric}", height=390))
        st.plotly_chart(fig_ch, use_container_width=True)

    with tab3:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig_h1 = px.histogram(df, x="rms_max", color="experiment_id", nbins=45, barmode="overlay", opacity=0.65, color_discrete_map=color_map)
            fig_h1.update_layout(**plotly_layout("RMS Max Distribution", height=340))
            st.plotly_chart(fig_h1, use_container_width=True)
        with col_d2:
            fig_h2 = px.histogram(df, x="spectral_entropy_mean", color="experiment_id", nbins=45, barmode="overlay", opacity=0.65, color_discrete_map=color_map)
            fig_h2.update_layout(**plotly_layout("Spectral Entropy Distribution", height=340))
            st.plotly_chart(fig_h2, use_container_width=True)

    with tab4:
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            fig_fc = px.line(df, x="elapsed_calendar_hours", y="spectral_centroid_hz_mean", color="experiment_id", color_discrete_map=color_map)
            fig_fc.update_layout(**plotly_layout("Spectral Centroid (Hz) Trend", height=330))
            st.plotly_chart(fig_fc, use_container_width=True)
        with col_f2:
            fig_fb = px.line(df, x="elapsed_calendar_hours", y="band_ratio_3000_6000hz_max", color="experiment_id", color_discrete_map=color_map)
            fig_fb.update_layout(**plotly_layout("High-Mid Band Energy Ratio (3–6 kHz)", height=330))
            st.plotly_chart(fig_fb, use_container_width=True)

        st.markdown("#### Statistical Summary Table")
        stats_cols = ["rms_max", "kurtosis_max", "crest_factor_max", "peak_to_peak_max", "spectral_energy_max", "spectral_centroid_hz_mean"]
        stats_cols = [c for c in stats_cols if c in df.columns]
        st.dataframe(df.groupby("experiment_id")[stats_cols].describe().round(4), use_container_width=True)
