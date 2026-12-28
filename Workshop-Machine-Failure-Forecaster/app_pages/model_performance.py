"""Page 5: Model Performance & Validation Comparison."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_theme import (
    AMBER,
    BLUE,
    CORAL,
    CYAN,
    EMERALD,
    load_csv_cached,
    load_json_cached,
    plotly_layout,
)


def render() -> None:
    st.title("Model Performance & Evaluation")
    st.caption("Leave-One-Experiment-Out (LOEO) time-ordered evaluation — no random row splitting or leakage.")

    comp_df = load_csv_cached("reports/results/model_comparison.csv")
    detailed = load_json_cached("reports/results/detailed_evaluation.json")
    feat_imp = load_csv_cached("reports/results/feature_importance.csv")
    perm_imp = load_csv_cached("reports/results/permutation_importance.csv")
    tuning_df = load_csv_cached("reports/results/rf_tuning_history.csv")

    if comp_df is None or detailed is None:
        st.error("Evaluation outputs missing. Run `python run_eda_and_modeling.py` first.")
        return

    st.markdown(
        f'<div class="warn-box"><strong>Generalization Limitation:</strong> {detailed.get("generalization_limitation", "")}</div>',
        unsafe_allow_html=True,
    )

    horizon_filter = st.selectbox("Select Prediction Horizon (hours)", [1, 3, 6], index=2)
    sub = comp_df[(comp_df["validation"] == "LOEO") & (comp_df["horizon_hours"] == horizon_filter)].copy()

    st.markdown("### Full Model Comparison Table (Genuine NASA IMS Results)")
    display_cols = [
        "validation", "horizon_hours", "model", "accuracy", "precision", "recall", "f1_score",
        "roc_auc", "pr_auc", "brier_score", "event_recall", "detected_events", "total_events",
        "false_alarms_per_day_episodes", "mean_lead_time_hours",
    ]
    display_cols = [c for c in display_cols if c in comp_df.columns]
    st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        melted = sub.melt(id_vars=["model"], value_vars=["precision", "recall", "f1_score", "roc_auc", "pr_auc"], var_name="metric", value_name="score")
        fig = px.bar(melted, x="metric", y="score", color="model", barmode="group", color_discrete_map={"Usage-Age Baseline": "#64748B", "Random Forest": CYAN, "Isolation Forest": AMBER})
        fig.update_layout(**plotly_layout(f"LOEO Metrics Comparison ({horizon_filter}h Horizon)", height=340))
        fig.update_yaxes(range=[0, 1.08])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig_fa = px.bar(sub, x="model", y="false_alarms_per_day_episodes", color="model", color_discrete_map={"Usage-Age Baseline": "#64748B", "Random Forest": CYAN, "Isolation Forest": AMBER})
        fig_fa.update_layout(**plotly_layout(f"False Alarm Episodes per Day ({horizon_filter}h Horizon)", height=340))
        st.plotly_chart(fig_fa, use_container_width=True)

    # Confusion matrices
    st.markdown(f"### Confusion Matrices (LOEO, {horizon_filter}h Horizon)")
    h_key = f"{horizon_filter}h"
    cm_cols = st.columns(3)
    if h_key in detailed.get("per_horizon", {}):
        for col, mname in zip(cm_cols, ["Usage-Age Baseline", "Random Forest", "Isolation Forest"]):
            m = detailed["per_horizon"][h_key].get(mname)
            if not m:
                continue
            z = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z,
                    x=["Pred Normal (0)", "Pred At-Risk (1)"],
                    y=["Actual Normal (0)", "Actual At-Risk (1)"],
                    text=z,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(**plotly_layout(mname, height=280))
            with col:
                st.plotly_chart(fig_cm, use_container_width=True)

    # Feature importance & Permutation importance
    st.markdown("### Feature Importance & Permutation Explainability (6h Default)")
    ci1, ci2 = st.columns(2)
    with ci1:
        if feat_imp is not None and not feat_imp.empty:
            fig_fi = px.bar(feat_imp.head(12).iloc[::-1], x="importance", y="feature", orientation="h", color_discrete_sequence=[CYAN])
            fig_fi.update_layout(**plotly_layout("Random Forest Gini Importance", height=360))
            st.plotly_chart(fig_fi, use_container_width=True)
    with ci2:
        if perm_imp is not None and not perm_imp.empty:
            fig_pi = px.bar(perm_imp.head(12).iloc[::-1], x="importance_mean", y="feature", orientation="h", color_discrete_sequence=[BLUE])
            fig_pi.update_layout(**plotly_layout("Held-Out Permutation Importance (PR-AUC Drop)", height=360))
            st.plotly_chart(fig_pi, use_container_width=True)

    # Calibration curve
    rel_bins = detailed.get("calibration_reliability_bins", [])
    if rel_bins:
        st.markdown("### Probability Calibration Reliability Curve (RF LOEO, 6h)")
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94A3B8"), name="Perfect Calibration"))
        fig_cal.add_trace(go.Scatter(x=[b["mean_predicted_prob"] for b in rel_bins], y=[b["observed_frequency"] for b in rel_bins], mode="lines+markers", line=dict(color=EMERALD, width=2.5), name="Random Forest (LOEO)"))
        fig_cal.update_layout(**plotly_layout("Predicted Probability vs Observed At-Risk Frequency", height=330))
        st.plotly_chart(fig_cal, use_container_width=True)

    if tuning_df is not None and not tuning_df.empty:
        with st.expander("Random Forest Inner LOEO Hyperparameter Tuning Log"):
            st.dataframe(tuning_df.sort_values("val_pr_auc", ascending=False), use_container_width=True, hide_index=True)
