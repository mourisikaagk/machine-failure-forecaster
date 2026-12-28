"""Page 3: Failure Forecasting & Uncertainty-Aware Alerts."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_theme import (
    AMBER,
    BLUE,
    CORAL,
    CYAN,
    EMERALD,
    MUTED,
    kpi_card,
    load_csv_cached,
    load_json_cached,
    plotly_layout,
)
from src.alert_engine import (
    AlertThresholds,
    evaluate_machine_applicability,
    generate_alerts_table,
)


def render() -> None:
    st.title("Failure Forecasting & Uncertainty")
    st.caption("Held-out Leave-One-Experiment-Out (LOEO) predictions — zero temporal or experiment leakage.")

    pred_df = load_csv_cached("reports/results/per_experiment_predictions.csv")
    detailed = load_json_cached("reports/results/detailed_evaluation.json")
    comp_df = load_csv_cached("reports/results/model_comparison.csv")
    feat_imp = load_csv_cached("reports/results/feature_importance.csv")

    if pred_df is None or detailed is None:
        st.error("Forecast outputs missing. Run `python run_eda_and_modeling.py` first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        exp_id = st.selectbox("Experiment", sorted(pred_df["experiment_id"].unique()))
    with c2:
        model_choice = st.selectbox(
            "Model",
            ["Random Forest", "Isolation Forest", "Usage-Age Baseline"],
        )
    with c3:
        horizon_h = st.selectbox("Prediction Horizon (hours)", [1, 3, 6], index=2)
    with c4:
        has_history = st.checkbox("Simulate history available", value=True, help="Uncheck to inspect AT-02 no-failure-history behavior.")

    score_col_map = {
        "Random Forest": ("rf_prob_loeo", True, CYAN),
        "Isolation Forest": ("iso_score_loeo", False, AMBER),
        "Usage-Age Baseline": ("baseline_score_loeo", False, MUTED),
    }
    score_col, is_prob, line_color = score_col_map[model_choice]

    pred_df = load_csv_cached(f"reports/results/per_experiment_predictions_{horizon_h}h.csv")
    sub = pred_df[pred_df["experiment_id"] == exp_id].sort_values("timestamp").reset_index(drop=True)

    # Disclose model score semantics clearly
    if model_choice == "Isolation Forest":
        st.markdown(
            '<div class="warn-box"><strong>Important:</strong> Isolation Forest outputs normalized '
            '<em>anomaly scores</em> measuring deviation from early-life normal operation. '
            'These are <strong>NOT calibrated failure probabilities</strong>.</div>',
            unsafe_allow_html=True,
        )
    elif model_choice == "Usage-Age Baseline":
        st.markdown(
            '<div class="warn-box"><strong>Important:</strong> The Usage-Age Baseline uses elapsed time only '
            'as a reference benchmark. It does <strong>NOT</strong> inspect vibration signals.</div>',
            unsafe_allow_html=True,
        )

    applicability = evaluate_machine_applicability(
        has_failure_history=has_history,
        n_training_failures=2 if has_history else 0,
        n_recordings_seen=len(sub),
    )

    alerts = generate_alerts_table(
        sub,
        score_col=score_col,
        score_is_probability=is_prob,
        horizon_hours=float(horizon_h),
        reference_features=["rms_max", "kurtosis_max", "crest_factor_max", "spectral_energy_max", "peak_to_peak_max"],
        thresholds=AlertThresholds(),
        has_failure_history=has_history,
        n_training_failures=2 if has_history else 0,
        latest_only_per_experiment=True,
    )
    latest = alerts.iloc[0] if not alerts.empty else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Latest Alert Level", str(latest["alert_level"]) if latest is not None else "—", f"{exp_id}", "coral" if latest is not None and "High" in str(latest["alert_level"]) else "amber")
    with k2:
        kpi_card("Latest Estimate", str(latest["risk_display"]) if latest is not None else "—", "Estimated probability" if is_prob else "Non-probabilistic score")
    with k3:
        lead_val = "—"
        h_key = f"{horizon_h}h"
        if h_key in detailed.get("per_horizon", {}) and model_choice in detailed["per_horizon"][h_key]:
            for pe in detailed["per_horizon"][h_key][model_choice].get("per_experiment", []):
                if pe["experiment_id"] == exp_id and pe["lead_time_hours"] is not None:
                    lead_val = f"{pe['lead_time_hours']:.2f} h"
        kpi_card("Warning Lead Time", lead_val, f"Horizon: {horizon_h}h (LOEO)", "emerald")
    with k4:
        kpi_card("Confidence / Evidence", applicability["confidence_label"], "3 runs total in NASA IMS", "amber")

    if applicability["warnings"]:
        st.markdown(
            '<div class="warn-box"><strong>Applicability &amp; Uncertainty Warnings:</strong><br/>'
            + "<br/>".join(f"• {w}" for w in applicability["warnings"])
            + "</div>",
            unsafe_allow_html=True,
        )

    # Timeline plot
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["elapsed_calendar_hours"],
            y=sub[score_col],
            mode="lines",
            name=f"{model_choice} ({'Est. Prob' if is_prob else 'Score'})",
            line=dict(color=line_color, width=2),
        )
    )
    # Mark derived at-risk window for default 6h label if present
    lbl_col = f"label_at_risk_{horizon_h}h"
    if lbl_col in sub.columns:
        pos = sub[sub[lbl_col] == 1]
        if not pos.empty:
            fig.add_vrect(
                x0=float(pos["elapsed_calendar_hours"].min()),
                x1=float(pos["elapsed_calendar_hours"].max()),
                fillcolor=CORAL,
                opacity=0.18,
                line_width=0,
                annotation_text="Derived at-risk window",
                annotation_position="top left",
            )
    fig.add_hline(y=0.50, line_dash="dot", line_color="#94A3B8", annotation_text="Threshold 0.50")
    fig.update_layout(**plotly_layout(f"{exp_id} — Held-Out {model_choice} Output Timeline", height=380))
    fig.update_yaxes(range=[-0.03, 1.05])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Alert Traceability & Contributing Factors")
    if latest is not None:
        st.dataframe(alerts[[
            "experiment_id",
            "timestamp",
            "alert_level",
            "risk_display",
            "prediction_horizon_hours",
            "rms_max",
            "kurtosis_max",
            "crest_factor_max",
            "contributing_factors",
            "recommended_action",
            "human_override_status",
        ]], use_container_width=True, hide_index=True)

    st.caption(
        "Note: Contributing factors indicate statistical deviation relative to each run's early-life healthy baseline. "
        "Feature importance reflects predictive association, not physical causation. Human inspection override is always permitted."
    )

    if feat_imp is not None and not feat_imp.empty and model_choice == "Random Forest":
        st.markdown("### Top Random Forest Features (Predictive Association)")
        st.dataframe(feat_imp.head(10).round(4), use_container_width=True, hide_index=True)
