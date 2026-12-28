"""Page 4: Risk-Prioritized Inspection Scheduler."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui_theme import (
    AMBER,
    CORAL,
    CYAN,
    EMERALD,
    kpi_card,
    load_csv_cached,
    plotly_layout,
)
from src.alert_engine import ALERT_HIGH, ALERT_INSPECTION, ALERT_MONITOR, generate_alerts_table
from src.config_utils import resolve_path
from src.inspection_scheduler import analyze_capacity_tradeoff, build_inspection_schedule


def render() -> None:
    st.title("Inspection Scheduler & Capacity Trade-Offs")
    st.caption("Dynamic technician-hour allocation with missed-event risk sensitivity analysis (AT-03).")

    preds = load_csv_cached("reports/results/per_experiment_predictions.csv")
    if preds is None or preds.empty:
        st.error("Alerts table missing. Run `python run_eda_and_modeling.py` first.")
        return

    back = st.slider("Offline replay: hours before each run's final recording", 0.0, 12.0, 1.0, 0.5)
    t = pd.to_datetime(preds["timestamp"])
    past = preds[t <= t.groupby(preds["experiment_id"]).transform("max") - pd.Timedelta(hours=back)]
    alerts_df = generate_alerts_table(past, "rf_prob_loeo", True, 6.0,
                                      ["rms_max", "kurtosis_max", "crest_factor_max"])
    st.caption("Replays three separate historical runs as one hypothetical queue.")

    st.markdown(
        '<div class="warn-box">'
        "<strong>Hypothetical Planning Assumptions:</strong> The NASA IMS dataset does not contain real "
        "technician shifts, inspection durations, or failure costs. Adjust the sliders below to explore "
        "capacity trade-offs using clearly labeled planning parameters."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Adjust Technician Capacity & Planning Parameters", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            avail_hours = st.slider("Available Technician Hours", min_value=0.0, max_value=12.0, value=6.0, step=0.5)
        with c2:
            dur_high = st.number_input("High Priority Duration (h)", min_value=0.5, max_value=8.0, value=2.0, step=0.25)
        with c3:
            dur_insp = st.number_input("Inspection Rec. Duration (h)", min_value=0.5, max_value=8.0, value=1.5, step=0.25)
        with c4:
            dur_mon = st.number_input("Monitor Duration (h)", min_value=0.25, max_value=4.0, value=0.75, step=0.25)

    dmap = {
        ALERT_HIGH: float(dur_high),
        ALERT_INSPECTION: float(dur_insp),
        ALERT_MONITOR: float(dur_mon),
    }

    res = build_inspection_schedule(alerts_df, available_technician_hours=avail_hours, duration_map=dmap)
    s = res["summary"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Allocated / Available", f"{s['allocated_hours']:.2f} / {s['available_hours']:.2f} h", f"Utilization: {s['utilization_pct']:.1f}%")
    with k2:
        kpi_card("Scheduled Tasks", str(s["scheduled_count"]), f"of {s['total_candidate_tasks']} candidate alerts", "emerald")
    with k3:
        kpi_card("Deferred Tasks", str(s["unscheduled_count"]), f"High-priority deferred: {s['high_priority_unscheduled']}", "coral" if s["high_priority_unscheduled"] > 0 else "amber")
    with k4:
        kpi_card("Unscheduled Risk Sum", f"{s['expected_risk_unscheduled']:.3f}", f"Hypothetical exposure: ${s['hypothetical_exposure_usd']:,.0f}", "amber")

    col_s, col_u = st.columns(2)
    with col_s:
        st.markdown("### Recommended Inspection Schedule")
        if not res["scheduled"].empty:
            cols = [c for c in ["experiment_id", "alert_level", "score_numeric", "est_duration_hours_hypothetical", "schedule_status", "recommended_action"] if c in res["scheduled"].columns]
            st.dataframe(res["scheduled"][cols], use_container_width=True, hide_index=True)
        else:
            st.info("No tasks fit within the selected technician-hour capacity.")

    with col_u:
        st.markdown("### Deferred / Unscheduled Backlog")
        if not res["unscheduled"].empty:
            cols = [c for c in ["experiment_id", "alert_level", "score_numeric", "est_duration_hours_hypothetical", "deferral_reason"] if c in res["unscheduled"].columns]
            st.dataframe(res["unscheduled"][cols], use_container_width=True, hide_index=True)
        else:
            st.success("All candidate inspection tasks fit inside the current capacity budget.")

    latest = past.sort_values("timestamp").groupby("experiment_id").tail(1)
    at_risk = set(latest.loc[latest["label_at_risk_6h"] == 1, "experiment_id"])
    done = set(res["scheduled"].get("experiment_id", []))
    st.metric("At-risk machines not scheduled (hindsight label)", len(at_risk - done))

    st.markdown("### Human Override & Audit Log")
    log = resolve_path("reports/results/audit_log.csv")
    machine = st.selectbox("Machine", sorted(alerts_df["experiment_id"]))
    decision = st.selectbox("Decision", ["Accept recommendation", "Force inspection", "Dismiss alert"])
    reason = st.text_input("Reason (required)")
    if st.button("Record decision") and reason.strip():
        row = alerts_df[alerts_df["experiment_id"] == machine].iloc[0]
        pd.DataFrame([{"logged_at": pd.Timestamp.now().isoformat(timespec="seconds"), "machine": machine,
                       "data_time": row["timestamp"], "system_alert": row["alert_level"],
                       "human_decision": decision, "reason": reason}]).to_csv(
            log, mode="a", header=not log.exists(), index=False)
    if log.exists():
        st.dataframe(pd.read_csv(log), hide_index=True)
    st.caption("The log records decisions; it does not change the computed schedule.")

    st.markdown("### Capacity Sensitivity & Missed-Event Trade-Off Curve")
    tradeoff = analyze_capacity_tradeoff(alerts_df, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0], duration_map=dmap)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tradeoff["available_hours"], y=tradeoff["risk_covered"], mode="lines+markers", name="Risk Covered (Scheduled)", line=dict(color=EMERALD, width=2.4)))
    fig.add_trace(go.Scatter(x=tradeoff["available_hours"], y=tradeoff["risk_unscheduled"], mode="lines+markers", name="Risk Unscheduled (Missed-Event Exposure)", line=dict(color=CORAL, width=2.4)))
    fig.add_vline(x=avail_hours, line_dash="dot", line_color=CYAN, annotation_text=f"Selected: {avail_hours}h")
    fig.update_layout(**plotly_layout("Technician Hours vs Risk Coverage & Deferral Trade-Off", height=350))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(tradeoff, use_container_width=True, hide_index=True)
