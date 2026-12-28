"""Workshop Machine Failure Forecaster — Main Streamlit Application."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Workshop Machine Failure Forecaster | ML-10",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app_pages import (
    new_trace,  # noqa: E402
    dashboard,
    dataset_information,
    failure_forecasting,
    inspection_scheduler,
    model_performance,
    reports,
    sensor_analytics,
)
from app_pages.ui_theme import CYAN, MUTED, inject_theme  # noqa: E402

inject_theme()

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:8px 4px 14px 4px; border-bottom:1px solid #1E3A5F; margin-bottom:12px;">
            <div style="color:#F8FAFC; font-size:1.12rem; font-weight:800; line-height:1.25; margin-top:4px;">
                Workshop Machine Failure Forecaster
            </div>
            <div style="color:{MUTED}; font-size:0.74rem; margin-top:4px;">
                Predictive Maintenance &amp; Uncertainty
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Sensor Analytics",
            "Failure Forecasting",
            "Inspection Scheduler",
            "Model Performance",
            "Dataset Information",
            "Reports & Exports",
            "New Machine Trace",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div style="font-size:0.74rem; color:{MUTED}; line-height:1.45;">
            <strong style="color:#F8FAFC;">Data Integrity:</strong><br/>
            Genuine NASA IMS Bearing Dataset only. Zero fabricated sensor readings or model scores.<br/><br/>
            <strong style="color:#FDE68A;">Decision Support Only:</strong><br/>
            Does not guarantee failure prevention or automatically control industrial machinery.
        </div>
        """,
        unsafe_allow_html=True,
    )

PAGE_MAP = {
    "Overview Dashboard": dashboard.render,
    "Sensor Analytics": sensor_analytics.render,
    "Failure Forecasting": failure_forecasting.render,
    "Inspection Scheduler": inspection_scheduler.render,
    "Model Performance": model_performance.render,
    "Dataset Information": dataset_information.render,
    "Reports & Exports": reports.render,
    "New Machine Trace": new_trace.render,
}

PAGE_MAP[page]()
