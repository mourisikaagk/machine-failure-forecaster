"""Shared dark-navy / cyan industrial analytics styling and data loaders for Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from src.config_utils import load_config, resolve_path

NAVY_BG = "#0B1628"
CARD_BG = "#112240"
BORDER = "#1E3A5F"
CYAN = "#22D3EE"
BLUE = "#3B82F6"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
EMERALD = "#10B981"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"


def inject_theme() -> None:
    """Inject modern dark-navy industrial CSS theme."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: linear-gradient(160deg, {NAVY_BG} 0%, #0D1B32 55%, #091324 100%);
                color: {TEXT};
            }}
            section[data-testid="stSidebar"] {{
                background-color: #081120;
                border-right: 1px solid {BORDER};
            }}
            h1, h2, h3, h4 {{
                color: #F8FAFC !important;
                letter-spacing: -0.01em;
            }}
            .kpi-card {{
                background: linear-gradient(145deg, {CARD_BG}, #0E1C36);
                border: 1px solid {BORDER};
                border-left: 3px solid {CYAN};
                border-radius: 10px;
                padding: 16px 18px;
                margin-bottom: 10px;
                box-shadow: 0 4px 16px rgba(0,0,0,0.28);
            }}
            .kpi-card.amber {{ border-left-color: {AMBER}; }}
            .kpi-card.coral {{ border-left-color: {CORAL}; }}
            .kpi-card.emerald {{ border-left-color: {EMERALD}; }}
            .kpi-label {{
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {MUTED};
                margin-bottom: 4px;
            }}
            .kpi-value {{
                font-size: 1.55rem;
                font-weight: 700;
                color: #F8FAFC;
                line-height: 1.15;
            }}
            .kpi-sub {{
                font-size: 0.76rem;
                color: {CYAN};
                margin-top: 4px;
            }}
            .banner-box {{
                background: rgba(34, 211, 238, 0.08);
                border: 1px solid rgba(34, 211, 238, 0.35);
                border-radius: 8px;
                padding: 12px 16px;
                margin: 8px 0 14px 0;
                font-size: 0.88rem;
                color: {TEXT};
            }}
            .warn-box {{
                background: rgba(245, 158, 11, 0.10);
                border: 1px solid rgba(245, 158, 11, 0.45);
                border-radius: 8px;
                padding: 12px 16px;
                margin: 8px 0 14px 0;
                font-size: 0.88rem;
                color: #FDE68A;
            }}
            .badge {{
                display: inline-block;
                padding: 3px 10px;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.03em;
            }}
            .badge-ok {{ background: rgba(16,185,129,0.2); color: {EMERALD}; border: 1px solid {EMERALD}; }}
            .badge-warn {{ background: rgba(245,158,11,0.2); color: {AMBER}; border: 1px solid {AMBER}; }}
            .badge-high {{ background: rgba(244,63,94,0.2); color: {CORAL}; border: 1px solid {CORAL}; }}
            div[data-testid="stDataFrame"] {{
                border: 1px solid {BORDER};
                border-radius: 8px;
                overflow: hidden;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> None:
    cls = f"kpi-card {accent}".strip()
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="{cls}"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def plotly_layout(title: str = "", height: int = 380) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(color=TEXT, size=14)),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT, size=11),
        margin=dict(l=48, r=24, t=48, b=44),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        legend=dict(bgcolor="rgba(11,22,40,0.75)", bordercolor=BORDER, borderwidth=1),
    )


@st.cache_data(show_spinner=False)
def get_config() -> Dict[str, Any]:
    return load_config()


@st.cache_data(show_spinner=False)
def load_csv_cached(rel_path: str) -> Optional[pd.DataFrame]:
    path = resolve_path(rel_path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_json_cached(rel_path: str) -> Optional[Dict[str, Any]]:
    path = resolve_path(rel_path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
