"""Custom dark-navy traffic-engineering CSS theme and reusable UI helpers."""

from __future__ import annotations

from typing import Optional

import plotly.graph_objects as go
import streamlit as st

from config import THEME_COLORS


def inject_theme() -> None:
    """Inject refined dark-navy styling for ConflictLens."""
    c = THEME_COLORS
    css = f"""
    <style>
        /* Main app background */
        .stApp {{
            background-color: {c['bg_dark']};
            color: {c['text_primary']};
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }}
        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: #070C17;
            border-right: 1px solid {c['border']};
        }}
        [data-testid="stSidebar"] * {{
            color: {c['text_primary']};
        }}
        /* Hide default Streamlit footer noise while keeping header control */
        footer {{ visibility: hidden; }}
        /* Headings */
        h1, h2, h3, h4 {{
            color: {c['text_primary']} !important;
            letter-spacing: -0.01em;
        }}
        /* Brand banner in sidebar */
        .cl-brand {{
            padding: 12px 14px;
            background: linear-gradient(135deg, #0F1E3A 0%, #15284A 100%);
            border: 1px solid {c['border']};
            border-radius: 10px;
            margin-bottom: 12px;
        }}
        .cl-brand-name {{
            font-size: 1.32rem;
            font-weight: 800;
            color: {c['text_primary']};
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}
        .cl-brand-sub {{
            font-size: 0.72rem;
            color: {c['accent_cyan']};
            margin-top: 4px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        /* Page header bar */
        .cl-page-header {{
            padding: 16px 20px;
            background: linear-gradient(135deg, {c['bg_panel']} 0%, #14223D 100%);
            border: 1px solid {c['border']};
            border-radius: 12px;
            margin-bottom: 18px;
        }}
        .cl-page-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {c['text_primary']};
            margin: 0 0 4px 0;
        }}
        .cl-page-subtitle {{
            font-size: 0.88rem;
            color: {c['text_secondary']};
            margin: 0;
        }}
        /* KPI cards */
        .cl-kpi-card {{
            background-color: {c['bg_card']};
            border: 1px solid {c['border']};
            border-top: 3px solid {c['accent_blue']};
            border-radius: 10px;
            padding: 14px 16px;
            height: 100%;
            min-height: 112px;
        }}
        .cl-kpi-card.amber {{ border-top-color: {c['status_amber']}; }}
        .cl-kpi-card.red {{ border-top-color: {c['status_red']}; }}
        .cl-kpi-card.green {{ border-top-color: {c['status_green']}; }}
        .cl-kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {c['text_secondary']};
            margin-bottom: 6px;
        }}
        .cl-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {c['text_primary']};
            line-height: 1.15;
        }}
        .cl-kpi-sub {{
            font-size: 0.74rem;
            color: {c['text_secondary']};
            margin-top: 6px;
        }}
        /* Notice banners */
        .cl-banner {{
            border-radius: 9px;
            padding: 11px 14px;
            font-size: 0.84rem;
            line-height: 1.45;
            margin: 10px 0 14px 0;
            border: 1px solid;
        }}
        .cl-banner.info {{
            background-color: rgba(59, 130, 246, 0.11);
            border-color: rgba(59, 130, 246, 0.40);
            color: #DBEAFE;
        }}
        .cl-banner.warn {{
            background-color: rgba(245, 158, 11, 0.12);
            border-color: rgba(245, 158, 11, 0.45);
            color: #FEF3C7;
        }}
        .cl-banner.danger {{
            background-color: rgba(239, 68, 68, 0.12);
            border-color: rgba(239, 68, 68, 0.45);
            color: #FEE2E2;
        }}
        .cl-banner.success {{
            background-color: rgba(34, 197, 94, 0.11);
            border-color: rgba(34, 197, 94, 0.40);
            color: #DCFCE7;
        }}
        /* Panel card */
        .cl-card {{
            background-color: {c['bg_panel']};
            border: 1px solid {c['border']};
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }}
        /* Empty state box */
        .cl-empty {{
            background-color: {c['bg_panel']};
            border: 1px dashed {c['border']};
            border-radius: 12px;
            padding: 36px 28px;
            text-align: center;
            margin: 16px 0;
        }}
        .cl-empty-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {c['text_primary']};
            margin-bottom: 8px;
        }}
        .cl-empty-desc {{
            font-size: 0.90rem;
            color: {c['text_secondary']};
            max-width: 620px;
            margin: 0 auto;
            line-height: 1.5;
        }}
        /* Status badges */
        .cl-badge {{
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-right: 6px;
        }}
        .cl-badge-red {{ background: rgba(239,68,68,0.18); color: #FCA5A5; border: 1px solid rgba(239,68,68,0.45); }}
        .cl-badge-amber {{ background: rgba(245,158,11,0.18); color: #FCD34D; border: 1px solid rgba(245,158,11,0.45); }}
        .cl-badge-green {{ background: rgba(34,197,94,0.18); color: #86EFAC; border: 1px solid rgba(34,197,94,0.45); }}
        .cl-badge-blue {{ background: rgba(59,130,246,0.18); color: #93C5FD; border: 1px solid rgba(59,130,246,0.45); }}
        /* Improve expander & tabs look */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {c['bg_panel']};
            border: 1px solid {c['border']};
            border-radius: 8px 8px 0 0;
            color: {c['text_secondary']};
            padding: 8px 16px;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {c['bg_card']} !important;
            border-bottom: 2px solid {c['accent_blue']} !important;
            color: {c['text_primary']} !important;
        }}
        div[data-testid="stMetric"] {{
            background-color: {c['bg_card']};
            border: 1px solid {c['border']};
            border-radius: 10px;
            padding: 12px 14px;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="cl-page-header">
            <div class="cl-page-title">{title}</div>
            <div class="cl-page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, subtext: str = "", tone: str = "blue") -> None:
    cls = f"cl-kpi-card {tone}" if tone in ("amber", "red", "green") else "cl-kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="cl-kpi-label">{label}</div>
            <div class="cl-kpi-value">{value}</div>
            <div class="cl-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def banner(text: str, kind: str = "info") -> None:
    cls = kind if kind in ("info", "warn", "danger", "success") else "info"
    st.markdown(f'<div class="cl-banner {cls}">{text}</div>', unsafe_allow_html=True)


def empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="cl-empty">
            <div class="cl-empty-title">{title}</div>
            <div class="cl-empty-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(text: str, tone: str = "blue") -> str:
    cls = f"cl-badge cl-badge-{tone}" if tone in ("red", "amber", "green", "blue") else "cl-badge cl-badge-blue"
    return f'<span class="{cls}">{text}</span>'


def style_plotly_fig(fig: go.Figure, title: Optional[str] = None, height: int = 330) -> go.Figure:
    """Apply consistent dark-navy layout styling to Plotly figures."""
    c = THEME_COLORS
    fig.update_layout(
        title=dict(text=title, font=dict(color=c["text_primary"], size=14), x=0.02) if title else None,
        paper_bgcolor=c["bg_panel"],
        plot_bgcolor=c["bg_panel"],
        font=dict(color=c["text_secondary"], family="Inter, Segoe UI, sans-serif", size=11),
        height=height,
        margin=dict(l=44, r=20, t=44 if title else 22, b=42),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=c["text_secondary"])),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
    )
    return fig
