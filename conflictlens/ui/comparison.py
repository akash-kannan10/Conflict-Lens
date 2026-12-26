"""Before-and-After observational session comparison page."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import COMPARISON_DISCLAIMER, THEME_COLORS
from core.exposure_analyzer import compare_sessions
from core.session_manager import SessionManager
from ui.styles import banner, empty_state, kpi_card, page_header, style_plotly_fig


def _fmt_val(val: Any, unit: str) -> str:
    if val is None:
        return "N/A"
    if unit == "seconds":
        return f"{float(val):.3f} s"
    if unit == "rate":
        return f"{float(val):.2f}"
    return f"{int(val):,}" if float(val).is_integer() else f"{float(val):.2f}"


def render_comparison(
    session_manager: SessionManager,
    sessions: List[Dict[str, Any]],
) -> None:
    page_header(
        "Before-and-After Comparison",
        "Observational side-by-side comparison of two locally saved analysis sessions.",
    )

    banner(f"<b>Methodological Notice:</b> {COMPARISON_DISCLAIMER}", "warn")

    if len(sessions) < 2:
        empty_state(
            "Two Saved Sessions Needed",
            (
                f"You currently have <b>{len(sessions)}</b> saved session(s). Analyze at least two "
                "videos (e.g., baseline and follow-up) to compare exposure-aware rates, PET distributions, "
                "and road-user conflict categories."
            ),
        )
        return

    labels = {
        f"{s['session_name']} ({s['session_id']}) — {s['created_at'][:10]}": s["session_id"]
        for s in sessions
    }
    label_list = list(labels.keys())

    c1, c2 = st.columns(2)
    with c1:
        before_label = st.selectbox("Baseline Session (Before)", options=label_list, index=min(1, len(label_list) - 1))
    with c2:
        after_label = st.selectbox("Follow-Up Session (After)", options=label_list, index=0)

    id_a = labels[before_label]
    id_b = labels[after_label]
    if id_a == id_b:
        st.warning("Please select two distinct sessions for a meaningful comparison.")
        return

    sess_a = session_manager.get_session(id_a)
    sess_b = session_manager.get_session(id_b)
    if not sess_a or not sess_b:
        st.error("Could not load selected sessions from SQLite.")
        return

    events_a = session_manager.get_events(id_a)
    events_b = session_manager.get_events(id_b)
    comp = compare_sessions(sess_a, events_a, sess_b, events_b)

    # Display confounding warnings clearly
    if comp["warnings"]:
        warn_html = "<br/>".join(f"• {w}" for w in comp["warnings"])
        banner(f"<b>Comparability Warnings ({len(comp['warnings'])})</b><br/>{warn_html}", "danger")
    else:
        banner("Basic video metadata, conflict-zone ratios, and model parameters appear aligned between both sessions.", "success")

    # Quick KPI delta row
    mb = comp["before"]
    ma = comp["after"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card(
            "Zone Passages",
            f"{mb['zone_passages']} → {ma['zone_passages']}",
            "Exposure denominator",
            "blue",
        )
    with k2:
        kpi_card(
            "Conflict Candidates",
            f"{mb['conflict_candidates']} → {ma['conflict_candidates']}",
            "Before → After",
            "amber",
        )
    with k3:
        rb = f"{mb['rate_per_1000']:.1f}" if mb["rate_per_1000"] is not None else "N/A"
        ra = f"{ma['rate_per_1000']:.1f}" if ma["rate_per_1000"] is not None else "N/A"
        kpi_card(
            "Rate / 1,000 Passages",
            f"{rb} → {ra}",
            "Exposure-normalized",
            "blue",
        )
    with k4:
        pb = f"{mb['median_pet']:.2f}s" if mb["median_pet"] is not None else "N/A"
        pa = f"{ma['median_pet']:.2f}s" if ma["median_pet"] is not None else "N/A"
        kpi_card(
            "Median PET",
            f"{pb} → {pa}",
            "Non-overlapping only",
            "green",
        )

    st.markdown("### Metric-by-Metric Comparison")
    metric_rows = []
    for r in comp["metrics"]:
        pct = f"{r['pct_change']:+.1f}%" if r["pct_change"] is not None else "N/A"
        abs_d = (
            f"{r['abs_change']:+.3f}" if r["unit"] == "seconds" else f"{r['abs_change']:+.2f}"
        ) if r["abs_change"] is not None else "N/A"
        metric_rows.append(
            {
                "Metric": r["metric"],
                "Before": _fmt_val(r["before"], r["unit"]),
                "After": _fmt_val(r["after"], r["unit"]),
                "Absolute Change": abs_d,
                "% Difference": pct,
            }
        )
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    # Category distribution grouped bar chart
    st.markdown("### Conflict-Category Distribution Comparison")
    cats = comp["categories"]
    if cats:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name=f"Before ({mb['session_id']})",
                x=[c["pair_category"] for c in cats],
                y=[c["before"] for c in cats],
                marker_color=THEME_COLORS["accent_blue"],
            )
        )
        fig.add_trace(
            go.Bar(
                name=f"After ({ma['session_id']})",
                x=[c["pair_category"] for c in cats],
                y=[c["after"] for c in cats],
                marker_color=THEME_COLORS["accent_cyan"],
            )
        )
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="Potential Conflict Candidates", dtick=1)
        style_plotly_fig(fig, "Candidate Counts by Road-User Pair (Before vs After)", height=360)
        st.plotly_chart(fig, use_container_width=True)

        cat_df = pd.DataFrame(
            [
                {
                    "Pair Category": c["pair_category"],
                    "Before": c["before"],
                    "After": c["after"],
                    "Abs Change": f"{c['abs_change']:+d}",
                    "% Difference": f"{c['pct_change']:+.1f}%" if c["pct_change"] is not None else "N/A",
                }
                for c in cats
            ]
        )
        st.dataframe(cat_df, use_container_width=True, hide_index=True)
    else:
        st.info("Neither session contained any potential conflict candidates to compare by category.")
