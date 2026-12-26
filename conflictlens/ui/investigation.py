"""Conflict Investigation page: event inspection, trajectories, clips, and human review persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CANDIDATE_LABEL, REVIEW_STATUSES, THEME_COLORS
from core.conflict_zone import ConflictZone
from core.pet_analyzer import display_class
from core.session_manager import SessionManager
from ui.styles import banner, empty_state, page_header, status_badge, style_plotly_fig


def _plot_event_trajectories(
    event: Dict[str, Any],
    frame_width: int,
    frame_height: int,
    zone_dict: Optional[Dict[str, Any]],
) -> go.Figure:
    fig = go.Figure()

    if zone_dict:
        z = ConflictZone.from_dict(zone_dict)
        fig.add_shape(
            type="rect",
            x0=z.x,
            y0=z.y,
            x1=z.x2,
            y1=z.y2,
            line=dict(color=THEME_COLORS["accent_blue"], width=2, dash="dash"),
            fillcolor="rgba(59, 130, 246, 0.14)",
        )

    t1 = event.get("trajectory_first") or []
    t2 = event.get("trajectory_second") or []
    if t1:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in t1],
                y=[p[1] for p in t1],
                mode="lines+markers",
                name=f"#{event['track_id_first']} {display_class(event['class_first'])} (1st)",
                line=dict(color="#F87171", width=2.5),
                marker=dict(size=5),
            )
        )
    if t2:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in t2],
                y=[p[1] for p in t2],
                mode="lines+markers",
                name=f"#{event['track_id_second']} {display_class(event['class_second'])} (2nd)",
                line=dict(color="#38BDF8", width=2.5),
                marker=dict(size=5),
            )
        )

    ep = event.get("event_point")
    if ep and len(ep) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[ep[0]],
                y=[ep[1]],
                mode="markers",
                name="Candidate midpoint",
                marker=dict(size=12, color="#F59E0B", symbol="x"),
            )
        )

    fig.update_xaxes(range=[0, max(1, frame_width)], title_text="Image X (px)")
    # Flip Y so trajectory geometry matches video coordinates (origin top-left).
    fig.update_yaxes(range=[max(1, frame_height), 0], title_text="Image Y (px)")
    style_plotly_fig(fig, "Tracked Bottom-Centre Trajectories in Image Coordinates", height=360)
    return fig


def render_investigation(
    session_manager: SessionManager,
    session: Optional[Dict[str, Any]],
    events: List[Dict[str, Any]],
) -> None:
    page_header(
        "Conflict Investigation",
        "Inspect each screened candidate, verify video clips and trajectories, and record human review decisions in SQLite.",
    )

    if session is None:
        empty_state(
            "No Session Selected",
            "Process a road video first in <b>Analyze Video</b> to investigate potential conflict candidates.",
        )
        return

    banner(
        f"<b>{CANDIDATE_LABEL}.</b> Automated outputs are never treated as verified ground truth. "
        "Review every candidate before citing it in a road-safety assessment.",
        "warn",
    )

    if not events:
        empty_state(
            "No Potential Conflict Candidates in This Session",
            "No pairs of tracked road users met the configured PET screening threshold inside the conflict zone.",
        )
        return

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        status_filter = st.multiselect(
            "Review Status",
            options=list(REVIEW_STATUSES),
            default=list(REVIEW_STATUSES),
        )
    with f2:
        all_pairs = sorted({str(e.get("pair_category", "Unknown")) for e in events})
        pair_filter = st.multiselect("Road-User Pair", options=all_pairs, default=all_pairs)
    with f3:
        all_mv = sorted({str(e.get("movement_type", "Unclassified")) for e in events})
        mv_filter = st.multiselect("Movement Type", options=all_mv, default=all_mv)
    with f4:
        only_low_conf = st.checkbox("Only low-confidence events", value=False)

    filtered = [
        e
        for e in events
        if e.get("review_status", "Needs Review") in status_filter
        and e.get("pair_category", "Unknown") in pair_filter
        and e.get("movement_type", "Unclassified") in mv_filter
        and (not only_low_conf or e.get("is_low_confidence"))
    ]

    # Summary table
    table_rows = []
    for e in filtered:
        metric_str = (
            f"Overlap {e.get('overlap_duration_sec', 0):.2f}s"
            if e.get("is_overlap")
            else f"PET {e.get('pet_seconds', 0):.2f}s"
        )
        table_rows.append(
            {
                "Event ID": e["event_id"],
                "Time (s)": round(float(e.get("event_timestamp", 0)), 2),
                "Pair": e.get("pair_category"),
                "Movement": e.get("movement_type"),
                "Track IDs": f"#{e['track_id_first']} & #{e['track_id_second']}",
                "PET / Overlap": metric_str,
                "Min Conf": round(float(e.get("min_confidence", 0)), 2),
                "Flags": "⚠ Low/Check" if e.get("reliability_flags") else "OK",
                "Status": e.get("review_status", "Needs Review"),
            }
        )

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    if not filtered:
        st.info("No candidate events match the active filters.")
        return

    st.markdown("---")
    options = {
        f"{e['event_id']} — {e['pair_category']} @ {e['event_timestamp']:.2f}s ({e['review_status']})": e
        for e in filtered
    }
    selected_label = st.selectbox("Select Candidate to Inspect", options=list(options.keys()))
    ev = options[selected_label]

    status_tone = (
        "green"
        if ev["review_status"] == "Confirmed"
        else ("red" if ev["review_status"] == "Rejected" else "amber")
    )
    badges = status_badge(ev["review_status"], status_tone)
    if ev.get("is_overlap"):
        badges += status_badge("Simultaneous Zone Occupancy", "red")
    if ev.get("is_low_confidence"):
        badges += status_badge("Low Confidence", "amber")

    st.markdown(f"### `{ev['event_id']}` · {ev['pair_category']} {badges}", unsafe_allow_html=True)

    d_left, d_right = st.columns([1.2, 1.0])
    with d_left:
        pet_display = (
            f"Simultaneous occupancy ({ev['overlap_duration_sec']:.3f}s overlap)"
            if ev.get("is_overlap")
            else f"{ev['pet_seconds']:.3f}s (2nd entry − 1st exit)"
        )
        st.markdown(
            f"""
            <div class="cl-card">
                <b>Event Timestamp:</b> {ev['event_timestamp']:.3f} s<br/>
                <b>PET / Occupancy:</b> {pet_display}<br/>
                <b>Movement Classification:</b> {ev['movement_type']}<br/>
                <b>1st Track:</b> #{ev['track_id_first']} ({display_class(ev['class_first'])}) ·
                    entry {ev['first_entry_time']:.2f}s → exit {ev['first_exit_time']:.2f}s ·
                    mean conf {ev['confidence_first']:.2f}<br/>
                <b>2nd Track:</b> #{ev['track_id_second']} ({display_class(ev['class_second'])}) ·
                    entry {ev['second_entry_time']:.2f}s → exit {ev['second_exit_time']:.2f}s ·
                    mean conf {ev['confidence_second']:.2f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        flags = ev.get("reliability_flags") or []
        if flags:
            banner("<b>Reliability Flags:</b> " + " · ".join(flags), "warn")

        # Event video clip
        clip_path = ev.get("clip_path")
        if clip_path and Path(clip_path).exists():
            st.markdown("#### Event Video Clip")
            st.video(clip_path)
            with open(clip_path, "rb") as cf:
                st.download_button(
                    "Download Event Clip (MP4)",
                    data=cf.read(),
                    file_name=Path(clip_path).name,
                    mime="video/mp4",
                    key=f"dl_{ev['event_id']}",
                )
        else:
            st.info(
                "No video clip was saved for this event (either clip extraction was disabled, "
                "more than 20 candidates existed, or the clip was deleted)."
            )

    with d_right:
        meta = session.get("video_metadata") or {}
        cfg = session.get("config") or {}
        fig_traj = _plot_event_trajectories(
            ev,
            frame_width=int(meta.get("width", 640)) or 640,
            frame_height=int(meta.get("height", 360)) or 360,
            zone_dict=cfg.get("conflict_zone"),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

        # Human review form saved to SQLite
        st.markdown("#### Human Review Decision")
        with st.form(key=f"review_form_{ev['event_id']}"):
            current_idx = (
                list(REVIEW_STATUSES).index(ev["review_status"])
                if ev["review_status"] in REVIEW_STATUSES
                else 0
            )
            new_status = st.radio(
                "Verification Status",
                options=list(REVIEW_STATUSES),
                index=current_idx,
                horizontal=True,
            )
            new_notes = st.text_area(
                "Reviewer Notes",
                value=str(ev.get("review_notes", "")),
                placeholder="Document context (e.g., actual close call, tracker ID switch, vehicle stopped, glare/occlusion).",
                height=100,
            )
            submitted = st.form_submit_button("Save Review to Local SQLite", type="primary")
            if submitted:
                ok = session_manager.update_event_review(ev["event_id"], new_status, new_notes)
                if ok:
                    st.success(f"Saved review decision `{new_status}` for `{ev['event_id']}`.")
                    st.rerun()
                else:
                    st.error("Failed to update review decision in SQLite.")
