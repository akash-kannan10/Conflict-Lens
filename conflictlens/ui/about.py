"""About and Scientific Limitations page."""

from __future__ import annotations

import streamlit as st

from config import (
    APP_NAME,
    APP_TITLE,
    APP_VERSION,
    CALIBRATION_LIMITATION,
    COCO_ROAD_USER_CLASSES,
    COMPARISON_DISCLAIMER,
    EXPOSURE_DISCLAIMER,
    HACKATHON_NAME,
    HACKATHON_THEME,
    INDIAN_TRAFFIC_CLASS_NOTE,
    MODEL_CANDIDATES,
    STATIONARY_CAMERA_NOTICE,
    THRESHOLD_DISCLAIMER,
)
from ui.styles import banner, page_header


def render_about() -> None:
    page_header(
        f"About {APP_NAME} & Scientific Limitations",
        f"{APP_TITLE} — {HACKATHON_NAME}",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="cl-card">
                <h4 style="margin-top:0;">Project Context</h4>
                <p style="font-size:0.89rem; color:#CBD5E1; line-height:1.55;">
                    <b>{APP_NAME}</b> (v{APP_VERSION}) was developed for the
                    <b>{HACKATHON_NAME}</b> under the theme <i>"{HACKATHON_THEME}"</i>.
                </p>
                <p style="font-size:0.89rem; color:#CBD5E1; line-height:1.55;">
                    Traditional intersection safety reviews depend heavily on historical crash
                    records and short manual inspections. Potentially hazardous near-miss
                    interactions involving pedestrians and two-wheelers often occur repeatedly
                    without leaving a crash record. {APP_NAME} turns ordinary fixed-camera
                    road footage into structured screening evidence to help human engineers
                    prioritise intersections for formal road-safety audits.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cl-card">
                <h4 style="margin-top:0;">Methodology: Zone-Based PET</h4>
                <p style="font-size:0.89rem; color:#CBD5E1; line-height:1.55;">
                    For each tracked road user, ConflictLens monitors its bottom-centre
                    bounding-box point against a user-defined rectangular conflict zone and
                    records its entry and exit timestamps (derived strictly from original video FPS).
                </p>
                <p style="font-size:0.89rem; color:#CBD5E1; line-height:1.55;">
                    For any pair of distinct track IDs occupying the same zone:
                </p>
                <ul style="font-size:0.86rem; color:#E2E8F0;">
                    <li><b>Overlapping intervals:</b> flagged separately as <i>Simultaneous Zone Occupancy</i>.</li>
                    <li><b>Non-overlapping intervals:</b> <code>PET = Second entry time − First exit time</code> (computed in the true temporal order).</li>
                </ul>
                <p style="font-size:0.85rem; color:#94A3B8;">
                    Duplicate events for the same pair of track IDs inside the same conflict zone are suppressed.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="cl-card">
                <h4 style="margin-top:0;">Supported Detection Model & Classes</h4>
                <p style="font-size:0.88rem; color:#CBD5E1; line-height:1.5;">
                    Preferred Ultralytics YOLO nano checkpoint: <code>{MODEL_CANDIDATES[0]}</code>
                    (with transparent compatibility fallback to <code>{', '.join(MODEL_CANDIDATES[1:])}</code>),
                    paired with <b>ByteTrack</b> multi-object tracking.
                </p>
                <p style="font-size:0.86rem; color:#CBD5E1;">
                    <b>Supported COCO Classes:</b><br/>
                    {', '.join(sorted(set(COCO_ROAD_USER_CLASSES.values())))}
                </p>
                <p style="font-size:0.84rem; color:#FCD34D;">
                    {INDIAN_TRAFFIC_CLASS_NOTE}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cl-card">
                <h4 style="margin-top:0;">Privacy & Local-First Architecture</h4>
                <ul style="font-size:0.87rem; color:#CBD5E1; line-height:1.55;">
                    <li>100% local video processing — zero cloud uploads, zero external API keys, zero login required.</li>
                    <li>All session metadata, candidate records, and human review notes reside in a local SQLite database.</li>
                    <li>No facial recognition, licence-plate reading (ANPR), or individual identification is performed.</li>
                    <li>Users can delete stored sessions, extracted clips, and exported reports at any time.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Key Scientific Limitations & Honesty Statements")
    banner(f"<b>No Calibration / No Physical Speed / No Crash Prediction:</b> {CALIBRATION_LIMITATION}", "warn")
    banner(f"<b>PET Threshold Caveat:</b> {THRESHOLD_DISCLAIMER}", "warn")
    banner(f"<b>Exposure Metric Caveat:</b> {EXPOSURE_DISCLAIMER}", "info")
    banner(f"<b>Before-and-After Comparisons:</b> {COMPARISON_DISCLAIMER}", "info")
    banner(f"<b>Stationary Camera Requirement:</b> {STATIONARY_CAMERA_NOTICE}", "info")
    banner(
        "<b>Environmental & Real-World Factors:</b> Heavy occlusion in dense Indian mixed traffic, "
        "night-time glare, rain, low camera height, low resolution, or aggressive frame skipping can "
        "cause missed detections, inaccurate bottom-centre points, or ByteTrack ID switches. "
        "ConflictLens never claims to detect every road user or prove fatality reduction without "
        "independent real-world engineering evaluation.",
        "info",
    )

    st.caption(
        "See LICENSE_NOTICES.md in the project root for software licenses, Ultralytics YOLO "
        "licensing considerations (AGPL-3.0 / Enterprise), and COCO dataset attribution."
    )
