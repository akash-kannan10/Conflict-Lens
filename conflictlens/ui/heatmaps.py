"""Heatmaps page: clearly distinguished ordinary traffic-density vs conflict-candidate heatmaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import streamlit as st

from config import CANDIDATE_LABEL
from core.conflict_zone import ConflictZone
from core.heatmap_generator import generate_heatmap_bundle
from ui.styles import banner, empty_state, page_header


def render_heatmaps(
    session: Optional[Dict[str, Any]],
    events: List[Dict[str, Any]],
) -> None:
    page_header(
        "Spatial Risk & Trajectory Heatmaps",
        "Visualise ordinary traffic movement density separately from potential conflict-candidate concentrations in original image coordinates.",
    )

    if session is None:
        empty_state(
            "No Session Loaded",
            "Analyze a stationary road video first in <b>Analyze Video</b> to generate trajectory and conflict-candidate heatmaps.",
        )
        return

    meta = session.get("video_metadata") or {}
    cfg = session.get("config") or {}
    vw = int(meta.get("width", 640)) or 640
    vh = int(meta.get("height", 360)) or 360

    frame_path = session.get("preview_frame_path")
    bg_bgr = cv2.imread(str(frame_path)) if frame_path and Path(frame_path).exists() else None
    zone_dict = cfg.get("conflict_zone")
    zone_obj = ConflictZone.from_dict(zone_dict) if zone_dict else None

    bundle = generate_heatmap_bundle(
        background_bgr=bg_bgr,
        trajectories=session.get("trajectories") or {},
        track_classes=session.get("track_classes") or {},
        events=events,
        width=vw,
        height=vh,
        zone=zone_obj,
    )

    banner(
        f"<b>How to read these maps:</b> <b>Traffic-density maps</b> (top row / blue-green palettes) "
        f"show where all road users travel normally. <b>Conflict-candidate maps</b> (warm palettes, "
        f"white-outlined markers) show spatial midpoints of flagged interactions ({CANDIDATE_LABEL}). "
        f"All coordinates correspond to the uploaded {vw}×{vh}px camera frame without perspective rectification.",
        "info",
    )

    tab_compare, tab_vru, tab_traffic = st.tabs(
        ["Traffic vs Conflict Candidates", "Pedestrian & Two-Wheeler Focus", "Movement Density by Category"]
    )

    with tab_compare:
        c1, c2 = st.columns(2)
        with c1:
            item = bundle["traffic_all"]
            st.markdown(f"#### {item['title']}")
            st.image(cv2.cvtColor(item["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Type: **Ordinary Traffic Density** · {item['point_count']:,} bottom-centre track points.")
        with c2:
            item = bundle["conflict_all"]
            st.markdown(f"#### {item['title']}")
            st.image(cv2.cvtColor(item["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Type: **Potential Conflict Candidates** · {item['point_count']:,} candidate midpoint(s).")

    with tab_vru:
        c1, c2 = st.columns(2)
        with c1:
            item = bundle["conflict_pedestrian"]
            st.markdown(f"#### {item['title']}")
            st.image(cv2.cvtColor(item["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            if item["point_count"] == 0:
                st.info("No pedestrian-involved candidates were detected in this session.")
            else:
                st.caption(f"Type: **Conflict Candidate Heatmap** · {item['point_count']:,} pedestrian-involved candidate(s).")
        with c2:
            item = bundle["conflict_two_wheeler"]
            st.markdown(f"#### {item['title']}")
            st.image(cv2.cvtColor(item["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            if item["point_count"] == 0:
                st.info("No two-wheeler-involved candidates were detected in this session.")
            else:
                st.caption(f"Type: **Conflict Candidate Heatmap** · {item['point_count']:,} two-wheeler-involved candidate(s).")

    with tab_traffic:
        c1, c2 = st.columns(2)
        with c1:
            item = bundle["traffic_pedestrian"]
            st.markdown(f"#### {item['title']}")
            st.image(cv2.cvtColor(item["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Type: **Ordinary Pedestrian Movement** · {item['point_count']:,} track points.")
        with c2:
            item = bundle["traffic_two_wheeler"]
            st.markdown(f"#### {item['title']}")
            st.image(cv2.cvtColor(item["image_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Type: **Ordinary Two-Wheeler Movement** · {item['point_count']:,} track points.")
