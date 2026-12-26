"""Overview Dashboard page with KPI cards, Plotly analytics, and empty states."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    CALIBRATION_LIMITATION,
    CANDIDATE_LABEL,
    EXPOSURE_DISCLAIMER,
    THEME_COLORS,
    THRESHOLD_DISCLAIMER,
)
from core.conflict_zone import ConflictZone, draw_conflict_zone
from core.heatmap_generator import extract_trajectory_points, render_heatmap_overlay
from core.pet_analyzer import display_class, summarize_pet_values
from ui.styles import banner, empty_state, kpi_card, page_header, style_plotly_fig


def render_dashboard(
    session: Optional[Dict[str, Any]],
    events: List[Dict[str, Any]],
    session_count: int = 0,
) -> None:
    page_header(
        "Safety Screening Overview",
        "Local-first mixed-traffic intersection analytics derived strictly from processed video data.",
    )

    if session is None:
        empty_state(
            "No Analysis Session Loaded Yet",
            (
                "Upload and process a stationary intersection video in the <b>Analyze Video</b> tab "
                "to populate KPIs, PET distributions, exposure-aware screening rates, conflict-zone "
                "visualisations, and heatmaps. ConflictLens never displays fabricated or mock statistics."
            ),
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            banner(
                "<b>Step 1 — Upload Stationary Video</b><br/>MP4, AVI, MOV or MKV from fixed CCTV, "
                "roadside camera, or tripod smartphone.",
                "info",
            )
        with c2:
            banner(
                "<b>Step 2 — Define Conflict Zone</b><br/>Adjust X, Y, width, and height over the "
                "first frame to focus on crossing/turning overlap.",
                "info",
            )
        with c3:
            banner(
                "<b>Step 3 — Investigate & Verify</b><br/>All flagged interactions require human "
                "review before engineering decisions.",
                "warn",
            )
        return

    meta = session.get("video_metadata") or {}
    cfg = session.get("config") or {}
    stats = session.get("stats") or {}
    exposure = session.get("exposure") or {}
    pet_summary = summarize_pet_values(events)
    model_info = session.get("model_info") or {}

    banner(
        f"<b>{CANDIDATE_LABEL}</b> · Session <code>{session.get('session_id')}</code> · "
        f"Model: <b>{model_info.get('model_name', cfg.get('model_name', 'unknown'))}</b> · "
        f"Analysed duration: <b>{cfg.get('processed_duration_sec', 0):.1f}s</b> · "
        f"PET threshold: <b>{cfg.get('pet_threshold_sec', 0):.2f}s</b> "
        f"(screening parameter, not a validated crash-risk boundary).",
        "warn",
    )

    # Row 1: Main KPI cards (6 required KPIs)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        kpi_card(
            "Unique Road Users",
            f"{int(stats.get('unique_road_users', 0)):,}",
            f"{int(stats.get('total_detections', 0)):,} detections",
            tone="blue",
        )
    with k2:
        kpi_card(
            "Zone Passages",
            f"{int(exposure.get('zone_passages', 0)):,}",
            f"{int(exposure.get('unique_tracks_in_zone', 0)):,} unique IDs in zone",
            tone="blue",
        )
    with k3:
        kpi_card(
            "Conflict Candidates",
            f"{len(events):,}",
            f"{pet_summary['overlap_count']} simultaneous overlap(s)",
            tone="red" if len(events) > 0 else "green",
        )
    with k4:
        kpi_card(
            "Pedestrian-Involved",
            f"{sum(1 for e in events if e.get('involves_pedestrian')):,}",
            "Potential candidates",
            tone="amber",
        )
    with k5:
        kpi_card(
            "Two-Wheeler-Involved",
            f"{sum(1 for e in events if e.get('involves_two_wheeler')):,}",
            "Motorcycle / Bicycle",
            tone="amber",
        )
    with k6:
        med = pet_summary.get("median_pet")
        kpi_card(
            "Median PET",
            f"{med:.2f}s" if med is not None else "N/A",
            f"n={pet_summary['non_overlap_count']} non-overlapping",
            tone="green" if (med is not None and med >= 2.0) else "amber",
        )

    # Row 2: Exposure-aware metric banner
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    rate_all = exposure.get("rate_per_1000_passages")
    passages_all = int(exposure.get("zone_passages", 0))
    rate_ped = exposure.get("pedestrian_rate_per_1000")
    rate_tw = exposure.get("two_wheeler_rate_per_1000")

    e1, e2, e3 = st.columns(3)
    with e1:
        kpi_card(
            "Overall Rate / 1,000 Passages",
            f"{rate_all:.1f}" if rate_all is not None else "N/A",
            f"{len(events)} candidates ÷ {passages_all} zone passages",
            tone="blue",
        )
    with e2:
        kpi_card(
            "Pedestrian Rate / 1,000 Passages",
            f"{rate_ped:.1f}" if rate_ped is not None else "N/A",
            f"{int(exposure.get('pedestrian_candidates', 0))} ÷ {int(exposure.get('pedestrian_passages', 0))} ped passages",
            tone="amber",
        )
    with e3:
        kpi_card(
            "Two-Wheeler Rate / 1,000 Passages",
            f"{rate_tw:.1f}" if rate_tw is not None else "N/A",
            f"{int(exposure.get('two_wheeler_candidates', 0))} ÷ {int(exposure.get('two_wheeler_passages', 0))} 2W passages",
            tone="amber",
        )
    st.caption(f"ℹ️ {EXPOSURE_DISCLAIMER}")

    # Row 3: Charts (Pairs + Over Time)
    c_left, c_right = st.columns(2)
    with c_left:
        if events:
            df_ev = pd.DataFrame(events)
            pair_counts = df_ev["pair_category"].value_counts().reset_index()
            pair_counts.columns = ["Pair Category", "Count"]
            fig_pair = px.bar(
                pair_counts.sort_values("Count"),
                x="Count",
                y="Pair Category",
                orientation="h",
                color_discrete_sequence=[THEME_COLORS["accent_blue"]],
            )
            style_plotly_fig(fig_pair, "Potential Conflict Candidates by Road-User Pair", height=320)
            st.plotly_chart(fig_pair, use_container_width=True)
        else:
            empty_state("No Conflict Candidates", "Zero candidate pairs met the configured PET screening threshold.")

    with c_right:
        if events:
            df_ev = pd.DataFrame(events)
            dur = max(float(cfg.get("processed_duration_sec", 10.0)), 1.0)
            bin_size = max(5.0, round(dur / 12.0))
            df_ev["time_bin_start"] = (df_ev["event_timestamp"] // bin_size) * bin_size
            grouped = df_ev.groupby("time_bin_start").size().reset_index(name="Candidates")
            fig_time = go.Figure(
                go.Scatter(
                    x=grouped["time_bin_start"],
                    y=grouped["Candidates"],
                    mode="lines+markers",
                    line=dict(color=THEME_COLORS["accent_cyan"], width=2.5),
                    marker=dict(size=7, color=THEME_COLORS["accent_blue"]),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.12)",
                )
            )
            fig_time.update_xaxes(title_text=f"Video Time (seconds, {int(bin_size)}s bins)")
            fig_time.update_yaxes(title_text="Candidate Count", dtick=1)
            style_plotly_fig(fig_time, "Potential Conflict Candidates Over Time", height=320)
            st.plotly_chart(fig_time, use_container_width=True)
        else:
            empty_state("No Temporal Events", "No candidates to plot over the observation timeline.")

    # Row 4: Charts (PET Distribution + Road-User Category Distribution)
    c_left2, c_right2 = st.columns(2)
    with c_left2:
        non_ov = [float(e["pet_seconds"]) for e in events if not e.get("is_overlap") and e.get("pet_seconds") is not None]
        if non_ov:
            fig_pet = px.histogram(
                pd.DataFrame({"PET (s)": non_ov}),
                x="PET (s)",
                nbins=min(15, max(5, len(non_ov))),
                color_discrete_sequence=[THEME_COLORS["accent_cyan"]],
            )
            thr = float(cfg.get("pet_threshold_sec", 3.0))
            fig_pet.add_vline(
                x=thr,
                line_dash="dash",
                line_color=THEME_COLORS["status_red"],
                annotation_text=f"Threshold {thr:.1f}s",
                annotation_font_color="#FCA5A5",
            )
            fig_pet.update_yaxes(title_text="Candidate Count")
            style_plotly_fig(fig_pet, "PET Distribution (Non-Overlapping Events)", height=320)
            st.plotly_chart(fig_pet, use_container_width=True)
            st.caption(f"ℹ️ {THRESHOLD_DISCLAIMER}")
        else:
            empty_state(
                "No Non-Overlapping PET Values",
                (
                    f"Detected {pet_summary['overlap_count']} simultaneous occupancy event(s), "
                    "which are tracked separately from non-overlapping PET gaps."
                ),
            )

    with c_right2:
        unique_by_cls = stats.get("unique_by_class") or {}
        if unique_by_cls:
            rows = [{"Class": display_class(k), "Unique Track IDs": v} for k, v in unique_by_cls.items()]
            df_cls = pd.DataFrame(rows).sort_values("Unique Track IDs", ascending=False)
            fig_cls = px.bar(
                df_cls,
                x="Class",
                y="Unique Track IDs",
                color="Class",
                color_discrete_sequence=[
                    "#3B82F6",
                    "#38BDF8",
                    "#F59E0B",
                    "#22C55E",
                    "#EF4444",
                    "#A78BFA",
                    "#14B8A6",
                ],
            )
            fig_cls.update_layout(showlegend=False)
            style_plotly_fig(fig_cls, "Detected Road-User Category Distribution", height=320)
            st.plotly_chart(fig_cls, use_container_width=True)
        else:
            empty_state("No Road Users Detected", "No supported objects were detected above the confidence threshold.")

    # Row 5: Trajectory-density heatmap + Conflict-zone visualisation
    h_left, h_right = st.columns(2)
    frame_path = session.get("preview_frame_path")
    bg_bgr = cv2.imread(str(frame_path)) if frame_path and Path(frame_path).exists() else None
    vw = int(meta.get("width", 640)) or 640
    vh = int(meta.get("height", 360)) or 360
    zone_dict = cfg.get("conflict_zone")
    zone_obj = ConflictZone.from_dict(zone_dict) if zone_dict else None

    with h_left:
        trajs = session.get("trajectories") or {}
        pts = extract_trajectory_points(trajs)
        hm_bgr = render_heatmap_overlay(
            bg_bgr,
            pts,
            vw,
            vh,
            colormap=cv2.COLORMAP_VIRIDIS,
            zone=zone_obj,
            title=f"Trajectory Density (Ordinary Traffic, n={len(pts)} pts)",
        )
        st.image(cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.caption("Ordinary movement density across all tracked road users (distinct from conflict-candidate heatmaps).")

    with h_right:
        if bg_bgr is not None and zone_obj is not None:
            zone_img = draw_conflict_zone(
                bg_bgr, zone_obj, color_bgr=(246, 130, 59), alpha=0.22, thickness=3, label="Configured Conflict Zone"
            )
            st.image(cv2.cvtColor(zone_img, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(
                f"Zone: x={zone_obj.x}, y={zone_obj.y}, width={zone_obj.width}px, height={zone_obj.height}px "
                f"(frame {vw}×{vh}px)."
            )
        else:
            empty_state("Reference Frame Unavailable", "No preview frame stored for this session.")

    # Quick scientific honesty footer
    st.caption(f"Calibration limitation: {CALIBRATION_LIMITATION}")
