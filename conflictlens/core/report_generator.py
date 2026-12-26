"""Report generation: ReportLab PDF report, CSV event/stats exports, and JSON summary."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from xml.sax.saxutils import escape as xml_escape

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    APP_NAME,
    APP_TITLE,
    AUDIT_LABEL,
    CALIBRATION_LIMITATION,
    CANDIDATE_LABEL,
    EXPOSURE_DISCLAIMER,
    HACKATHON_NAME,
    INDIAN_TRAFFIC_CLASS_NOTE,
    REPORTS_DIR,
    THRESHOLD_DISCLAIMER,
)
from core.conflict_zone import ConflictZone
from core.heatmap_generator import extract_event_points, extract_trajectory_points, render_heatmap_overlay
from core.pet_analyzer import display_class, summarize_pet_values
from core.recommendation_engine import generate_audit_recommendations

# Palette matching ConflictLens dark-navy branding adapted for crisp printable PDFs.
_NAVY = colors.HexColor("#0F1E36")
_BLUE = colors.HexColor("#2563EB")
_SLATE = colors.HexColor("#475569")
_LIGHT_BG = colors.HexColor("#F1F5F9")
_BORDER = colors.HexColor("#CBD5E1")
_WARN_BG = colors.HexColor("#FEF3C7")
_WARN_TXT = colors.HexColor("#92400E")


def export_events_csv(events: Sequence[Dict[str, Any]], output_path: Path) -> Path:
    """Export all potential conflict candidates to a structured CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "event_id",
        "label",
        "event_timestamp",
        "pair_category",
        "movement_type",
        "event_type",
        "pet_seconds",
        "overlap_duration_sec",
        "track_id_first",
        "class_first",
        "confidence_first",
        "track_id_second",
        "class_second",
        "confidence_second",
        "first_entry_time",
        "first_exit_time",
        "second_entry_time",
        "second_exit_time",
        "involves_pedestrian",
        "involves_two_wheeler",
        "is_low_confidence",
        "reliability_flags",
        "review_status",
        "review_notes",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            flags = ev.get("reliability_flags") or []
            writer.writerow(
                {
                    "event_id": ev.get("event_id", ""),
                    "label": CANDIDATE_LABEL,
                    "event_timestamp": ev.get("event_timestamp", ""),
                    "pair_category": ev.get("pair_category", ""),
                    "movement_type": ev.get("movement_type", ""),
                    "event_type": ev.get("event_type", ""),
                    "pet_seconds": "" if ev.get("pet_seconds") is None else ev.get("pet_seconds"),
                    "overlap_duration_sec": ev.get("overlap_duration_sec", 0.0),
                    "track_id_first": ev.get("track_id_first", ""),
                    "class_first": ev.get("class_first", ""),
                    "confidence_first": ev.get("confidence_first", ""),
                    "track_id_second": ev.get("track_id_second", ""),
                    "class_second": ev.get("class_second", ""),
                    "confidence_second": ev.get("confidence_second", ""),
                    "first_entry_time": ev.get("first_entry_time", ""),
                    "first_exit_time": ev.get("first_exit_time", ""),
                    "second_entry_time": ev.get("second_entry_time", ""),
                    "second_exit_time": ev.get("second_exit_time", ""),
                    "involves_pedestrian": bool(ev.get("involves_pedestrian", False)),
                    "involves_two_wheeler": bool(ev.get("involves_two_wheeler", False)),
                    "is_low_confidence": bool(ev.get("is_low_confidence", False)),
                    "reliability_flags": "; ".join(flags) if isinstance(flags, list) else str(flags),
                    "review_status": ev.get("review_status", "Needs Review"),
                    "review_notes": ev.get("review_notes", ""),
                }
            )
    return output_path


def export_road_user_stats_csv(session: Dict[str, Any], output_path: Path) -> Path:
    """Export road-user counts, zone passages, and mean confidence per category to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = session.get("stats") or {}
    exposure = session.get("exposure") or {}
    unique_by_cls = stats.get("unique_by_class") or {}
    passages_by_cls = exposure.get("passages_by_class") or {}
    mean_conf_by_cls = stats.get("mean_confidence_by_class") or {}

    all_classes = sorted(set(unique_by_cls.keys()) | set(passages_by_cls.keys()))
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "class_name",
                "display_name",
                "unique_tracked_users",
                "detected_zone_passages",
                "mean_detection_confidence",
            ],
        )
        writer.writeheader()
        for cls in all_classes:
            writer.writerow(
                {
                    "class_name": cls,
                    "display_name": display_class(cls),
                    "unique_tracked_users": unique_by_cls.get(cls, 0),
                    "detected_zone_passages": passages_by_cls.get(cls, 0),
                    "mean_detection_confidence": mean_conf_by_cls.get(cls, ""),
                }
            )
    return output_path


def export_summary_json(
    session: Dict[str, Any],
    events: Sequence[Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Export a clean JSON analysis summary excluding bloated raw trajectory arrays."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exposure = session.get("exposure") or {}
    recs = generate_audit_recommendations(events, zone_passages=int(exposure.get("zone_passages", 0)))
    pet_summary = summarize_pet_values(events)

    payload = {
        "project": APP_NAME,
        "title": APP_TITLE,
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "session_id": session.get("session_id"),
        "session_name": session.get("session_name"),
        "analysis_date": session.get("created_at"),
        "video_metadata": session.get("video_metadata"),
        "model_info": session.get("model_info"),
        "configuration": session.get("config"),
        "statistics": session.get("stats"),
        "exposure_metrics": exposure,
        "pet_summary": pet_summary,
        "candidate_label": CANDIDATE_LABEL,
        "events_count": len(events),
        "review_breakdown": {
            "Confirmed": sum(1 for e in events if e.get("review_status") == "Confirmed"),
            "Rejected": sum(1 for e in events if e.get("review_status") == "Rejected"),
            "Needs Review": sum(1 for e in events if e.get("review_status", "Needs Review") == "Needs Review"),
        },
        "events": [
            {k: v for k, v in ev.items() if k not in ("trajectory_first", "trajectory_second")}
            for ev in events
        ],
        "suggested_audit_checks": [r.to_dict() for r in recs],
        "limitations": {
            "calibration": CALIBRATION_LIMITATION,
            "pet_threshold": THRESHOLD_DISCLAIMER,
            "exposure": EXPOSURE_DISCLAIMER,
            "indian_traffic_classes": INDIAN_TRAFFIC_CLASS_NOTE,
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _fig_to_png_buf(fig: plt.Figure) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_pairs(events: Sequence[Dict[str, Any]]) -> Optional[io.BytesIO]:
    if not events:
        return None
    counts: Dict[str, int] = {}
    for ev in events:
        cat = str(ev.get("pair_category", "Unknown"))
        counts[cat] = counts.get(cat, 0) + 1
    items = sorted(counts.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh(labels, vals, color="#2563EB")
    ax.set_title("Potential Conflict Candidates by Road-User Pair", fontsize=10, fontweight="bold", color="#0F1E36")
    ax.set_xlabel("Candidate Count (Human Verification Required)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _fig_to_png_buf(fig)


def _chart_pet_hist(events: Sequence[Dict[str, Any]], threshold_sec: float) -> Optional[io.BytesIO]:
    pets = [float(e["pet_seconds"]) for e in events if not e.get("is_overlap") and e.get("pet_seconds") is not None]
    if not pets:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    bins = max(5, min(16, len(pets)))
    ax.hist(pets, bins=bins, color="#0284C7", edgecolor="white", alpha=0.9)
    ax.axvline(threshold_sec, color="#EF4444", linestyle="--", linewidth=1.4, label=f"Screening threshold ({threshold_sec:.2f}s)")
    ax.set_title("Distribution of Non-Overlapping PET Values", fontsize=10, fontweight="bold", color="#0F1E36")
    ax.set_xlabel("Approximate Zone-Based PET (seconds)", fontsize=8)
    ax.set_ylabel("Candidate Count", fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _fig_to_png_buf(fig)


def _chart_road_users(unique_by_class: Dict[str, int]) -> Optional[io.BytesIO]:
    if not unique_by_class:
        return None
    items = sorted(unique_by_class.items(), key=lambda kv: -kv[1])
    labels = [display_class(k) for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(labels, vals, color="#0F1E36")
    ax.set_title("Unique Tracked Road Users by Detected Class", fontsize=10, fontweight="bold", color="#0F1E36")
    ax.set_ylabel("Unique Track IDs", fontsize=8)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _fig_to_png_buf(fig)


def _bgr_to_png_buf(img_bgr: np.ndarray) -> io.BytesIO:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.imshow(rgb)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_report(
    session: Dict[str, Any],
    events: Sequence[Dict[str, Any]],
    output_path: Optional[Path] = None,
) -> Path:
    """Generate a professional ReportLab PDF analysis report from real session data."""
    session_id = str(session.get("session_id", "session"))
    if output_path is None:
        output_path = REPORTS_DIR / f"{session_id}_report.pdf"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = session.get("video_metadata") or {}
    cfg = session.get("config") or {}
    stats = session.get("stats") or {}
    exposure = session.get("exposure") or {}
    model_info = session.get("model_info") or {}
    pet_summary = summarize_pet_values(events)
    recs = generate_audit_recommendations(events, zone_passages=int(exposure.get("zone_passages", 0)))

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"{APP_NAME} Safety Screening Report – {session_id}",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("CLTitle", parent=styles["Title"], fontSize=20, textColor=_NAVY, spaceAfter=4, alignment=0)
    s_sub = ParagraphStyle("CLSub", parent=styles["Normal"], fontSize=9.5, textColor=_SLATE, spaceAfter=10)
    s_h2 = ParagraphStyle("CLH2", parent=styles["Heading2"], fontSize=12.5, textColor=_NAVY, spaceBefore=12, spaceAfter=5)
    s_body = ParagraphStyle("CLBody", parent=styles["Normal"], fontSize=8.7, textColor=colors.HexColor("#1E293B"), leading=12.5)
    s_warn = ParagraphStyle("CLWarn", parent=styles["Normal"], fontSize=8.1, textColor=_WARN_TXT, leading=11.5)
    s_small = ParagraphStyle("CLSmall", parent=styles["Normal"], fontSize=7.5, textColor=_SLATE, leading=10)

    def _styled_table(rows: List[List[str]], col_widths: List[float]) -> Table:
        tbl = Table(rows, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8.2),
                    ("FONTSIZE", (0, 1), (-1, -1), 8.0),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.35, _BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    story: List[Any] = []

    # Header
    story.append(Paragraph(f"{APP_NAME} — Road Safety Screening Report", s_title))
    story.append(Paragraph(f"{APP_TITLE}<br/>{HACKATHON_NAME}", s_sub))

    # Warning banner
    warn_tbl = Table([[Paragraph(f"<b>IMPORTANT:</b> {CANDIDATE_LABEL}. {CALIBRATION_LIMITATION}", s_warn)]], colWidths=[17.8 * cm])
    warn_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#F59E0B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(warn_tbl)
    story.append(Spacer(1, 8))

    # 1. Session, Video & Model Information
    story.append(Paragraph("1. Session, Video & Model Information", s_h2))
    info_rows = [
        ["Field", "Value", "Field", "Value"],
        ["Session ID", xml_escape(str(session_id)), "Analysis Date (UTC)", xml_escape(str(session.get("created_at", "N/A")))],
        ["Session Label", xml_escape(str(session.get("session_name", "N/A"))), "Source Filename", xml_escape(str(meta.get("filename", "N/A")))],
        ["Resolution", f"{meta.get('width', 0)} × {meta.get('height', 0)} px", "Source FPS", f"{meta.get('fps', 0)} fps"],
        ["Video Duration", f"{meta.get('duration_sec', 0)} s", "Analysed Duration", f"{cfg.get('processed_duration_sec', 0)} s"],
        ["Detection Model", str(model_info.get("model_name", cfg.get("model_name", "N/A"))), "Ultralytics Version", str(model_info.get("ultralytics_version", "N/A"))],
        ["Tracker", "ByteTrack", "Inference Device", str(model_info.get("device", cfg.get("device", "N/A")))],
        ["Confidence Threshold", f"{cfg.get('confidence', 0):.2f}", "Frame Skip Interval", f"Every {cfg.get('frame_skip', 1)} frame(s)"],
        ["PET Screening Threshold", f"{cfg.get('pet_threshold_sec', 0):.2f} s", "Processing Resolution", f"{cfg.get('imgsz', 0)} px"],
    ]
    story.append(_styled_table(info_rows, [3.8 * cm, 5.1 * cm, 4.0 * cm, 4.9 * cm]))

    # 2. Road-User & Conflict Summary KPIs
    story.append(Paragraph("2. Road-User Statistics & Potential Conflict Summary", s_h2))
    rate_val = exposure.get("rate_per_1000_passages")
    rate_str = f"{rate_val:.2f}" if rate_val is not None else "N/A (0 passages)"
    med_pet = pet_summary.get("median_pet")
    med_pet_str = f"{med_pet:.3f} s" if med_pet is not None else "N/A"

    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Unique Road Users Detected", str(stats.get("unique_road_users", 0)), "Potential Conflict Candidates", str(len(events))],
        ["Detected Zone Passages (Exposure)", str(exposure.get("zone_passages", 0)), "Pedestrian-Involved Candidates", str(stats.get("pedestrian_candidates", 0))],
        ["Candidates / 1,000 Passages", rate_str, "Two-Wheeler-Involved Candidates", str(stats.get("two_wheeler_candidates", 0))],
        ["Median PET (Non-Overlapping)", med_pet_str, "Simultaneous Occupancy Events", str(pet_summary.get("overlap_count", 0))],
        ["Human Review: Confirmed", str(sum(1 for e in events if e.get("review_status") == "Confirmed")), "Human Review: Rejected", str(sum(1 for e in events if e.get("review_status") == "Rejected"))],
        ["Human Review: Needs Review", str(sum(1 for e in events if e.get("review_status", "Needs Review") == "Needs Review")), "Low-Confidence Candidates", str(stats.get("low_confidence_events", 0))],
    ]
    story.append(_styled_table(kpi_rows, [5.4 * cm, 3.5 * cm, 5.4 * cm, 3.5 * cm]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>Exposure note:</b> {EXPOSURE_DISCLAIMER}", s_small))

    # Class breakdown table
    unique_by_cls = stats.get("unique_by_class") or {}
    passages_by_cls = exposure.get("passages_by_class") or {}
    if unique_by_cls:
        story.append(Spacer(1, 6))
        cls_rows = [["Road-User Class", "Unique Tracked Users", "Zone Passages", "Mean Confidence"]]
        mean_conf = stats.get("mean_confidence_by_class") or {}
        for cls, cnt in sorted(unique_by_cls.items(), key=lambda kv: -kv[1]):
            cls_rows.append(
                [
                    display_class(cls),
                    str(cnt),
                    str(passages_by_cls.get(cls, 0)),
                    f"{mean_conf[cls]:.2f}" if cls in mean_conf else "—",
                ]
            )
        story.append(_styled_table(cls_rows, [5.5 * cm, 4.1 * cm, 4.1 * cm, 4.1 * cm]))

    # 3. PET Analysis & Visual Charts
    story.append(Paragraph("3. PET Analysis & Distribution Charts", s_h2))
    pet_rows = [
        ["Non-Overlapping Events", "Simultaneous Overlaps", "Min PET (s)", "Median PET (s)", "P25–P75 PET (s)", "Max PET (s)"],
        [
            str(pet_summary["non_overlap_count"]),
            str(pet_summary["overlap_count"]),
            f"{pet_summary['min_pet']:.3f}" if pet_summary["min_pet"] is not None else "N/A",
            f"{pet_summary['median_pet']:.3f}" if pet_summary["median_pet"] is not None else "N/A",
            (
                f"{pet_summary['p25_pet']:.3f} – {pet_summary['p75_pet']:.3f}"
                if pet_summary["p25_pet"] is not None
                else "N/A"
            ),
            f"{pet_summary['max_pet']:.3f}" if pet_summary["max_pet"] is not None else "N/A",
        ],
    ]
    story.append(_styled_table(pet_rows, [3.0 * cm, 3.0 * cm, 2.5 * cm, 2.8 * cm, 3.7 * cm, 2.8 * cm]))
    story.append(Spacer(1, 6))

    c_users = _chart_road_users(unique_by_cls)
    if c_users:
        story.append(RLImage(c_users, width=15.5 * cm, height=6.3 * cm))
        story.append(Spacer(1, 4))

    c_pairs = _chart_pairs(events)
    if c_pairs:
        story.append(RLImage(c_pairs, width=15.5 * cm, height=6.6 * cm))
        story.append(Spacer(1, 4))

    c_pet = _chart_pet_hist(events, float(cfg.get("pet_threshold_sec", 3.0)))
    if c_pet:
        story.append(RLImage(c_pet, width=15.5 * cm, height=6.4 * cm))

    # 4. Heatmaps & Event Table
    story.append(PageBreak())
    story.append(Paragraph("4. Spatial Density & Candidate Heatmaps", s_h2))
    frame_path = session.get("preview_frame_path")
    bg_bgr = cv2.imread(str(frame_path)) if frame_path and Path(frame_path).exists() else None
    vw = int(meta.get("width", 640)) or 640
    vh = int(meta.get("height", 360)) or 360
    zone_dict = cfg.get("conflict_zone")
    zone_obj = ConflictZone.from_dict(zone_dict) if zone_dict else None

    trajectories = session.get("trajectories") or {}
    traj_pts = extract_trajectory_points(trajectories)
    ev_pts = extract_event_points(events, "all")

    hm_traffic = render_heatmap_overlay(
        bg_bgr, traj_pts, vw, vh, colormap=cv2.COLORMAP_VIRIDIS, zone=zone_obj, title="Traffic Trajectory Density (All Road Users)"
    )
    hm_conflict = render_heatmap_overlay(
        bg_bgr, ev_pts, vw, vh, colormap=cv2.COLORMAP_INFERNO, zone=zone_obj, title="Potential Conflict Candidates (All Pairs)", draw_markers=True
    )
    story.append(RLImage(_bgr_to_png_buf(hm_traffic), width=15.5 * cm, height=8.4 * cm))
    story.append(Spacer(1, 4))
    story.append(RLImage(_bgr_to_png_buf(hm_conflict), width=15.5 * cm, height=8.4 * cm))

    # 5. Candidate Event Log (top 25 in PDF; full log in CSV)
    story.append(Paragraph("5. Potential Conflict Candidate Log (Human Verification Required)", s_h2))
    if not events:
        story.append(Paragraph("No potential conflict candidates met the configured screening criteria in this session.", s_body))
    else:
        ev_rows = [["Event ID", "Time (s)", "Pair Category", "Movement", "PET / Overlap", "Min Conf", "Review Status"]]
        for ev in events[:25]:
            pet_str = (
                f"Overlap {ev.get('overlap_duration_sec', 0):.2f}s"
                if ev.get("is_overlap")
                else f"PET {ev.get('pet_seconds', 0):.2f}s"
            )
            ev_rows.append(
                [
                    str(ev.get("event_id", "")),
                    f"{ev.get('event_timestamp', 0):.2f}",
                    str(ev.get("pair_category", "")),
                    str(ev.get("movement_type", "")),
                    pet_str,
                    f"{ev.get('min_confidence', 0):.2f}",
                    str(ev.get("review_status", "Needs Review")),
                ]
            )
        story.append(_styled_table(ev_rows, [2.7 * cm, 1.6 * cm, 3.6 * cm, 2.2 * cm, 2.9 * cm, 1.8 * cm, 3.0 * cm]))
        if len(events) > 25:
            story.append(Paragraph(f"Showing first 25 of {len(events)} candidates. Export the CSV file for the complete event log.", s_small))

    # 6. Suggested Safety Audit Checks
    story.append(Paragraph(f"6. {AUDIT_LABEL}", s_h2))
    if not recs:
        story.append(Paragraph("No rule-based safety-audit checks were triggered by the observed candidates.", s_body))
    else:
        for r in recs:
            checks_html = "<br/>".join(f"• {xml_escape(c)}" for c in r.audit_checks)
            story.append(
                Paragraph(
                    f"<b>{xml_escape(r.category)}</b> [{xml_escape(r.priority)} | {xml_escape(r.rule_id)}] — {xml_escape(r.trigger_summary)}<br/>{checks_html}",
                    s_body,
                )
            )
            story.append(Spacer(1, 5))

    # 7. Scientific Limitations & Notes
    story.append(Paragraph("7. Limitations, Verification Notes & Privacy", s_h2))
    limitations = [
        f"<b>No crash prediction or physical speed:</b> {CALIBRATION_LIMITATION}",
        f"<b>PET threshold caveat:</b> {THRESHOLD_DISCLAIMER}",
        f"<b>Exposure metric caveat:</b> {EXPOSURE_DISCLAIMER}",
        f"<b>Supported object classes:</b> {INDIAN_TRAFFIC_CLASS_NOTE}",
        "<b>Environmental & tracking limits:</b> Occlusion, poor lighting, rain, glare, low mounting height, or frame skipping can cause missed detections or track ID switches.",
        "<b>Privacy:</b> All processing runs locally on this device. ConflictLens performs no facial recognition, licence-plate reading, or individual identification.",
    ]
    for lim in limitations:
        story.append(Paragraph(f"• {lim}", s_body))
        story.append(Spacer(1, 2.5))

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"Generated locally by {APP_NAME} ({HACKATHON_NAME}) on "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.",
            s_small,
        )
    )

    doc.build(story)
    return output_path
