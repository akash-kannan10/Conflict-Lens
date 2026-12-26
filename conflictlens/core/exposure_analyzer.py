"""Exposure-aware screening metrics and before-and-after session comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from config import (
    COMPARISON_DISCLAIMER,
    EXPOSURE_DISCLAIMER,
    PEDESTRIAN_CLASSES,
    TWO_WHEELER_CLASSES,
)
from core.conflict_zone import OccupancyInterval
from core.pet_analyzer import summarize_pet_values


def compute_exposure_metrics(
    zone_passages: int,
    candidate_count: int,
    pedestrian_passages: int = 0,
    pedestrian_candidates: int = 0,
    two_wheeler_passages: int = 0,
    two_wheeler_candidates: int = 0,
    unique_tracks_in_zone: int = 0,
    duration_sec: float = 0.0,
) -> Dict[str, Any]:
    """Calculate exposure-aware candidate conflict rate per 1,000 zone passages.

    Always preserves denominators and avoids division-by-zero when no passages occurred.
    """
    def _rate(cands: int, passages: int) -> Optional[float]:
        if passages <= 0:
            return None
        return round((float(cands) / float(passages)) * 1000.0, 2)

    total_pass = max(0, int(zone_passages))
    total_cands = max(0, int(candidate_count))
    ped_pass = max(0, int(pedestrian_passages))
    ped_cands = max(0, int(pedestrian_candidates))
    tw_pass = max(0, int(two_wheeler_passages))
    tw_cands = max(0, int(two_wheeler_candidates))

    return {
        "zone_passages": total_pass,
        "unique_tracks_in_zone": max(0, int(unique_tracks_in_zone)),
        "candidate_count": total_cands,
        "rate_per_1000_passages": _rate(total_cands, total_pass),
        "pedestrian_passages": ped_pass,
        "pedestrian_candidates": ped_cands,
        "pedestrian_rate_per_1000": _rate(ped_cands, ped_pass),
        "two_wheeler_passages": tw_pass,
        "two_wheeler_candidates": tw_cands,
        "two_wheeler_rate_per_1000": _rate(tw_cands, tw_pass),
        "observation_duration_sec": round(max(0.0, float(duration_sec)), 2),
        "passages_per_minute": (
            round((total_pass / duration_sec) * 60.0, 2) if duration_sec > 0 else None
        ),
        "metric_label": "Potential conflict candidates per 1,000 detected zone passages",
        "disclaimer": EXPOSURE_DISCLAIMER,
    }


def compute_exposure_from_intervals(
    intervals: Sequence[OccupancyInterval],
    events: Sequence[Dict[str, Any]],
    duration_sec: float = 0.0,
) -> Dict[str, Any]:
    """Compute exposure metrics directly from zone intervals and detected candidate events."""
    total_passages = len(intervals)
    unique_tracks = len({iv.track_id for iv in intervals})
    ped_passages = sum(1 for iv in intervals if iv.class_name.lower() in PEDESTRIAN_CLASSES)
    tw_passages = sum(1 for iv in intervals if iv.class_name.lower() in TWO_WHEELER_CLASSES)

    total_cands = len(events)
    ped_cands = sum(1 for e in events if e.get("involves_pedestrian"))
    tw_cands = sum(1 for e in events if e.get("involves_two_wheeler"))

    metrics = compute_exposure_metrics(
        zone_passages=total_passages,
        candidate_count=total_cands,
        pedestrian_passages=ped_passages,
        pedestrian_candidates=ped_cands,
        two_wheeler_passages=tw_passages,
        two_wheeler_candidates=tw_cands,
        unique_tracks_in_zone=unique_tracks,
        duration_sec=duration_sec,
    )

    # Category-level passage breakdown
    by_class: Dict[str, int] = {}
    for iv in intervals:
        key = iv.class_name.lower()
        by_class[key] = by_class.get(key, 0) + 1
    metrics["passages_by_class"] = by_class
    return metrics


def _percent_change(before: Optional[float], after: Optional[float]) -> Optional[float]:
    """Compute percentage difference ((after - before) / before) * 100 when valid."""
    if before is None or after is None:
        return None
    if before == 0:
        return None
    return round(((float(after) - float(before)) / float(before)) * 100.0, 2)


def _extract_session_metrics(session: Dict[str, Any], events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    stats = session.get("stats") or {}
    exposure = session.get("exposure") or {}
    pet_summary = summarize_pet_values(events)

    zone_passages = int(exposure.get("zone_passages", stats.get("zone_passages", 0)))
    candidates = len(events) if events is not None else int(stats.get("conflict_candidates", 0))
    rate = exposure.get("rate_per_1000_passages")
    if rate is None and zone_passages > 0:
        rate = round((candidates / zone_passages) * 1000.0, 2)

    ped_cands = sum(1 for e in events if e.get("involves_pedestrian"))
    tw_cands = sum(1 for e in events if e.get("involves_two_wheeler"))

    pair_counts: Dict[str, int] = {}
    for e in events:
        cat = str(e.get("pair_category", "Unknown"))
        pair_counts[cat] = pair_counts.get(cat, 0) + 1

    meta = session.get("video_metadata") or {}
    cfg = session.get("config") or {}
    zone = cfg.get("conflict_zone") or {}

    return {
        "session_id": session.get("session_id", ""),
        "label": session.get("session_name") or meta.get("filename") or session.get("session_id", ""),
        "duration_sec": float(cfg.get("processed_duration_sec", meta.get("duration_sec", 0.0))),
        "resolution": (int(meta.get("width", 0)), int(meta.get("height", 0))),
        "fps": float(meta.get("fps", 0.0)),
        "frame_skip": int(cfg.get("frame_skip", 1)),
        "pet_threshold_sec": float(cfg.get("pet_threshold_sec", 0.0)),
        "zone": zone,
        "zone_passages": zone_passages,
        "conflict_candidates": candidates,
        "rate_per_1000": rate,
        "median_pet": pet_summary["median_pet"],
        "overlap_count": pet_summary["overlap_count"],
        "pedestrian_candidates": ped_cands,
        "two_wheeler_candidates": tw_cands,
        "pair_counts": pair_counts,
        "unique_road_users": int(stats.get("unique_road_users", 0)),
        "confidence_threshold": float(cfg.get("confidence", 0.0)),
        "model_name": str(cfg.get("model_name", "unknown")),
    }


def compare_sessions(
    session_a: Dict[str, Any],
    events_a: Sequence[Dict[str, Any]],
    session_b: Dict[str, Any],
    events_b: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare a baseline ('Before') session against a follow-up ('After') session.

    Returns side-by-side metrics, absolute & percentage differences (where valid),
    category distribution comparison, and observational confounding warnings.
    """
    m_a = _extract_session_metrics(session_a, events_a)
    m_b = _extract_session_metrics(session_b, events_b)

    warnings: List[str] = []

    # Duration mismatch (> 20%)
    dur_a, dur_b = m_a["duration_sec"], m_b["duration_sec"]
    if dur_a > 0 and dur_b > 0:
        ratio = abs(dur_b - dur_a) / max(dur_a, dur_b)
        if ratio > 0.20:
            warnings.append(
                f"Observation durations differ noticeably ({dur_a:.1f}s vs {dur_b:.1f}s). "
                "Raw counts should not be compared directly without exposure normalization."
            )

    # Resolution / viewpoint mismatch
    if m_a["resolution"] != m_b["resolution"]:
        warnings.append(
            f"Video resolutions differ ({m_a['resolution'][0]}×{m_a['resolution'][1]} vs "
            f"{m_b['resolution'][0]}×{m_b['resolution'][1]}). Camera viewpoint or scale may differ."
        )

    # Conflict zone geometry mismatch
    za, zb = m_a["zone"], m_b["zone"]
    if za and zb:
        wa, ha = max(1, m_a["resolution"][0]), max(1, m_a["resolution"][1])
        wb, hb = max(1, m_b["resolution"][0]), max(1, m_b["resolution"][1])
        norm_diffs = [
            abs(float(za.get("x", 0)) / wa - float(zb.get("x", 0)) / wb),
            abs(float(za.get("y", 0)) / ha - float(zb.get("y", 0)) / hb),
            abs(float(za.get("width", 0)) / wa - float(zb.get("width", 0)) / wb),
            abs(float(za.get("height", 0)) / ha - float(zb.get("height", 0)) / hb),
        ]
        if max(norm_diffs) > 0.05:
            warnings.append(
                "Configured conflict zones differ by more than 5% of frame dimensions. "
                "Exposure denominators and PET intervals may not represent the same road area."
            )

    # Configuration differences
    if abs(m_a["pet_threshold_sec"] - m_b["pet_threshold_sec"]) > 1e-3:
        warnings.append(
            f"PET screening thresholds differ ({m_a['pet_threshold_sec']}s vs {m_b['pet_threshold_sec']}s)."
        )
    if abs(m_a["confidence_threshold"] - m_b["confidence_threshold"]) > 1e-3:
        warnings.append(
            f"Detection confidence thresholds differ ({m_a['confidence_threshold']} vs {m_b['confidence_threshold']})."
        )
    if m_a["frame_skip"] != m_b["frame_skip"]:
        warnings.append(
            f"Frame sampling intervals differ (every {m_a['frame_skip']} vs every {m_b['frame_skip']} frames)."
        )
    if m_a["model_name"] != m_b["model_name"]:
        warnings.append(
            f"Different detection models were used ({m_a['model_name']} vs {m_b['model_name']})."
        )

    # Traffic volume difference (> 25%)
    if m_a["zone_passages"] > 0 and m_b["zone_passages"] > 0:
        vol_diff = abs(m_b["zone_passages"] - m_a["zone_passages"]) / max(m_a["zone_passages"], m_b["zone_passages"])
        if vol_diff > 0.25:
            warnings.append(
                f"Detected traffic volume differs substantially ({m_a['zone_passages']} vs "
                f"{m_b['zone_passages']} passages). Changes in conflict rate may reflect traffic flow rather than an intervention."
            )

    if m_a["zone_passages"] == 0 or m_b["zone_passages"] == 0:
        warnings.append(
            "At least one session has zero detected zone passages; candidate conflict rates cannot be compared."
        )

    metric_specs = [
        ("Detected Zone Passages", "zone_passages", "count"),
        ("Potential Conflict Candidates", "conflict_candidates", "count"),
        ("Candidates per 1,000 Zone Passages", "rate_per_1000", "rate"),
        ("Median PET (s, non-overlapping)", "median_pet", "seconds"),
        ("Simultaneous Occupancy Events", "overlap_count", "count"),
        ("Pedestrian-Involved Candidates", "pedestrian_candidates", "count"),
        ("Two-Wheeler-Involved Candidates", "two_wheeler_candidates", "count"),
    ]

    rows: List[Dict[str, Any]] = []
    for label, key, unit in metric_specs:
        vb = m_a[key]
        va = m_b[key]
        abs_diff: Optional[float] = None
        if vb is not None and va is not None:
            abs_diff = round(float(va) - float(vb), 3)
        rows.append(
            {
                "metric": label,
                "unit": unit,
                "before": vb,
                "after": va,
                "abs_change": abs_diff,
                "pct_change": _percent_change(vb, va),
            }
        )

    all_categories = sorted(set(m_a["pair_counts"].keys()) | set(m_b["pair_counts"].keys()))
    category_rows: List[Dict[str, Any]] = []
    for cat in all_categories:
        cb = m_a["pair_counts"].get(cat, 0)
        ca = m_b["pair_counts"].get(cat, 0)
        category_rows.append(
            {
                "pair_category": cat,
                "before": cb,
                "after": ca,
                "abs_change": ca - cb,
                "pct_change": _percent_change(cb, ca),
            }
        )

    return {
        "before": m_a,
        "after": m_b,
        "metrics": rows,
        "categories": category_rows,
        "warnings": warnings,
        "disclaimer": COMPARISON_DISCLAIMER,
    }
