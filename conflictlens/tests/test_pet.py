"""SYNTHETIC unit tests for zone occupancy, PET calculations, overlap detection, and deduplication.

Note: All data in this module is strictly synthetic and exists solely to verify mathematics.
It never appears in the ConflictLens application as real road-analysis results.
"""

from __future__ import annotations

import pytest

from core.conflict_zone import ConflictZone, OccupancyInterval, ZoneOccupancyTracker, bottom_centre
from core.pet_analyzer import (
    analyze_zone_conflicts,
    calculate_interval_relation,
    classify_movement_type,
    summarize_pet_values,
)


def _make_interval(
    track_id: int,
    class_name: str,
    entry_t: float,
    exit_t: float,
    zone_id: str = "zone_1",
    conf: float = 0.85,
    pts: list[tuple[float, float, float]] | None = None,
) -> OccupancyInterval:
    points = pts or [(100.0, 100.0, entry_t), (120.0, 100.0, exit_t)]
    return OccupancyInterval(
        track_id=track_id,
        class_name=class_name,
        zone_id=zone_id,
        interval_index=0,
        entry_frame=int(entry_t * 30),
        exit_frame=int(exit_t * 30),
        entry_time=entry_t,
        exit_time=exit_t,
        entry_point=(points[0][0], points[0][1]),
        exit_point=(points[-1][0], points[-1][1]),
        confidences=[conf] * len(points),
        points_in_zone=points,
    )


def test_bottom_centre_reference_point() -> None:
    assert bottom_centre((10, 20, 50, 100)) == (30.0, 100.0)


def test_zone_entry_exit_and_grace_period() -> None:
    zone = ConflictZone(x=100, y=100, width=100, height=100)
    tracker = ZoneOccupancyTracker(zone, max_gap_sec=0.5)

    # Track 1 enters at t=1.0, stays at t=1.2, flickers outside at t=1.4, returns at t=1.6 (gap 0.4 <= 0.5)
    assert tracker.update(1, "person", (120, 60, 140, 120), 30, 1.0, 0.8) is True
    assert tracker.update(1, "person", (130, 60, 150, 130), 36, 1.2, 0.82) is True
    assert tracker.update(1, "person", (220, 60, 240, 130), 42, 1.4, 0.7) is False  # brief miss/flicker
    assert tracker.update(1, "person", (140, 60, 160, 140), 48, 1.6, 0.85) is True

    # Leaves permanently, re-enters at t=3.0 (gap 1.4 > 0.5 -> new passage)
    assert tracker.update(1, "person", (250, 60, 270, 140), 75, 2.5, 0.9) is False
    assert tracker.update(1, "person", (150, 60, 170, 150), 90, 3.0, 0.88) is True

    intervals = tracker.finalize()
    assert len(intervals) == 2
    assert intervals[0].entry_time == pytest.approx(1.0)
    assert intervals[0].exit_time == pytest.approx(1.6)
    assert intervals[0].sample_count == 3
    assert intervals[1].entry_time == pytest.approx(3.0)
    assert intervals[1].exit_time == pytest.approx(3.0)


def test_pet_calculation_both_temporal_orders() -> None:
    a = _make_interval(1, "person", entry_t=1.0, exit_t=2.5)
    b = _make_interval(2, "motorcycle", entry_t=3.7, exit_t=4.5)

    rel_ab = calculate_interval_relation(a, b)
    assert rel_ab["is_overlap"] is False
    assert rel_ab["pet_seconds"] == pytest.approx(1.2)
    assert rel_ab["first"].track_id == 1
    assert rel_ab["second"].track_id == 2

    # Opposite argument order must yield identical PET and temporal order.
    rel_ba = calculate_interval_relation(b, a)
    assert rel_ba["is_overlap"] is False
    assert rel_ba["pet_seconds"] == pytest.approx(1.2)
    assert rel_ba["first"].track_id == 1
    assert rel_ba["second"].track_id == 2


def test_simultaneous_occupancy_overlap_detected_separately() -> None:
    a = _make_interval(1, "person", entry_t=2.0, exit_t=4.0)
    b = _make_interval(2, "car", entry_t=3.2, exit_t=5.0)

    rel = calculate_interval_relation(a, b)
    assert rel["is_overlap"] is True
    assert rel["pet_seconds"] is None
    assert rel["overlap_duration_sec"] == pytest.approx(0.8)
    assert rel["event_type"] == "Simultaneous Occupancy"


def test_duplicate_event_prevention_across_multiple_passages() -> None:
    # Track 1 enters zone twice; track 2 enters once -> only ONE event for pair (1, 2), keeping closest PET (0.5s).
    iv_1a = _make_interval(1, "person", entry_t=1.0, exit_t=2.0)
    iv_1b = _make_interval(1, "person", entry_t=3.5, exit_t=4.5)
    iv_2 = _make_interval(2, "motorcycle", entry_t=5.0, exit_t=6.0)
    iv_1b.interval_index = 1

    events = analyze_zone_conflicts([iv_1a, iv_1b, iv_2], pet_threshold_sec=5.0, session_prefix="SYN")
    assert len(events) == 1
    assert events[0].event_id == "SYN-0001"
    assert events[0].pet_seconds == pytest.approx(0.5)
    assert events[0].involves_pedestrian is True
    assert events[0].involves_two_wheeler is True
    assert "Human Verification Required" in events[0].label


def test_same_category_filtered_by_default_and_included_when_enabled() -> None:
    iv_c1 = _make_interval(1, "car", entry_t=1.0, exit_t=2.0)
    iv_c2 = _make_interval(2, "car", entry_t=2.8, exit_t=3.6)

    assert len(analyze_zone_conflicts([iv_c1, iv_c2], pet_threshold_sec=3.0, include_same_category=False)) == 0
    assert len(analyze_zone_conflicts([iv_c1, iv_c2], pet_threshold_sec=3.0, include_same_category=True)) == 1


def test_pet_threshold_and_summary_statistics() -> None:
    ivs = [
        _make_interval(1, "person", 0.0, 1.0),
        _make_interval(2, "car", 1.8, 2.5),      # PET = 0.8s
        _make_interval(3, "motorcycle", 4.5, 5.2),  # vs 2: PET = 2.0s; vs 1: PET = 3.5s (filtered)
        _make_interval(4, "bus", 4.8, 6.0),      # overlaps 3 (0.4s)
    ]
    events = analyze_zone_conflicts(ivs, pet_threshold_sec=2.5, session_prefix="SYN")
    summary = summarize_pet_values(events)
    assert summary["overlap_count"] == 1
    assert summary["non_overlap_count"] == 3  # (1,2)=0.8s, (2,3)=2.0s, (2,4)=2.3s
    assert summary["min_pet"] == pytest.approx(0.8)


def test_movement_classification_geometry() -> None:
    # Crossing: horizontal vs vertical
    horiz = [(0.0, 50.0, 0.0), (20.0, 50.0, 0.2), (40.0, 50.0, 0.4), (60.0, 50.0, 0.6)]
    vert = [(30.0, 0.0, 0.0), (30.0, 20.0, 0.2), (30.0, 40.0, 0.4), (30.0, 60.0, 0.6)]
    assert classify_movement_type(horiz, vert) == "Crossing"

    # Turning: 90-degree bend
    turn = [(0.0, 0.0, 0.0), (25.0, 0.0, 0.2), (45.0, 0.0, 0.4), (45.0, 30.0, 0.6), (45.0, 55.0, 0.8)]
    assert classify_movement_type(turn, horiz) == "Turning"

    # Insufficient points -> Unclassified
    short = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.1)]
    assert classify_movement_type(short, horiz) == "Unclassified"
