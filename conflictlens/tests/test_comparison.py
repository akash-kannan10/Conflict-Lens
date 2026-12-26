"""SYNTHETIC unit tests for before-and-after session comparison and SQLite persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.exposure_analyzer import compare_sessions
from core.session_manager import SessionManager


def test_compare_sessions_percent_deltas_and_warnings() -> None:
    sess_a = {
        "session_id": "SYN-A",
        "session_name": "Baseline Synthetic",
        "video_metadata": {"width": 1280, "height": 720, "fps": 30.0, "duration_sec": 60.0},
        "config": {
            "processed_duration_sec": 60.0,
            "pet_threshold_sec": 3.0,
            "confidence": 0.3,
            "frame_skip": 2,
            "model_name": "yolo26n.pt",
            "conflict_zone": {"x": 200, "y": 200, "width": 400, "height": 250},
        },
        "stats": {"unique_road_users": 40, "zone_passages": 100},
        "exposure": {"zone_passages": 100, "rate_per_1000_passages": 40.0},
    }
    events_a = [
        {"pair_category": "Pedestrian–Car", "involves_pedestrian": True, "involves_two_wheeler": False, "is_overlap": False, "pet_seconds": 1.0},
        {"pair_category": "Pedestrian–Car", "involves_pedestrian": True, "involves_two_wheeler": False, "is_overlap": False, "pet_seconds": 1.5},
        {"pair_category": "Motorcycle–Car", "involves_pedestrian": False, "involves_two_wheeler": True, "is_overlap": False, "pet_seconds": 2.0},
        {"pair_category": "Motorcycle–Car", "involves_pedestrian": False, "involves_two_wheeler": True, "is_overlap": False, "pet_seconds": 2.5},
    ]

    sess_b = {
        "session_id": "SYN-B",
        "session_name": "Follow-Up Synthetic",
        "video_metadata": {"width": 640, "height": 360, "fps": 30.0, "duration_sec": 120.0},
        "config": {
            "processed_duration_sec": 120.0,
            "pet_threshold_sec": 2.5,
            "confidence": 0.3,
            "frame_skip": 2,
            "model_name": "yolo26n.pt",
            "conflict_zone": {"x": 100, "y": 100, "width": 200, "height": 125},
        },
        "stats": {"unique_road_users": 50, "zone_passages": 200},
        "exposure": {"zone_passages": 200, "rate_per_1000_passages": 10.0},
    }
    events_b = [
        {"pair_category": "Pedestrian–Car", "involves_pedestrian": True, "involves_two_wheeler": False, "is_overlap": False, "pet_seconds": 2.0},
        {"pair_category": "Motorcycle–Car", "involves_pedestrian": False, "involves_two_wheeler": True, "is_overlap": False, "pet_seconds": 2.4},
    ]

    comp = compare_sessions(sess_a, events_a, sess_b, events_b)
    by_name = {m["metric"]: m for m in comp["metrics"]}

    assert by_name["Detected Zone Passages"]["pct_change"] == pytest.approx(100.0)
    assert by_name["Potential Conflict Candidates"]["pct_change"] == pytest.approx(-50.0)
    assert by_name["Candidates per 1,000 Zone Passages"]["pct_change"] == pytest.approx(-75.0)
    assert len(comp["warnings"]) >= 3  # duration, resolution, PET threshold, traffic volume


def test_sqlite_session_persistence_review_and_delete(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    mgr = SessionManager(db_path=db_file)
    dummy_clip = tmp_path / "clip.mp4"
    dummy_clip.write_bytes(b"synthetic")

    mgr.save_session(
        session_id="SYN-DB1",
        session_name="SQLite Synthetic Test",
        video_metadata={"filename": "test.mp4", "width": 640, "height": 360, "fps": 25.0, "duration_sec": 20.0},
        config={"confidence": 0.3, "pet_threshold_sec": 3.0},
        stats={"unique_road_users": 2, "conflict_candidates": 1},
        exposure={"zone_passages": 2, "rate_per_1000_passages": 500.0},
        pet_summary={"median_pet": 1.2, "overlap_count": 0},
        events=[
            {
                "event_id": "SYN-DB1-0001",
                "zone_id": "zone_1",
                "track_id_first": 1,
                "track_id_second": 2,
                "class_first": "person",
                "class_second": "car",
                "pair_category": "Pedestrian–Car",
                "movement_type": "Crossing",
                "event_type": "PET Gap",
                "is_overlap": False,
                "pet_seconds": 1.2,
                "overlap_duration_sec": 0.0,
                "event_timestamp": 4.0,
                "first_entry_time": 1.0,
                "first_exit_time": 2.8,
                "second_entry_time": 4.0,
                "second_exit_time": 5.0,
                "confidence_first": 0.8,
                "confidence_second": 0.9,
                "min_confidence": 0.8,
                "involves_pedestrian": True,
                "involves_two_wheeler": False,
                "involves_animal": False,
                "is_low_confidence": False,
                "reliability_flags": [],
                "event_point": [100.0, 120.0],
                "trajectory_first": [[90, 120, 1.0]],
                "trajectory_second": [[110, 120, 4.0]],
                "review_status": "Needs Review",
                "review_notes": "",
                "clip_path": str(dummy_clip),
            }
        ],
        trajectories={"1": [[90, 120, 1.0]]},
        track_classes={"1": "person"},
        zone_intervals=[],
        model_info={"model_name": "yolo26n.pt"},
    )

    assert len(mgr.list_sessions()) == 1
    assert mgr.update_event_review("SYN-DB1-0001", "Confirmed", "Verified close call") is True
    evs = mgr.get_events("SYN-DB1")
    assert evs[0]["review_status"] == "Confirmed"
    assert evs[0]["review_notes"] == "Verified close call"

    res = mgr.delete_session("SYN-DB1", delete_files=True)
    assert res["deleted"] is True
    assert not dummy_clip.exists()
    assert mgr.list_sessions() == []
