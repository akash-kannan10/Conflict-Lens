"""SYNTHETIC unit tests for pair classification, recommendations, validation, and report exports."""

from __future__ import annotations

import json
from pathlib import Path

from core.conflict_zone import ConflictZone
from core.pet_analyzer import classify_road_user_pair
from core.recommendation_engine import generate_audit_recommendations
from core.report_generator import (
    export_events_csv,
    export_road_user_stats_csv,
    export_summary_json,
    generate_pdf_report,
)
from core.video_processor import validate_video


def test_pair_classification_canonical_names() -> None:
    assert classify_road_user_pair("person", "motorcycle") == "Pedestrian–Motorcycle"
    assert classify_road_user_pair("car", "person") == "Pedestrian–Car"
    assert classify_road_user_pair("bicycle", "car") == "Bicycle–Vehicle"
    assert classify_road_user_pair("cow", "bus") == "Animal–Vehicle"
    assert classify_road_user_pair("truck", "motorcycle") == "Motorcycle–Truck"


def test_indian_mixed_traffic_pair_names() -> None:
    assert classify_road_user_pair("person", "vehicle") == "Pedestrian–Vehicle"
    assert classify_road_user_pair("bike", "car") == "Bike / Motorcycle–Car"
    assert classify_road_user_pair("cycle", "lorry") == "Cycle–Lorry"
    assert classify_road_user_pair("auto_rickshaw", "person") == "Pedestrian–Auto-Rickshaw"


def test_conflict_zone_validation_clamps_bounds() -> None:
    z = ConflictZone(x=-50, y=300, width=900, height=500)
    clamped = z.validate_and_clamp(640, 360)
    assert clamped.x == 0
    assert clamped.width == 640
    assert clamped.y == 0
    assert clamped.height == 360
    assert clamped.contains_point(320, 180) is True
    assert clamped.contains_point(700, 180) is False


def test_validate_missing_and_unsupported_video(tmp_path: Path) -> None:
    meta_missing, frame_missing = validate_video(tmp_path / "nonexistent.mp4")
    assert meta_missing.is_valid is False
    assert frame_missing is None
    assert "not found" in meta_missing.error_message.lower()

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    meta_bad, frame_bad = validate_video(bad_ext)
    assert meta_bad.is_valid is False
    assert frame_bad is None
    assert "unsupported" in meta_bad.error_message.lower()


def test_rule_based_recommendations() -> None:
    synthetic_events = [
        {"class_first": "person", "class_second": "car", "involves_pedestrian": True, "involves_two_wheeler": False, "movement_type": "Crossing", "is_overlap": False},
        {"class_first": "motorcycle", "class_second": "bus", "involves_pedestrian": False, "involves_two_wheeler": True, "movement_type": "Turning", "is_overlap": True},
        {"class_first": "motorcycle", "class_second": "car", "involves_pedestrian": False, "involves_two_wheeler": True, "movement_type": "Turning", "is_overlap": False},
    ]
    recs = generate_audit_recommendations(synthetic_events, zone_passages=50)
    rule_ids = {r.rule_id for r in recs}
    assert "PED-VEH-01" in rule_ids
    assert "TW-VEH-01" in rule_ids
    assert "TURN-01" in rule_ids
    assert "HVY-01" in rule_ids
    for r in recs:
        assert "Engineering Review Required" in r.label


def test_report_generation_pdf_csv_json(tmp_path: Path) -> None:
    synthetic_session = {
        "session_id": "SYN-TEST01",
        "session_name": "Synthetic Test Session (Not Real Data)",
        "created_at": "2026-12-25T08:00:00+00:00",
        "video_metadata": {"filename": "synthetic.mp4", "width": 640, "height": 360, "fps": 30.0, "duration_sec": 30.0},
        "config": {
            "confidence": 0.3,
            "imgsz": 640,
            "frame_skip": 2,
            "processed_duration_sec": 30.0,
            "pet_threshold_sec": 3.0,
            "model_name": "yolo26n.pt",
            "device": "cpu",
            "conflict_zone": {"x": 160, "y": 100, "width": 320, "height": 160, "zone_id": "zone_1", "name": "Test Zone"},
        },
        "stats": {
            "unique_road_users": 10,
            "unique_by_class": {"person": 4, "motorcycle": 4, "car": 2},
            "mean_confidence_by_class": {"person": 0.78, "motorcycle": 0.81, "car": 0.89},
            "pedestrian_candidates": 1,
            "two_wheeler_candidates": 2,
            "low_confidence_events": 0,
        },
        "exposure": {
            "zone_passages": 12,
            "unique_tracks_in_zone": 8,
            "rate_per_1000_passages": 166.67,
            "passages_by_class": {"person": 4, "motorcycle": 5, "car": 3},
        },
        "model_info": {"model_name": "yolo26n.pt", "ultralytics_version": "test", "device": "cpu"},
        "trajectories": {"1": [[200, 150, 0.0], [260, 160, 1.0]]},
        "track_classes": {"1": "person"},
        "preview_frame_path": None,
    }
    synthetic_events = [
        {
            "event_id": "SYN-TEST01-0001",
            "zone_id": "zone_1",
            "track_id_first": 1,
            "track_id_second": 2,
            "class_first": "person",
            "class_second": "motorcycle",
            "pair_category": "Pedestrian–Motorcycle",
            "movement_type": "Crossing",
            "event_type": "PET Gap",
            "is_overlap": False,
            "pet_seconds": 1.15,
            "overlap_duration_sec": 0.0,
            "event_timestamp": 4.2,
            "first_entry_time": 2.0,
            "first_exit_time": 3.05,
            "second_entry_time": 4.2,
            "second_exit_time": 5.0,
            "confidence_first": 0.78,
            "confidence_second": 0.82,
            "min_confidence": 0.78,
            "involves_pedestrian": True,
            "involves_two_wheeler": True,
            "involves_animal": False,
            "is_low_confidence": False,
            "reliability_flags": [],
            "event_point": [300.0, 180.0],
            "review_status": "Needs Review",
            "review_notes": "",
        },
        {
            "event_id": "SYN-TEST01-0002",
            "zone_id": "zone_1",
            "track_id_first": 3,
            "track_id_second": 4,
            "class_first": "motorcycle",
            "class_second": "car",
            "pair_category": "Motorcycle–Car",
            "movement_type": "Turning",
            "event_type": "Simultaneous Occupancy",
            "is_overlap": True,
            "pet_seconds": None,
            "overlap_duration_sec": 0.4,
            "event_timestamp": 11.5,
            "first_entry_time": 11.0,
            "first_exit_time": 12.0,
            "second_entry_time": 11.3,
            "second_exit_time": 12.5,
            "confidence_first": 0.8,
            "confidence_second": 0.9,
            "min_confidence": 0.8,
            "involves_pedestrian": False,
            "involves_two_wheeler": True,
            "involves_animal": False,
            "is_low_confidence": False,
            "reliability_flags": ["Simultaneous zone occupancy"],
            "event_point": [330.0, 190.0],
            "review_status": "Confirmed",
            "review_notes": "Synthetic test note",
        },
    ]

    pdf_p = generate_pdf_report(synthetic_session, synthetic_events, tmp_path / "test_report.pdf")
    assert pdf_p.exists() and pdf_p.stat().st_size > 2000

    ev_csv = export_events_csv(synthetic_events, tmp_path / "events.csv")
    assert ev_csv.exists()
    text_ev = ev_csv.read_text(encoding="utf-8")
    assert "Pedestrian–Motorcycle" in text_ev
    assert "Human Verification Required" in text_ev

    stats_csv = export_road_user_stats_csv(synthetic_session, tmp_path / "stats.csv")
    assert stats_csv.exists()
    assert "motorcycle" in stats_csv.read_text(encoding="utf-8")

    js_p = export_summary_json(synthetic_session, synthetic_events, tmp_path / "summary.json")
    data = json.loads(js_p.read_text(encoding="utf-8"))
    assert data["events_count"] == 2
    assert data["review_breakdown"]["Confirmed"] == 1


def test_empty_dataset_pdf_generation(tmp_path: Path) -> None:
    empty_session = {
        "session_id": "SYN-EMPTY",
        "session_name": "Empty Synthetic Session",
        "created_at": "2026-12-25T08:00:00+00:00",
        "video_metadata": {"filename": "empty.mp4", "width": 640, "height": 360, "fps": 30.0, "duration_sec": 10.0},
        "config": {"processed_duration_sec": 10.0, "pet_threshold_sec": 3.0},
        "stats": {"unique_road_users": 0, "unique_by_class": {}},
        "exposure": {"zone_passages": 0, "rate_per_1000_passages": None},
        "model_info": {"model_name": "yolo26n.pt", "ultralytics_version": "test", "device": "cpu"},
        "trajectories": {},
        "track_classes": {},
    }
    pdf_p = generate_pdf_report(empty_session, [], tmp_path / "empty_report.pdf")
    assert pdf_p.exists() and pdf_p.stat().st_size > 1000
