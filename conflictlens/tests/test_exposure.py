"""SYNTHETIC unit tests for exposure-aware screening metrics."""

from __future__ import annotations

import pytest

from core.conflict_zone import OccupancyInterval
from core.exposure_analyzer import compute_exposure_from_intervals, compute_exposure_metrics


def test_exposure_rate_formula_and_denominators() -> None:
    res = compute_exposure_metrics(
        zone_passages=200,
        candidate_count=5,
        pedestrian_passages=50,
        pedestrian_candidates=2,
        two_wheeler_passages=100,
        two_wheeler_candidates=3,
        unique_tracks_in_zone=180,
        duration_sec=120.0,
    )
    assert res["rate_per_1000_passages"] == pytest.approx(25.0)
    assert res["pedestrian_rate_per_1000"] == pytest.approx(40.0)
    assert res["two_wheeler_rate_per_1000"] == pytest.approx(30.0)
    assert res["zone_passages"] == 200
    assert res["passages_per_minute"] == pytest.approx(100.0)


def test_exposure_zero_passages_safe() -> None:
    res = compute_exposure_metrics(zone_passages=0, candidate_count=0)
    assert res["rate_per_1000_passages"] is None
    assert res["pedestrian_rate_per_1000"] is None
    assert res["two_wheeler_rate_per_1000"] is None


def test_exposure_from_intervals() -> None:
    intervals = [
        OccupancyInterval(1, "person", "z1", 0, 0, 10, 0.0, 0.5, (0, 0), (1, 1), [0.8], [(0, 0, 0.0)]),
        OccupancyInterval(2, "motorcycle", "z1", 0, 5, 15, 0.3, 0.8, (0, 0), (1, 1), [0.8], [(0, 0, 0.3)]),
        OccupancyInterval(3, "car", "z1", 0, 20, 30, 1.0, 1.5, (0, 0), (1, 1), [0.8], [(0, 0, 1.0)]),
        OccupancyInterval(1, "person", "z1", 1, 40, 50, 2.0, 2.5, (0, 0), (1, 1), [0.8], [(0, 0, 2.0)]),
    ]
    events = [{"involves_pedestrian": True, "involves_two_wheeler": True}]
    res = compute_exposure_from_intervals(intervals, events, duration_sec=60.0)
    assert res["zone_passages"] == 4
    assert res["unique_tracks_in_zone"] == 3
    assert res["pedestrian_passages"] == 2
    assert res["two_wheeler_passages"] == 1
    assert res["rate_per_1000_passages"] == pytest.approx(250.0)
