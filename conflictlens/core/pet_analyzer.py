"""Approximate zone-based Post-Encroachment Time (PET) analysis and conflict classification."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    ANIMAL_CLASSES,
    BICYCLE_CLASSES,
    CANDIDATE_LABEL,
    CLASS_DISPLAY_NAMES,
    DEFAULT_PET_THRESHOLD_SEC,
    LOW_CONFIDENCE_EVENT_THRESHOLD,
    MIN_TRACK_POINTS_FOR_RELIABILITY,
    MOTOR_VEHICLE_CLASSES,
    PEDESTRIAN_CLASSES,
    TWO_WHEELER_CLASSES,
)
from core.conflict_zone import OccupancyInterval

# Priority order ensures canonical naming regardless of which road user entered first.
_CLASS_PRIORITY: Dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "bike": 1,
    "cycle": 1,
    "motorcycle": 2,
    "vehicle": 3,
    "lorry": 3,
    "auto_rickshaw": 3,
    "car": 4,
    "bus": 5,
    "truck": 6,
}


def display_class(class_name: str) -> str:
    """Return user-facing display label for a supported class name."""
    c = class_name.lower()
    mixed_aliases = {
        "bike": "Bike / Motorcycle",
        "cycle": "Cycle",
        "vehicle": "Vehicle",
        "lorry": "Lorry",
        "auto_rickshaw": "Auto-Rickshaw",
    }
    return mixed_aliases.get(c, CLASS_DISPLAY_NAMES.get(c, c.title()))


def classify_road_user_pair(class_a: str, class_b: str) -> str:
    """Classify an interacting pair of road users into a readable canonical category.

    Uses only categories genuinely detected by the pretrained model.
    """
    a = class_a.lower()
    b = class_b.lower()

    def _priority(cls: str) -> int:
        if cls in _CLASS_PRIORITY:
            return _CLASS_PRIORITY[cls]
        if cls in ANIMAL_CLASSES:
            return 3
        return 7

    first, second = (a, b) if _priority(a) <= _priority(b) else (b, a)

    if "bike" in (first, second) and "car" in (first, second):
        return "Bike / Motorcycle–Car"
    if first in BICYCLE_CLASSES and second in MOTOR_VEHICLE_CLASSES:
        return "Bicycle–Vehicle" if second != "motorcycle" else "Bicycle–Motorcycle"
    if first in ANIMAL_CLASSES and second in (MOTOR_VEHICLE_CLASSES | BICYCLE_CLASSES):
        return "Animal–Vehicle"
    return f"{display_class(first)}–{display_class(second)}"


def _displacement_vector(
    points: Sequence[Tuple[float, float, float]],
) -> Optional[Tuple[float, float, float]]:
    """Return (dx, dy, magnitude) from first to last point, or None if insufficient."""
    if len(points) < 2:
        return None
    dx = float(points[-1][0] - points[0][0])
    dy = float(points[-1][1] - points[0][1])
    mag = math.hypot(dx, dy)
    return (dx, dy, mag)


def _heading_change_deg(
    points: Sequence[Tuple[float, float, float]],
    min_segment_px: float = 12.0,
) -> Optional[float]:
    """Estimate net turning angle between the first and second halves of a trajectory."""
    if len(points) < 4:
        return None
    mid = len(points) // 2
    v1 = _displacement_vector(points[: mid + 1])
    v2 = _displacement_vector(points[mid:])
    if v1 is None or v2 is None or v1[2] < min_segment_px or v2[2] < min_segment_px:
        return None
    dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (v1[2] * v2[2])))
    return math.degrees(math.acos(dot))


def _angle_between_deg(v1: Tuple[float, float, float], v2: Tuple[float, float, float]) -> float:
    dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (v1[2] * v2[2])))
    return math.degrees(math.acos(dot))


def classify_movement_type(
    traj_a: Sequence[Tuple[float, float, float]],
    traj_b: Sequence[Tuple[float, float, float]],
    min_points: int = 4,
    min_displacement_px: float = 25.0,
    turning_angle_deg: float = 35.0,
) -> str:
    """Conservatively classify interaction geometry from 2D image trajectories.

    Returns one of ``"Crossing"``, ``"Turning"``, ``"Other"``, or ``"Unclassified"``.
    Assigns a movement type only when both trajectories provide sufficient displacement.
    """
    if len(traj_a) < min_points or len(traj_b) < min_points:
        return "Unclassified"

    va = _displacement_vector(traj_a)
    vb = _displacement_vector(traj_b)
    if va is None or vb is None or va[2] < min_displacement_px or vb[2] < min_displacement_px:
        return "Unclassified"

    turn_a = _heading_change_deg(traj_a)
    turn_b = _heading_change_deg(traj_b)
    if (turn_a is not None and turn_a >= turning_angle_deg) or (
        turn_b is not None and turn_b >= turning_angle_deg
    ):
        return "Turning"

    inter_angle = _angle_between_deg(va, vb)
    if 45.0 <= inter_angle <= 135.0:
        return "Crossing"
    return "Other"


def calculate_interval_relation(
    interval_a: OccupancyInterval,
    interval_b: OccupancyInterval,
) -> Dict[str, Any]:
    """Compute exact temporal relationship between two zone-occupancy intervals.

    Returns:
        Dict with keys:
          - ``is_overlap`` (bool)
          - ``pet_seconds`` (Optional[float]): ``second.entry_time - first.exit_time``
            for non-overlapping intervals, or ``None`` for simultaneous occupancy.
          - ``overlap_duration_sec`` (float): 0.0 when non-overlapping.
          - ``first`` (OccupancyInterval)
          - ``second`` (OccupancyInterval)
          - ``event_type`` (str): ``"Simultaneous Occupancy"`` or ``"PET Gap"``
    """
    overlap_start = max(interval_a.entry_time, interval_b.entry_time)
    overlap_end = min(interval_a.exit_time, interval_b.exit_time)

    if overlap_start <= overlap_end:
        first, second = (
            (interval_a, interval_b)
            if interval_a.entry_time <= interval_b.entry_time
            else (interval_b, interval_a)
        )
        return {
            "is_overlap": True,
            "pet_seconds": None,
            "overlap_duration_sec": max(0.0, float(overlap_end - overlap_start)),
            "first": first,
            "second": second,
            "event_type": "Simultaneous Occupancy",
        }

    # Non-overlapping: order strictly by exit/entry temporal sequence.
    if interval_a.exit_time < interval_b.entry_time:
        first, second = interval_a, interval_b
    else:
        first, second = interval_b, interval_a

    pet = float(second.entry_time - first.exit_time)
    return {
        "is_overlap": False,
        "pet_seconds": max(0.0, pet),
        "overlap_duration_sec": 0.0,
        "first": first,
        "second": second,
        "event_type": "PET Gap",
    }


@dataclass
class ConflictEvent:
    """A single automatically screened potential traffic-conflict candidate."""

    event_id: str
    zone_id: str
    track_id_first: int
    track_id_second: int
    class_first: str
    class_second: str
    pair_category: str
    movement_type: str
    event_type: str  # "PET Gap" or "Simultaneous Occupancy"
    is_overlap: bool
    pet_seconds: Optional[float]
    overlap_duration_sec: float
    event_timestamp: float
    first_entry_time: float
    first_exit_time: float
    second_entry_time: float
    second_exit_time: float
    confidence_first: float
    confidence_second: float
    min_confidence: float
    involves_pedestrian: bool
    involves_two_wheeler: bool
    involves_animal: bool
    is_low_confidence: bool
    reliability_flags: List[str] = field(default_factory=list)
    event_point: Tuple[float, float] = (0.0, 0.0)
    trajectory_first: List[List[float]] = field(default_factory=list)
    trajectory_second: List[List[float]] = field(default_factory=list)
    review_status: str = "Needs Review"
    review_notes: str = ""
    clip_path: Optional[str] = None
    label: str = CANDIDATE_LABEL

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _trim_trajectory_around(
    full_traj: Sequence[Tuple[float, float, float]],
    start_t: float,
    end_t: float,
    padding_sec: float = 2.0,
) -> List[List[float]]:
    """Return [[x, y, t], ...] subset of a trajectory around an interaction window."""
    lo = start_t - padding_sec
    hi = end_t + padding_sec
    subset = [
        [round(float(x), 1), round(float(y), 1), round(float(t), 3)]
        for x, y, t in full_traj
        if lo <= t <= hi
    ]
    if not subset and full_traj:
        subset = [[round(float(x), 1), round(float(y), 1), round(float(t), 3)] for x, y, t in full_traj]
    return subset


def analyze_zone_conflicts(
    intervals: Sequence[OccupancyInterval],
    trajectories: Optional[Dict[int, Sequence[Tuple[float, float, float]]]] = None,
    pet_threshold_sec: float = DEFAULT_PET_THRESHOLD_SEC,
    include_same_category: bool = False,
    low_confidence_threshold: float = LOW_CONFIDENCE_EVENT_THRESHOLD,
    session_prefix: str = "EVT",
) -> List[ConflictEvent]:
    """Detect deduplicated zone-based potential conflict candidates using PET.

    Rules:
      - Only considers pairs of different ``track_id`` values inside the same ``zone_id``.
      - By default, screens pairs from different road-user categories.
      - Deduplicates by ``(zone_id, min(track_a, track_b), max(track_a, track_b))``,
        keeping the smallest non-negative PET (or simultaneous overlap) if a track
        re-enters the zone multiple times.
      - Labels every event as ``Potential Conflict Candidates – Human Verification Required``.
    """
    if not intervals:
        return []

    trajectories = trajectories or {}
    threshold = max(0.0, float(pet_threshold_sec))

    # Map canonical pair key -> (sort_key, ConflictEvent)
    best_by_pair: Dict[Tuple[str, int, int], Tuple[Tuple[int, float, float], ConflictEvent]] = {}

    n = len(intervals)
    for i in range(n):
        a = intervals[i]
        for j in range(i + 1, n):
            b = intervals[j]
            if a.track_id == b.track_id:
                continue
            if a.zone_id != b.zone_id:
                continue
            if not include_same_category and a.class_name.lower() == b.class_name.lower():
                continue

            rel = calculate_interval_relation(a, b)
            is_overlap = bool(rel["is_overlap"])
            pet_sec = rel["pet_seconds"]
            overlap_dur = float(rel["overlap_duration_sec"])

            if not is_overlap and (pet_sec is None or pet_sec > threshold):
                continue

            first: OccupancyInterval = rel["first"]
            second: OccupancyInterval = rel["second"]

            # Sort priority: overlaps first (longest overlap first), then lowest PET
            priority = (0, -overlap_dur, first.entry_time) if is_overlap else (1, float(pet_sec), first.entry_time)
            pair_key = (a.zone_id, min(a.track_id, b.track_id), max(a.track_id, b.track_id))

            existing = best_by_pair.get(pair_key)
            if existing is not None and existing[0] <= priority:
                continue

            full_first = trajectories.get(first.track_id, first.points_in_zone)
            full_second = trajectories.get(second.track_id, second.points_in_zone)

            win_start = min(first.entry_time, second.entry_time)
            win_end = max(first.exit_time, second.exit_time)
            traj_first = _trim_trajectory_around(full_first, win_start, win_end)
            traj_second = _trim_trajectory_around(full_second, win_start, win_end)

            # Use zone-passage points for movement classification when available
            mv_first = first.points_in_zone if len(first.points_in_zone) >= 4 else full_first
            mv_second = second.points_in_zone if len(second.points_in_zone) >= 4 else full_second
            movement = classify_movement_type(mv_first, mv_second)

            cls_first = first.class_name.lower()
            cls_second = second.class_name.lower()
            pair_cat = classify_road_user_pair(cls_first, cls_second)

            conf_first = first.mean_confidence
            conf_second = second.mean_confidence
            min_conf = min(conf_first, conf_second)

            flags: List[str] = []
            is_low_conf = min_conf < low_confidence_threshold
            if is_low_conf:
                flags.append(f"Low detection confidence (min mean {min_conf:.2f})")
            if first.sample_count < MIN_TRACK_POINTS_FOR_RELIABILITY or second.sample_count < MIN_TRACK_POINTS_FOR_RELIABILITY:
                flags.append("Short zone observation (possible occlusion or high frame skip)")
            if is_overlap:
                flags.append("Simultaneous zone occupancy (image-space overlap, not confirmed contact)")

            # Spatial midpoint between first's exit and second's entry in image coords
            event_pt = (
                round((first.exit_point[0] + second.entry_point[0]) / 2.0, 1),
                round((first.exit_point[1] + second.entry_point[1]) / 2.0, 1),
            )
            event_time = (
                round((max(first.entry_time, second.entry_time) + min(first.exit_time, second.exit_time)) / 2.0, 3)
                if is_overlap
                else round(second.entry_time, 3)
            )

            event = ConflictEvent(
                event_id="",  # assigned sequentially after sorting
                zone_id=a.zone_id,
                track_id_first=first.track_id,
                track_id_second=second.track_id,
                class_first=cls_first,
                class_second=cls_second,
                pair_category=pair_cat,
                movement_type=movement,
                event_type=str(rel["event_type"]),
                is_overlap=is_overlap,
                pet_seconds=round(float(pet_sec), 3) if pet_sec is not None else None,
                overlap_duration_sec=round(overlap_dur, 3),
                event_timestamp=event_time,
                first_entry_time=round(first.entry_time, 3),
                first_exit_time=round(first.exit_time, 3),
                second_entry_time=round(second.entry_time, 3),
                second_exit_time=round(second.exit_time, 3),
                confidence_first=round(conf_first, 3),
                confidence_second=round(conf_second, 3),
                min_confidence=round(min_conf, 3),
                involves_pedestrian=(cls_first in PEDESTRIAN_CLASSES or cls_second in PEDESTRIAN_CLASSES),
                involves_two_wheeler=(cls_first in TWO_WHEELER_CLASSES or cls_second in TWO_WHEELER_CLASSES),
                involves_animal=(cls_first in ANIMAL_CLASSES or cls_second in ANIMAL_CLASSES),
                is_low_confidence=is_low_conf,
                reliability_flags=flags,
                event_point=event_pt,
                trajectory_first=traj_first,
                trajectory_second=traj_second,
                review_status="Needs Review",
                review_notes="",
                clip_path=None,
                label=CANDIDATE_LABEL,
            )
            best_by_pair[pair_key] = (priority, event)

    # Sort chronologically by timestamp and assign clean deterministic event IDs.
    events = [item[1] for item in best_by_pair.values()]
    events.sort(key=lambda e: (e.event_timestamp, e.track_id_first, e.track_id_second))
    for idx, ev in enumerate(events, start=1):
        ev.event_id = f"{session_prefix}-{idx:04d}"
    return events


def summarize_pet_values(events: Sequence[Dict[str, Any] | ConflictEvent]) -> Dict[str, Any]:
    """Compute summary statistics for non-overlapping PET values and overlap counts."""
    pets: List[float] = []
    overlap_count = 0
    for ev in events:
        if isinstance(ev, ConflictEvent):
            is_ov = ev.is_overlap
            pet = ev.pet_seconds
        else:
            is_ov = bool(ev.get("is_overlap", False))
            pet = ev.get("pet_seconds")
        if is_ov:
            overlap_count += 1
        elif pet is not None:
            pets.append(float(pet))

    if not pets:
        return {
            "non_overlap_count": 0,
            "overlap_count": overlap_count,
            "median_pet": None,
            "min_pet": None,
            "max_pet": None,
            "mean_pet": None,
            "p25_pet": None,
            "p75_pet": None,
        }

    arr = np.asarray(pets, dtype=float)
    return {
        "non_overlap_count": int(arr.size),
        "overlap_count": overlap_count,
        "median_pet": round(float(np.median(arr)), 3),
        "min_pet": round(float(np.min(arr)), 3),
        "max_pet": round(float(np.max(arr)), 3),
        "mean_pet": round(float(np.mean(arr)), 3),
        "p25_pet": round(float(np.percentile(arr, 25)), 3),
        "p75_pet": round(float(np.percentile(arr, 75)), 3),
    }
