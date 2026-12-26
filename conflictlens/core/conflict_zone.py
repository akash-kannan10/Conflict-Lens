"""Configurable rectangular conflict zone and zone-occupancy interval tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def bottom_centre(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Return the bottom-centre ground-contact reference point (x, y) of a bbox.

    Args:
        bbox: Bounding box tuple ``(x1, y1, x2, y2)`` in pixel coordinates.
    """
    x1, _y1, x2, y2 = bbox
    return (float(x1 + x2) / 2.0, float(y2))


@dataclass
class ConflictZone:
    """Axis-aligned rectangular conflict zone defined in video pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    zone_id: str = "zone_1"
    name: str = "Primary Conflict Zone"

    def validate_and_clamp(self, frame_width: int, frame_height: int) -> "ConflictZone":
        """Return a clamped copy guaranteed to lie within frame boundaries."""
        fw = max(int(frame_width), 1)
        fh = max(int(frame_height), 1)
        w = max(1, min(int(self.width), fw))
        h = max(1, min(int(self.height), fh))
        x = max(0, min(int(self.x), fw - w))
        y = max(0, min(int(self.y), fh - h))
        return ConflictZone(
            x=x,
            y=y,
            width=w,
            height=h,
            zone_id=self.zone_id,
            name=self.name,
        )

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def centre(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def contains_point(self, px: float, py: float) -> bool:
        """Return True when ``(px, py)`` lies inside or on the border of the zone."""
        return self.x <= px <= self.x2 and self.y <= py <= self.y2

    def to_normalized(self, frame_width: int, frame_height: int) -> Dict[str, float]:
        """Serialize normalized [0, 1] coordinates for cross-resolution warnings."""
        fw = max(float(frame_width), 1.0)
        fh = max(float(frame_height), 1.0)
        return {
            "x": round(self.x / fw, 4),
            "y": round(self.y / fh, 4),
            "width": round(self.width / fw, 4),
            "height": round(self.height / fh, 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConflictZone":
        return cls(
            x=int(data.get("x", 0)),
            y=int(data.get("y", 0)),
            width=int(data.get("width", 100)),
            height=int(data.get("height", 100)),
            zone_id=str(data.get("zone_id", "zone_1")),
            name=str(data.get("name", "Primary Conflict Zone")),
        )

    @classmethod
    def default_for_frame(cls, frame_width: int, frame_height: int) -> "ConflictZone":
        """Generate a sensible centred default conflict zone for an intersection frame."""
        w = max(40, int(frame_width * 0.45))
        h = max(40, int(frame_height * 0.40))
        x = max(0, (frame_width - w) // 2)
        y = max(0, int(frame_height * 0.35))
        return cls(x=x, y=y, width=w, height=h).validate_and_clamp(frame_width, frame_height)


def draw_conflict_zone(
    frame: np.ndarray,
    zone: ConflictZone,
    color_bgr: Tuple[int, int, int] = (246, 130, 59),  # #3B82F6 in BGR
    alpha: float = 0.18,
    thickness: int = 2,
    label: Optional[str] = "Conflict Zone",
) -> np.ndarray:
    """Draw a semi-transparent conflict-zone overlay onto a BGR image copy."""
    if frame is None or frame.size == 0:
        return frame
    fh, fw = frame.shape[:2]
    z = zone.validate_and_clamp(fw, fh)
    out = frame.copy()
    overlay = frame.copy()
    cv2.rectangle(overlay, (z.x, z.y), (z.x2, z.y2), color_bgr, -1)
    cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0, out)
    cv2.rectangle(out, (z.x, z.y), (z.x2, z.y2), color_bgr, thickness)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.75, fw / 1600.0))
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        ly = z.y - 8 if z.y - th - 10 > 0 else z.y + th + 10
        lx = max(4, min(z.x, fw - tw - 8))
        cv2.rectangle(out, (lx - 4, ly - th - 4), (lx + tw + 4, ly + baseline + 2), color_bgr, -1)
        cv2.putText(out, label, (lx, ly), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


@dataclass
class OccupancyInterval:
    """Represents a continuous passage of a single tracked road user through a zone."""

    track_id: int
    class_name: str
    zone_id: str
    interval_index: int
    entry_frame: int
    exit_frame: int
    entry_time: float
    exit_time: float
    entry_point: Tuple[float, float]
    exit_point: Tuple[float, float]
    confidences: List[float] = field(default_factory=list)
    points_in_zone: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, t)

    @property
    def duration(self) -> float:
        return max(0.0, self.exit_time - self.entry_time)

    @property
    def sample_count(self) -> int:
        return len(self.points_in_zone)

    @property
    def mean_confidence(self) -> float:
        return float(np.mean(self.confidences)) if self.confidences else 0.0

    @property
    def min_confidence(self) -> float:
        return float(np.min(self.confidences)) if self.confidences else 0.0

    @property
    def max_confidence(self) -> float:
        return float(np.max(self.confidences)) if self.confidences else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "zone_id": self.zone_id,
            "interval_index": self.interval_index,
            "entry_frame": self.entry_frame,
            "exit_frame": self.exit_frame,
            "entry_time": round(self.entry_time, 4),
            "exit_time": round(self.exit_time, 4),
            "duration_sec": round(self.duration, 4),
            "entry_point": [round(self.entry_point[0], 1), round(self.entry_point[1], 1)],
            "exit_point": [round(self.exit_point[0], 1), round(self.exit_point[1], 1)],
            "mean_confidence": round(self.mean_confidence, 4),
            "min_confidence": round(self.min_confidence, 4),
            "max_confidence": round(self.max_confidence, 4),
            "sample_count": self.sample_count,
        }


class ZoneOccupancyTracker:
    """Tracks zone entry, exit, and occupancy intervals for each persistent track ID.

    A brief grace period (``max_gap_sec``) prevents temporary missed detections
    inside the zone from splitting a single passage into multiple intervals.
    Exit timestamps always reflect the last actually observed frame inside the zone.
    """

    def __init__(self, zone: ConflictZone, max_gap_sec: float = 0.6) -> None:
        self.zone = zone
        self.max_gap_sec = max(0.0, float(max_gap_sec))
        self._active: Dict[int, OccupancyInterval] = {}
        self._closed: List[OccupancyInterval] = []
        self._counts_by_track: Dict[int, int] = {}

    def update(
        self,
        track_id: int,
        class_name: str,
        bbox: Tuple[float, float, float, float],
        frame_idx: int,
        timestamp: float,
        confidence: float,
    ) -> bool:
        """Process one track observation. Returns True if bottom-centre is inside the zone."""
        pt = bottom_centre(bbox)
        inside = self.zone.contains_point(pt[0], pt[1])

        if inside:
            active = self._active.get(track_id)
            if active is not None and (timestamp - active.exit_time) <= self.max_gap_sec:
                active.exit_frame = frame_idx
                active.exit_time = timestamp
                active.exit_point = pt
                active.confidences.append(float(confidence))
                active.points_in_zone.append((pt[0], pt[1], float(timestamp)))
                if not active.class_name:
                    active.class_name = class_name
            else:
                if active is not None:
                    self._closed.append(active)
                idx = self._counts_by_track.get(track_id, 0)
                self._counts_by_track[track_id] = idx + 1
                self._active[track_id] = OccupancyInterval(
                    track_id=track_id,
                    class_name=class_name,
                    zone_id=self.zone.zone_id,
                    interval_index=idx,
                    entry_frame=frame_idx,
                    exit_frame=frame_idx,
                    entry_time=float(timestamp),
                    exit_time=float(timestamp),
                    entry_point=pt,
                    exit_point=pt,
                    confidences=[float(confidence)],
                    points_in_zone=[(pt[0], pt[1], float(timestamp))],
                )
        else:
            active = self._active.get(track_id)
            if active is not None and (timestamp - active.exit_time) > self.max_gap_sec:
                self._closed.append(self._active.pop(track_id))
        return inside

    def prune(self, current_timestamp: float) -> None:
        """Close active intervals whose tracks have not been observed within the grace period."""
        to_close = [
            tid
            for tid, interval in self._active.items()
            if (current_timestamp - interval.exit_time) > self.max_gap_sec
        ]
        for tid in to_close:
            self._closed.append(self._active.pop(tid))

    def finalize(self) -> List[OccupancyInterval]:
        """Close all remaining active intervals and return sorted occupancy intervals."""
        for tid in list(self._active.keys()):
            self._closed.append(self._active.pop(tid))
        return sorted(self._closed, key=lambda iv: (iv.entry_time, iv.track_id, iv.interval_index))

    @property
    def intervals(self) -> List[OccupancyInterval]:
        """Return a snapshot of both closed and currently active intervals."""
        all_iv = list(self._closed) + list(self._active.values())
        return sorted(all_iv, key=lambda iv: (iv.entry_time, iv.track_id, iv.interval_index))
