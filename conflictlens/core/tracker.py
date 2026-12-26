"""ByteTrack tracking integration, trajectory storage, and OpenCV annotation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    ANIMAL_CLASSES,
    CLASS_COLORS_BGR,
    CLASS_DISPLAY_NAMES,
    DEFAULT_ANIMAL_COLOR_BGR,
    DEFAULT_TRACKER_CONFIG,
)
from core.conflict_zone import bottom_centre


@dataclass
class DetectionRecord:
    """One tracked object observation at a specific video frame and timestamp."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    frame_idx: int
    timestamp: float
    ref_point: Tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        self.ref_point = bottom_centre(self.bbox)


class TrackStore:
    """Stores persistent road-user tracks, trajectories, and summary statistics."""

    def __init__(self, max_trajectory_points: int = 600) -> None:
        self.max_trajectory_points = max(10, int(max_trajectory_points))
        self.trajectories: Dict[int, List[Tuple[float, float, float]]] = {}
        self.track_classes: Dict[int, str] = {}
        self.track_class_votes: Dict[int, Dict[str, int]] = {}
        self.track_confidences: Dict[int, List[float]] = {}
        self.total_detections: int = 0
        self.detections_by_frame: Dict[int, List[DetectionRecord]] = {}

    def record(self, det: DetectionRecord, store_frame_record: bool = False) -> str:
        """Record a detection observation and return the smoothed canonical class name."""
        tid = int(det.track_id)
        cls = det.class_name.lower()
        self.total_detections += 1

        votes = self.track_class_votes.setdefault(tid, {})
        votes[cls] = votes.get(cls, 0) + 1
        dominant_cls = max(votes.items(), key=lambda kv: kv[1])[0]
        self.track_classes[tid] = dominant_cls

        self.track_confidences.setdefault(tid, []).append(float(det.confidence))

        traj = self.trajectories.setdefault(tid, [])
        traj.append((float(det.ref_point[0]), float(det.ref_point[1]), float(det.timestamp)))
        if len(traj) > self.max_trajectory_points:
            # Retain evenly downsampled history while keeping the most recent point.
            self.trajectories[tid] = traj[-self.max_trajectory_points :]

        if store_frame_record:
            self.detections_by_frame.setdefault(det.frame_idx, []).append(det)
        return dominant_cls

    @property
    def unique_road_users(self) -> int:
        return len(self.track_classes)

    def unique_counts_by_class(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for cls in self.track_classes.values():
            counts[cls] = counts.get(cls, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def serialized_trajectories(self, max_points_per_track: int = 180) -> Dict[str, List[List[float]]]:
        """Serialize trajectories compactly for SQLite storage and heatmap rendering."""
        out: Dict[str, List[List[float]]] = {}
        for tid, pts in self.trajectories.items():
            if len(pts) > max_points_per_track:
                step = max(1, len(pts) // max_points_per_track)
                sampled = pts[::step]
                if sampled[-1] != pts[-1]:
                    sampled.append(pts[-1])
            else:
                sampled = pts
            out[str(tid)] = [[round(x, 1), round(y, 1), round(t, 3)] for x, y, t in sampled]
        return out

    def serialized_track_classes(self) -> Dict[str, str]:
        return {str(tid): cls for tid, cls in self.track_classes.items()}

    def mean_confidence_by_class(self) -> Dict[str, float]:
        grouped: Dict[str, List[float]] = {}
        for tid, confs in self.track_confidences.items():
            cls = self.track_classes.get(tid, "unknown")
            grouped.setdefault(cls, []).extend(confs)
        return {cls: round(float(np.mean(vals)), 3) for cls, vals in grouped.items() if vals}


def class_color_bgr(class_name: str) -> Tuple[int, int, int]:
    """Return consistent BGR color for a supported road-user class."""
    c = class_name.lower()
    if c in CLASS_COLORS_BGR:
        return CLASS_COLORS_BGR[c]
    if c in ANIMAL_CLASSES:
        return DEFAULT_ANIMAL_COLOR_BGR
    return (200, 200, 200)


def draw_tracked_frame(
    frame: np.ndarray,
    detections: Sequence[DetectionRecord],
    trajectories: Dict[int, Sequence[Tuple[float, float, float]]],
    in_zone_ids: Optional[set[int]] = None,
    highlight_ids: Optional[set[int]] = None,
    trail_length: int = 30,
) -> np.ndarray:
    """Draw bounding boxes, persistent track IDs, bottom-centre markers, and trails."""
    out = frame.copy()
    fh, fw = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.62, fw / 1800.0))
    in_zone_ids = in_zone_ids or set()
    highlight_ids = highlight_ids or set()

    # Draw movement trajectories first so bounding boxes stay readable.
    for det in detections:
        pts = trajectories.get(det.track_id)
        if not pts or len(pts) < 2:
            continue
        tail = pts[-trail_length:]
        color = (68, 68, 239) if det.track_id in highlight_ids else class_color_bgr(det.class_name)
        arr = np.array([[int(round(p[0])), int(round(p[1]))] for p in tail], dtype=np.int32)
        cv2.polylines(out, [arr], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        x1 = max(0, min(x1, fw - 1))
        y1 = max(0, min(y1, fh - 1))
        x2 = max(0, min(x2, fw - 1))
        y2 = max(0, min(y2, fh - 1))

        if det.track_id in highlight_ids:
            color = (68, 68, 239)  # red highlight
            thick = 3
        elif det.track_id in in_zone_ids:
            color = (11, 158, 245)  # amber when inside zone
            thick = 2
        else:
            color = class_color_bgr(det.class_name)
            thick = 2

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

        # Bottom-centre reference point
        rx, ry = int(round(det.ref_point[0])), int(round(det.ref_point[1]))
        cv2.circle(out, (rx, ry), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (rx, ry), 3, color, -1, cv2.LINE_AA)

        label_cls = CLASS_DISPLAY_NAMES.get(det.class_name.lower(), det.class_name.title())
        label = f"#{det.track_id} {label_cls} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        ly = y1 - 6 if y1 - th - 8 > 0 else y1 + th + 6
        lx = max(2, min(x1, fw - tw - 6))
        cv2.rectangle(out, (lx - 2, ly - th - 3), (lx + tw + 3, ly + baseline + 1), color, -1)
        cv2.putText(out, label, (lx, ly), font, font_scale, (15, 23, 42), 1, cv2.LINE_AA)

    return out


class ByteTrackRunner:
    """Thin stateful wrapper around Ultralytics' ByteTrack tracker."""

    def __init__(self, detector_model: object, tracker_config: str = DEFAULT_TRACKER_CONFIG) -> None:
        self.model = detector_model
        self.tracker_config = tracker_config

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp: float,
        confidence: float,
        imgsz: int,
        allowed_classes: Dict[int, str],
        device: str = "cpu",
    ) -> List[DetectionRecord]:
        """Run YOLO detection + ByteTrack association on a single frame."""
        class_ids = sorted(allowed_classes.keys())
        results = self.model.track(
            source=frame_bgr,
            persist=True,
            tracker=self.tracker_config,
            conf=float(confidence),
            imgsz=int(imgsz),
            classes=class_ids if class_ids else None,
            device=device,
            verbose=False,
        )
        if not results:
            return []
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        ids = boxes.id
        if ids is None:
            # ByteTrack has not yet assigned track IDs on this frame.
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        id_arr = ids.cpu().numpy().astype(int)

        records: List[DetectionRecord] = []
        for bbox, conf, cls_id, track_id in zip(xyxy_arr, conf_arr, cls_arr, id_arr):
            cls_name = allowed_classes.get(int(cls_id))
            if cls_name is None:
                continue

            canonical_name = str(cls_name).lower().replace("-", "_").replace(" ", "_")
            if canonical_name == "pedestrian":
                canonical_name = "person"
            elif canonical_name in {"autorickshaw", "auto"}:
                canonical_name = "auto_rickshaw"
            elif canonical_name == "bicycle":
                canonical_name = "cycle"
            elif canonical_name == "motorcycle":
                canonical_name = "bike"
            elif canonical_name == "truck":
                canonical_name = "lorry"
            elif canonical_name in {"car", "bus", "lorry"} and float(conf) < 0.42:
                canonical_name = "vehicle"

            records.append(
                DetectionRecord(
                    track_id=int(track_id),
                    class_id=int(cls_id),
                    class_name=canonical_name,
                    confidence=float(conf),
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    frame_idx=int(frame_idx),
                    timestamp=float(timestamp),
                )
            )
        return records
