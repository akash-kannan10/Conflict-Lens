"""Local OpenCV video validation, camera-stability heuristic, processing pipeline, and clip extraction."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    CLIPS_DIR,
    DEFAULT_CLIP_PADDING_SEC,
    DEFAULT_CONFIDENCE,
    DEFAULT_FRAME_SKIP,
    DEFAULT_IMGSZ,
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_PET_THRESHOLD_SEC,
    DEFAULT_ZONE_GAP_GRACE_SEC,
    SUPPORTED_VIDEO_EXTENSIONS,
    VIDEOS_DIR,
)
from core.conflict_zone import ConflictZone, ZoneOccupancyTracker, draw_conflict_zone
from core.detector import RoadUserDetector
from core.exposure_analyzer import compute_exposure_from_intervals
from core.pet_analyzer import ConflictEvent, analyze_zone_conflicts, summarize_pet_values
from core.tracker import ByteTrackRunner, DetectionRecord, TrackStore, draw_tracked_frame


@dataclass
class VideoMetadata:
    """Validated metadata extracted from an input road video."""

    filename: str
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    file_size_mb: float
    codec: str
    is_valid: bool
    error_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _decode_fourcc(fourcc_int: float) -> str:
    try:
        val = int(fourcc_int)
        chars = [chr((val >> 8 * i) & 0xFF) for i in range(4)]
        text = "".join(c if 32 <= ord(c) < 127 else "" for c in chars).strip()
        return text or "unknown"
    except Exception:
        return "unknown"


def validate_video(video_path: str | Path) -> Tuple[VideoMetadata, Optional[np.ndarray]]:
    """Validate an uploaded/local video file and extract metadata plus its first frame."""
    p = Path(video_path)
    empty = VideoMetadata(
        filename=p.name,
        path=str(p),
        width=0,
        height=0,
        fps=0.0,
        total_frames=0,
        duration_sec=0.0,
        file_size_mb=0.0,
        codec="unknown",
        is_valid=False,
        error_message="",
    )

    if not p.exists() or not p.is_file():
        empty.error_message = f"Video file not found: '{p.name}'."
        return empty, None

    if p.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        empty.error_message = (
            f"Unsupported video format '{p.suffix}'. Supported extensions: "
            f"{', '.join(SUPPORTED_VIDEO_EXTENSIONS)}."
        )
        return empty, None

    file_size_mb = p.stat().st_size / (1024.0 * 1024.0)
    if file_size_mb <= 0.0:
        empty.error_message = "The uploaded video file is empty (0 bytes)."
        return empty, None

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        empty.file_size_mb = round(file_size_mb, 2)
        empty.error_message = (
            "OpenCV could not open this video file. The codec may be unsupported "
            "on this system or the file may be corrupted. Try converting to H.264 MP4."
        )
        return empty, None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    codec = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC) or 0)

    ok, first_frame = cap.read()
    cap.release()

    if not ok or first_frame is None or first_frame.size == 0:
        empty.file_size_mb = round(file_size_mb, 2)
        empty.codec = codec
        empty.error_message = (
            "Could not decode the first frame of this video. The file may be "
            "truncated or encoded with an unsupported codec."
        )
        return empty, None

    if width <= 0 or height <= 0:
        height, width = first_frame.shape[:2]

    if fps <= 0.0 or not np.isfinite(fps):
        empty.width = width
        empty.height = height
        empty.file_size_mb = round(file_size_mb, 2)
        empty.codec = codec
        empty.error_message = (
            "Invalid or missing frame-rate (FPS) metadata in this video. "
            "Reliable PET timing requires accurate source FPS."
        )
        return empty, None

    duration_sec = (total_frames / fps) if total_frames > 0 else 0.0
    meta = VideoMetadata(
        filename=p.name,
        path=str(p),
        width=width,
        height=height,
        fps=round(fps, 3),
        total_frames=total_frames,
        duration_sec=round(duration_sec, 2),
        file_size_mb=round(file_size_mb, 2),
        codec=codec,
        is_valid=True,
        error_message="",
    )
    return meta, first_frame


def assess_camera_stability(video_path: str | Path, max_samples: int = 10) -> Dict[str, Any]:
    """Estimate whether the video was likely recorded by a stationary camera.

    Uses sparse Lucas-Kanade optical flow median displacement on a downscaled copy.
    This is an advisory heuristic only: very dense traffic or full-frame wind/rain
    can mimic motion, so the user must confirm camera mounting manually.
    """
    result: Dict[str, Any] = {
        "status": "Unknown",
        "is_stationary_likely": True,
        "median_shift_px": 0.0,
        "max_shift_px": 0.0,
        "note": "Could not sample enough frames to assess camera stability.",
    }
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return result

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames < 4:
        cap.release()
        return result

    indices = np.linspace(0, max(1, total_frames - 2), num=min(max_samples, total_frames), dtype=int)
    prev_gray: Optional[np.ndarray] = None
    shifts: List[float] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        # Downscale to 320px wide for fast CPU analysis
        scale = 320.0 / max(1, frame.shape[1])
        small = cv2.resize(frame, (320, max(1, int(frame.shape[0] * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=120, qualityLevel=0.05, minDistance=12)
            if pts is not None and len(pts) >= 10:
                nxt, st, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
                if nxt is not None and st is not None:
                    good_prev = pts[st.flatten() == 1]
                    good_next = nxt[st.flatten() == 1]
                    if len(good_prev) >= 8:
                        diff = good_next - good_prev
                        # Median shift suppresses isolated moving vehicles.
                        med_dx = float(np.median(diff[:, 0, 0]))
                        med_dy = float(np.median(diff[:, 0, 1]))
                        shifts.append(float(np.hypot(med_dx, med_dy)))
        prev_gray = gray

    cap.release()
    if not shifts:
        return result

    med_shift = float(np.median(shifts))
    max_shift = float(np.max(shifts))
    result["median_shift_px"] = round(med_shift, 2)
    result["max_shift_px"] = round(max_shift, 2)

    if med_shift <= 1.2 and max_shift <= 3.5:
        result["status"] = "Likely Stationary"
        result["is_stationary_likely"] = True
        result["note"] = (
            "Background feature drift appears low. Verify manually that the camera "
            "was rigidly mounted throughout the recording."
        )
    elif med_shift <= 3.5:
        result["status"] = "Possible Shake / Slight Motion"
        result["is_stationary_likely"] = False
        result["note"] = (
            "Moderate frame-to-frame camera drift detected. Vibration or wind may degrade "
            "zone-entry/exit timestamps and trajectories."
        )
    else:
        result["status"] = "Likely Moving / Handheld (Unsuitable)"
        result["is_stationary_likely"] = False
        result["note"] = (
            "Substantial global camera motion detected. Moving handheld footage is "
            "unsuitable for reliable intersection trajectory and conflict-zone analysis."
        )
    return result


def _create_video_writer(output_path: Path, fps: float, width: int, height: int) -> Tuple[Optional[cv2.VideoWriter], str]:
    """Try browser-friendly H.264 codec first, then mp4v fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, float(fps)), (int(width), int(height)))
        if writer.isOpened():
            return writer, codec
        writer.release()
    return None, "unavailable"


def extract_event_clip(
    source_video_path: str | Path,
    event: Dict[str, Any],
    zone: ConflictZone,
    output_path: Path,
    padding_sec: float = DEFAULT_CLIP_PADDING_SEC,
    max_width: int = 854,
) -> Optional[str]:
    """Extract a short annotated MP4 clip surrounding a potential conflict candidate."""
    src = Path(source_video_path)
    if not src.exists():
        return None

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0 or orig_w <= 0 or orig_h <= 0:
        cap.release()
        return None

    ev_t = float(event.get("event_timestamp", 0.0))
    start_t = max(
        0.0,
        min(float(event.get("first_entry_time", ev_t)), float(event.get("second_entry_time", ev_t))) - padding_sec,
    )
    end_t = (
        max(float(event.get("first_exit_time", ev_t)), float(event.get("second_exit_time", ev_t))) + padding_sec
    )
    start_frame = max(0, int(start_t * fps))
    end_frame = min(total_frames - 1, int(end_t * fps)) if total_frames > 0 else int(end_t * fps)
    if end_frame <= start_frame:
        end_frame = start_frame + int(max(1, fps * 2))

    # Downscale clip for compact local storage while preserving aspect ratio.
    scale = min(1.0, float(max_width) / float(orig_w))
    out_w = max(2, int(round(orig_w * scale)) & ~1)
    out_h = max(2, int(round(orig_h * scale)) & ~1)

    writer, _codec = _create_video_writer(output_path, fps=fps, width=out_w, height=out_h)
    if writer is None:
        cap.release()
        return None

    scaled_zone = ConflictZone(
        x=int(round(zone.x * scale)),
        y=int(round(zone.y * scale)),
        width=max(1, int(round(zone.width * scale))),
        height=max(1, int(round(zone.height * scale))),
        zone_id=zone.zone_id,
        name=zone.name,
    )

    traj_1 = [[float(p[0]) * scale, float(p[1]) * scale] for p in event.get("trajectory_first", [])]
    traj_2 = [[float(p[0]) * scale, float(p[1]) * scale] for p in event.get("trajectory_second", [])]

    pet_txt = (
        f"Overlap {event.get('overlap_duration_sec', 0.0):.2f}s"
        if event.get("is_overlap")
        else f"PET {event.get('pet_seconds', 0.0):.2f}s"
    )
    banner = (
        f"{event.get('event_id', '')} | {event.get('pair_category', '')} | "
        f"{pet_txt} | Candidate - Verify"
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for fidx in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (out_w, out_h))
        frame = draw_conflict_zone(frame, scaled_zone, color_bgr=(246, 130, 59), alpha=0.12, thickness=2, label="Zone")
        if len(traj_1) >= 2:
            cv2.polylines(frame, [np.array(traj_1, dtype=np.int32)], False, (94, 94, 245), 2, cv2.LINE_AA)
        if len(traj_2) >= 2:
            cv2.polylines(frame, [np.array(traj_2, dtype=np.int32)], False, (248, 189, 56), 2, cv2.LINE_AA)

        ep = event.get("event_point")
        if ep and len(ep) >= 2:
            ex, ey = int(round(ep[0] * scale)), int(round(ep[1] * scale))
            cv2.circle(frame, (ex, ey), 8, (68, 68, 239), 2, cv2.LINE_AA)

        cv2.rectangle(frame, (0, 0), (out_w, 28), (24, 14, 10), -1)
        t_now = fidx / fps
        cv2.putText(
            frame,
            f"{banner} | t={t_now:.2f}s",
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.38, min(0.55, out_w / 1450.0)),
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )
        writer.write(frame)
        written += 1

    cap.release()
    writer.release()
    if written == 0:
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        return None
    return str(output_path)


def run_video_analysis(
    video_path: str | Path,
    zone: ConflictZone,
    session_name: str,
    confidence: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    max_duration_sec: int = DEFAULT_MAX_DURATION_SEC,
    pet_threshold_sec: float = DEFAULT_PET_THRESHOLD_SEC,
    zone_gap_grace_sec: float = DEFAULT_ZONE_GAP_GRACE_SEC,
    include_same_category: bool = False,
    save_annotated_video: bool = True,
    extract_clips: bool = True,
    max_clips: int = 20,
    detector: Optional[RoadUserDetector] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end road-user detection, tracking, zone occupancy, PET, and clip extraction."""
    meta, first_frame = validate_video(video_path)
    if not meta.is_valid or first_frame is None:
        raise ValueError(meta.error_message or "Video validation failed.")

    session_id = f"CL-{uuid.uuid4().hex[:8].upper()}"
    clamped_zone = zone.validate_and_clamp(meta.width, meta.height)

    det = detector or RoadUserDetector()
    model_info = det.ensure_loaded()
    tracker = ByteTrackRunner(det.model)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Failed to reopen validated video file for processing.")

    fps = meta.fps
    frame_skip = max(1, int(frame_skip))
    max_frames_by_duration = int(max(1, max_duration_sec) * fps)
    total_target_frames = (
        min(meta.total_frames, max_frames_by_duration) if meta.total_frames > 0 else max_frames_by_duration
    )

    store = TrackStore()
    occupancy = ZoneOccupancyTracker(clamped_zone, max_gap_sec=zone_gap_grace_sec)

    preview_frame_path = VIDEOS_DIR / f"{session_id}_frame0.jpg"
    cv2.imwrite(str(preview_frame_path), first_frame)

    annotated_video_path: Optional[Path] = None
    writer: Optional[cv2.VideoWriter] = None
    writer_codec = "none"
    if save_annotated_video:
        annotated_video_path = VIDEOS_DIR / f"{session_id}_annotated.mp4"
        out_fps = max(1.0, fps / frame_skip)
        writer, writer_codec = _create_video_writer(annotated_video_path, out_fps, meta.width, meta.height)

    processed_frames = 0
    last_frame_idx = 0
    interrupted = False
    frame_idx = 0

    try:
        while frame_idx < total_target_frames:
            if should_stop is not None and should_stop():
                interrupted = True
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % frame_skip == 0:
                # Timestamp strictly derived from original video FPS.
                timestamp = frame_idx / fps
                records = tracker.track_frame(
                    frame_bgr=frame,
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    confidence=confidence,
                    imgsz=imgsz,
                    allowed_classes=model_info.supported_class_names,
                    device=model_info.device,
                )

                in_zone_ids: set[int] = set()
                for rec in records:
                    dominant_cls = store.record(rec)
                    rec.class_name = dominant_cls
                    if occupancy.update(
                        track_id=rec.track_id,
                        class_name=dominant_cls,
                        bbox=rec.bbox,
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        confidence=rec.confidence,
                    ):
                        in_zone_ids.add(rec.track_id)

                occupancy.prune(timestamp)

                if writer is not None:
                    vis = draw_conflict_zone(frame, clamped_zone, alpha=0.14, label="Conflict Zone")
                    vis = draw_tracked_frame(vis, records, store.trajectories, in_zone_ids=in_zone_ids)
                    cv2.rectangle(vis, (0, 0), (meta.width, 30), (24, 14, 10), -1)
                    hud = (
                        f"t={timestamp:.2f}s | Frame {frame_idx} | "
                        f"Tracked Users: {store.unique_road_users} | Active: {len(records)}"
                    )
                    cv2.putText(
                        vis,
                        hud,
                        (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.42, min(0.62, meta.width / 1700.0)),
                        (241, 245, 249),
                        1,
                        cv2.LINE_AA,
                    )
                    writer.write(vis)

                processed_frames += 1
                last_frame_idx = frame_idx

                if progress_callback is not None:
                    pct = min(0.92, (frame_idx + 1) / max(1, total_target_frames))
                    progress_callback(
                        pct,
                        f"Processing frame {frame_idx}/{total_target_frames} "
                        f"(t={timestamp:.1f}s) · {store.unique_road_users} unique road users",
                    )

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if writer is None and annotated_video_path is not None and annotated_video_path.exists():
        annotated_video_path.unlink(missing_ok=True)
        annotated_video_path = None

    processed_duration_sec = round((last_frame_idx / fps) if processed_frames > 0 else 0.0, 2)
    intervals = occupancy.finalize()

    events: List[ConflictEvent] = analyze_zone_conflicts(
        intervals=intervals,
        trajectories=store.trajectories,
        pet_threshold_sec=pet_threshold_sec,
        include_same_category=include_same_category,
        session_prefix=session_id,
    )
    event_dicts = [e.to_dict() for e in events]

    # Extract surrounding short video clips for candidate events when requested.
    if extract_clips and event_dicts:
        for idx, ev in enumerate(event_dicts[:max_clips]):
            if progress_callback is not None:
                progress_callback(
                    0.92 + 0.07 * ((idx + 1) / max(1, min(len(event_dicts), max_clips))),
                    f"Extracting verification clip {idx + 1}/{min(len(event_dicts), max_clips)}...",
                )
            clip_file = CLIPS_DIR / f"{ev['event_id']}.mp4"
            saved_clip = extract_event_clip(video_path, ev, clamped_zone, clip_file)
            ev["clip_path"] = saved_clip

    exposure = compute_exposure_from_intervals(intervals, event_dicts, duration_sec=processed_duration_sec)
    pet_summary = summarize_pet_values(event_dicts)

    stats = {
        "unique_road_users": store.unique_road_users,
        "unique_by_class": store.unique_counts_by_class(),
        "mean_confidence_by_class": store.mean_confidence_by_class(),
        "total_detections": store.total_detections,
        "processed_frames": processed_frames,
        "zone_passages": len(intervals),
        "unique_tracks_in_zone": len({iv.track_id for iv in intervals}),
        "conflict_candidates": len(event_dicts),
        "pedestrian_candidates": sum(1 for e in event_dicts if e.get("involves_pedestrian")),
        "two_wheeler_candidates": sum(1 for e in event_dicts if e.get("involves_two_wheeler")),
        "animal_candidates": sum(1 for e in event_dicts if e.get("involves_animal")),
        "overlap_events": pet_summary["overlap_count"],
        "low_confidence_events": sum(1 for e in event_dicts if e.get("is_low_confidence")),
        "interrupted": interrupted,
    }

    run_config = {
        "confidence": float(confidence),
        "imgsz": int(imgsz),
        "frame_skip": int(frame_skip),
        "max_duration_sec": int(max_duration_sec),
        "processed_duration_sec": processed_duration_sec,
        "pet_threshold_sec": float(pet_threshold_sec),
        "zone_gap_grace_sec": float(zone_gap_grace_sec),
        "include_same_category": bool(include_same_category),
        "model_name": model_info.model_name,
        "device": model_info.device,
        "annotated_codec": writer_codec,
        "conflict_zone": clamped_zone.to_dict(),
        "conflict_zone_normalized": clamped_zone.to_normalized(meta.width, meta.height),
    }

    if progress_callback is not None:
        progress_callback(1.0, "Analysis complete.")

    return {
        "session_id": session_id,
        "session_name": session_name.strip() or meta.filename,
        "video_metadata": meta.to_dict(),
        "config": run_config,
        "stats": stats,
        "exposure": exposure,
        "pet_summary": pet_summary,
        "events": event_dicts,
        "trajectories": store.serialized_trajectories(),
        "track_classes": store.serialized_track_classes(),
        "zone_intervals": [iv.to_dict() for iv in intervals],
        "model_info": model_info.to_dict(),
        "annotated_video_path": str(annotated_video_path) if annotated_video_path else None,
        "preview_frame_path": str(preview_frame_path) if preview_frame_path.exists() else None,
    }
