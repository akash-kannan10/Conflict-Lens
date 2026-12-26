"""Analyze Video page: upload, validation, camera-motion check, conflict-zone editor, and processing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2
import streamlit as st

from config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_FRAME_SKIP,
    DEFAULT_IMGSZ,
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_PET_THRESHOLD_SEC,
    IMGSZ_OPTIONS,
    MODEL_CANDIDATES,
    STATIONARY_CAMERA_NOTICE,
    SUPPORTED_VIDEO_TYPES,
    TEMP_DIR,
    THRESHOLD_DISCLAIMER,
)
from core.conflict_zone import ConflictZone, draw_conflict_zone
from core.session_manager import SessionManager
from core.video_processor import assess_camera_stability, run_video_analysis, validate_video
from ui.styles import banner, kpi_card, page_header


def _persist_uploaded_temp_file(uploaded_file: Any) -> Path:
    """Save Streamlit UploadedFile to local temp directory keyed by content hash."""
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:12]
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    temp_path = TEMP_DIR / f"upload_{digest}{suffix}"
    if not temp_path.exists():
        temp_path.write_bytes(data)
    return temp_path


def render_video_analysis(
    session_manager: SessionManager,
    on_session_created: Callable[[str], None],
) -> None:
    page_header(
        "Analyze Road Video",
        "Upload fixed-camera footage, configure the conflict zone and screening parameters, and run local AI analysis.",
    )

    banner(f"<b>Stationary Camera Requirement:</b> {STATIONARY_CAMERA_NOTICE}", "warn")

    uploaded = st.file_uploader(
        "Upload road intersection video (MP4, AVI, MOV, MKV)",
        type=SUPPORTED_VIDEO_TYPES,
        help="All processing runs locally on your machine. Videos are never uploaded to external servers.",
    )

    if uploaded is None:
        st.info(
            "Select a video file recorded from a fixed roadside camera, CCTV camera, or stationary "
            "tripod-mounted smartphone to preview metadata and configure the conflict zone."
        )
        return

    # Save temporarily for OpenCV validation & processing (deleted optionally after run).
    try:
        temp_path = _persist_uploaded_temp_file(uploaded)
    except Exception as exc:
        st.error(f"Could not save uploaded file locally: {exc}")
        return

    # Validate with OpenCV
    meta, first_frame = validate_video(temp_path)
    if not meta.is_valid or first_frame is None:
        st.error(f"Video validation failed: {meta.error_message}")
        return

    # Metadata cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Duration", f"{meta.duration_sec:.1f} s", f"{meta.total_frames:,} total frames", "blue")
    with m2:
        kpi_card("Resolution", f"{meta.width} × {meta.height}", f"Codec: {meta.codec}", "blue")
    with m3:
        kpi_card("Source FPS", f"{meta.fps:.2f}", "Used for PET timing", "blue")
    with m4:
        kpi_card("File Size", f"{meta.file_size_mb:.2f} MB", meta.filename[:26], "green")

    # Camera stability heuristic check (cached per uploaded temp path)
    stability_key = f"cam_stability_{temp_path.name}"
    if stability_key not in st.session_state:
        with st.spinner("Checking whether camera appears stationary..."):
            st.session_state[stability_key] = assess_camera_stability(temp_path)
    stab = st.session_state[stability_key]
    stab_kind = "success" if stab.get("is_stationary_likely") else "danger"
    banner(
        f"<b>Camera Stability Heuristic: {stab.get('status')}</b> "
        f"(median background shift: {stab.get('median_shift_px')} px, max: {stab.get('max_shift_px')} px). "
        f"{stab.get('note')}",
        stab_kind,
    )

    with st.expander("Preview Uploaded Video", expanded=False):
        st.video(str(temp_path))

    st.markdown("### 1. Configure Conflict Zone (First Frame)")
    st.caption(
        "Adjust the rectangular region where different road users cross or intersect. "
        "Zone occupancy uses each tracked object's bottom-centre bounding-box point."
    )

    default_zone = ConflictZone.default_for_frame(meta.width, meta.height)
    zc_left, zc_right = st.columns([1.15, 1.85])
    with zc_left:
        zx = st.slider("Zone X position (px)", 0, max(0, meta.width - 20), default_zone.x, step=5, key=f"zx_{temp_path.name}")
        zy = st.slider("Zone Y position (px)", 0, max(0, meta.height - 20), default_zone.y, step=5, key=f"zy_{temp_path.name}")
        max_w = max(20, meta.width - zx)
        max_h = max(20, meta.height - zy)
        zw = st.slider(
            "Zone Width (px)",
            20,
            max_w,
            min(default_zone.width, max_w),
            step=5,
            key=f"zw_{temp_path.name}",
        )
        zh = st.slider(
            "Zone Height (px)",
            20,
            max_h,
            min(default_zone.height, max_h),
            step=5,
            key=f"zh_{temp_path.name}",
        )
        zone = ConflictZone(x=zx, y=zy, width=zw, height=zh).validate_and_clamp(meta.width, meta.height)
        st.caption(
            f"Active zone: **x={zone.x}, y={zone.y}, w={zone.width}px, h={zone.height}px** "
            f"({zone.area / max(1, meta.width * meta.height) * 100:.1f}% of frame area)"
        )

    with zc_right:
        preview_bgr = draw_conflict_zone(
            first_frame,
            zone,
            color_bgr=(246, 130, 59),
            alpha=0.22,
            thickness=3,
            label="Conflict Zone",
        )
        st.image(cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.markdown("### 2. Detection, Tracking & PET Screening Parameters")
    p1, p2, p3 = st.columns(3)
    with p1:
        session_name = st.text_input(
            "Session Label",
            value=Path(uploaded.name).stem.replace("_", " ").title(),
            help="Helpful name for Before-and-After comparisons and PDF reports.",
        )
        confidence = st.slider(
            "Detection Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_CONFIDENCE,
            step=0.05,
        )
        imgsz = st.selectbox(
            "Processing Resolution (YOLO imgsz)",
            options=IMGSZ_OPTIONS,
            index=IMGSZ_OPTIONS.index(DEFAULT_IMGSZ),
            help="Lower values run faster on CPU; higher values help detect small/distant pedestrians.",
        )

    with p2:
        frame_skip = st.select_slider(
            "Frame Sampling Interval",
            options=[1, 2, 3, 4, 5, 6],
            value=DEFAULT_FRAME_SKIP,
            help="1 = every frame (most accurate), 2 = every 2nd frame (2× faster). Timestamps always use original video FPS.",
        )
        max_duration = st.number_input(
            "Max Video Duration Limit (seconds)",
            min_value=10,
            max_value=600,
            value=min(DEFAULT_MAX_DURATION_SEC, max(10, int(meta.duration_sec) + 1)) if meta.duration_sec > 0 else DEFAULT_MAX_DURATION_SEC,
            step=10,
            help="Caps processing length for CPU-friendly operation.",
        )
        pet_threshold = st.slider(
            "PET Screening Threshold (seconds)",
            min_value=0.5,
            max_value=8.0,
            value=DEFAULT_PET_THRESHOLD_SEC,
            step=0.25,
            help=THRESHOLD_DISCLAIMER,
        )

    with p3:
        include_same = st.checkbox(
            "Include same-category pairs (e.g., Car–Car)",
            value=False,
            help="Default focuses on cross-category mixed-traffic interactions (e.g., Pedestrian–Motorcycle).",
        )
        save_annotated = st.checkbox(
            "Save annotated tracking video",
            value=True,
            help="Draws bounding boxes, ByteTrack IDs, bottom-centre dots, trajectories, and conflict zone.",
        )
        extract_clips = st.checkbox(
            "Extract event verification clips",
            value=True,
            help="Saves short surrounding MP4 clips (up to 20 candidates) for human review.",
        )
        delete_temp_after = st.checkbox(
            "Remove temporary uploaded video after processing",
            value=True,
            help="Keeps local storage clean while retaining extracted clips & SQLite records.",
        )

    st.caption(
        f"ℹ️ Preferred pretrained detector: `{MODEL_CANDIDATES[0]}` (automatic compatible fallback: "
        f"`{', '.join(MODEL_CANDIDATES[1:])}`). {THRESHOLD_DISCLAIMER}"
    )

    if not stab.get("is_stationary_likely"):
        confirm_moving = st.checkbox(
            "I acknowledge the camera-motion warning and still wish to run an experimental screening pass.",
            value=False,
        )
    else:
        confirm_moving = True

    run_btn = st.button(
        "Run ConflictLens Analysis",
        type="primary",
        disabled=not confirm_moving,
        use_container_width=True,
    )

    if run_btn:
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        try:
            result = run_video_analysis(
                video_path=temp_path,
                zone=zone,
                session_name=session_name,
                confidence=confidence,
                imgsz=imgsz,
                frame_skip=frame_skip,
                max_duration_sec=int(max_duration),
                pet_threshold_sec=pet_threshold,
                include_same_category=include_same,
                save_annotated_video=save_annotated,
                extract_clips=extract_clips,
                progress_callback=lambda pct, msg: (progress_bar.progress(float(pct)), status_text.caption(msg)),
            )

            session_manager.save_session(
                session_id=result["session_id"],
                session_name=result["session_name"],
                video_metadata=result["video_metadata"],
                config=result["config"],
                stats=result["stats"],
                exposure=result["exposure"],
                pet_summary=result["pet_summary"],
                events=result["events"],
                trajectories=result["trajectories"],
                track_classes=result["track_classes"],
                zone_intervals=result["zone_intervals"],
                model_info=result["model_info"],
                annotated_video_path=result.get("annotated_video_path"),
                preview_frame_path=result.get("preview_frame_path"),
            )

            if delete_temp_after and temp_path.exists():
                try:
                    temp_path.unlink()
                    st.session_state.pop(stability_key, None)
                except OSError:
                    pass

            on_session_created(result["session_id"])

            progress_bar.progress(1.0)
            status_text.empty()
            st.success(
                f"Analysis complete! Saved session `{result['session_id']}` · "
                f"Detected **{result['stats']['unique_road_users']}** unique road users, "
                f"**{result['exposure']['zone_passages']}** zone passages, and "
                f"**{result['stats']['conflict_candidates']}** potential conflict candidate(s)."
            )

            ann_path = result.get("annotated_video_path")
            if ann_path and Path(ann_path).exists():
                st.markdown("#### Annotated Output Video")
                st.video(ann_path)
                with open(ann_path, "rb") as vf:
                    st.download_button(
                        "Download Annotated Video (MP4)",
                        data=vf.read(),
                        file_name=Path(ann_path).name,
                        mime="video/mp4",
                    )

        except Exception as exc:
            progress_bar.empty()
            status_text.empty()
            st.error(f"Analysis could not be completed: {exc}")
