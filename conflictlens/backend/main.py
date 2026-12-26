"""Full ConflictLens FastAPI backend for local development and persistent Python workers.

Reuses all existing modules inside `core/` directly without rewriting analysis algorithms.
Run locally with:
    python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.job_manager import JobManager
from backend.storage import get_storage_adapter
from config import (
    APP_NAME,
    APP_TITLE,
    APP_VERSION,
    AUDIT_LABEL,
    CALIBRATION_LIMITATION,
    CANDIDATE_LABEL,
    COCO_ROAD_USER_CLASSES,
    COMPARISON_DISCLAIMER,
    DEFAULT_CONFIDENCE,
    DEFAULT_FRAME_SKIP,
    DEFAULT_IMGSZ,
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_PET_THRESHOLD_SEC,
    EXPOSURE_DISCLAIMER,
    HACKATHON_NAME,
    HACKATHON_THEME,
    INDIAN_TRAFFIC_CLASS_NOTE,
    MODEL_CANDIDATES,
    REPORTS_DIR,
    REVIEW_STATUSES,
    STATIONARY_CAMERA_NOTICE,
    SUPPORTED_VIDEO_EXTENSIONS,
    THRESHOLD_DISCLAIMER,
)
from core.conflict_zone import ConflictZone
from core.exposure_analyzer import compare_sessions
from core.heatmap_generator import generate_heatmap_bundle
from core.recommendation_engine import generate_audit_recommendations
from core.report_generator import (
    export_events_csv,
    export_road_user_stats_csv,
    export_summary_json,
    generate_pdf_report,
)
from core.session_manager import SessionManager
from core.video_processor import assess_camera_stability, run_video_analysis, validate_video

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("conflictlens.api")

MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
    if o.strip()
]

db_override = os.getenv("CONFLICTLENS_DB_PATH")
session_manager = SessionManager(Path(db_override)) if db_override else SessionManager()
storage = get_storage_adapter()
job_manager = JobManager(max_workers=1)

app = FastAPI(
    title=f"{APP_NAME} API",
    version=APP_VERSION,
    description=(
        f"{APP_TITLE} — Persistent Python worker API reusing existing `core/` "
        "computer-vision, PET, exposure, heatmap, recommendation, and reporting modules."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic request models
# ---------------------------------------------------------------------------
class ReviewUpdateRequest(BaseModel):
    review_status: str = Field(..., description="Confirmed | Rejected | Needs Review")
    review_notes: str = Field(default="", max_length=2000)


class ComparisonRequest(BaseModel):
    session_id_before: str
    session_id_after: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _encode_frame_jpeg(frame_bgr: Any, max_width: int = 960) -> Optional[str]:
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (max_width, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _check_upload_extension(filename: str) -> None:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file extension '{suffix}'. "
                f"Supported formats: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}."
            ),
        )


def _read_upload_limited(upload: UploadFile) -> bytes:
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds the configured {MAX_UPLOAD_MB:.0f} MB limit.",
        )
    return data


# ---------------------------------------------------------------------------
# Health & Info
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": "full-worker",
        "heavy_processing_available": True,
        "storage_backend": storage.backend_name,
        "max_upload_mb": MAX_UPLOAD_MB,
        "version": APP_VERSION,
        "sessions_count": len(session_manager.list_sessions()),
    }


@app.get("/api/info")
def project_info() -> Dict[str, Any]:
    return {
        "app_name": APP_NAME,
        "app_title": APP_TITLE,
        "version": APP_VERSION,
        "hackathon_name": HACKATHON_NAME,
        "hackathon_theme": HACKATHON_THEME,
        "model_candidates": MODEL_CANDIDATES,
        "supported_classes": sorted(set(COCO_ROAD_USER_CLASSES.values())),
        "defaults": {
            "confidence": DEFAULT_CONFIDENCE,
            "imgsz": DEFAULT_IMGSZ,
            "frame_skip": DEFAULT_FRAME_SKIP,
            "max_duration_sec": DEFAULT_MAX_DURATION_SEC,
            "pet_threshold_sec": DEFAULT_PET_THRESHOLD_SEC,
        },
        "labels": {
            "candidate_label": CANDIDATE_LABEL,
            "audit_label": AUDIT_LABEL,
            "review_statuses": list(REVIEW_STATUSES),
        },
        "disclaimers": {
            "calibration": CALIBRATION_LIMITATION,
            "pet_threshold": THRESHOLD_DISCLAIMER,
            "exposure": EXPOSURE_DISCLAIMER,
            "comparison": COMPARISON_DISCLAIMER,
            "stationary_camera": STATIONARY_CAMERA_NOTICE,
            "indian_traffic_classes": INDIAN_TRAFFIC_CLASS_NOTE,
        },
    }


# ---------------------------------------------------------------------------
# Video Validation & Async Analysis Jobs
# ---------------------------------------------------------------------------
@app.post("/api/videos/validate")
def validate_uploaded_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    _check_upload_extension(file.filename or "")
    data = _read_upload_limited(file)
    temp_path = storage.save_upload(file.filename or "upload.mp4", data)

    meta, first_frame = validate_video(temp_path)
    if not meta.is_valid or first_frame is None:
        storage.cleanup(temp_path)
        raise HTTPException(status_code=400, detail=meta.error_message or "Invalid video file.")

    stability = assess_camera_stability(temp_path)
    default_zone = ConflictZone.default_for_frame(meta.width, meta.height)

    return {
        "upload_token": temp_path.name,
        "metadata": meta.to_dict(),
        "stability": stability,
        "default_zone": default_zone.to_dict(),
        "frame0_data_url": _encode_frame_jpeg(first_frame),
    }


def _execute_analysis_job(
    job_id: str,
    video_path: Path,
    zone: ConflictZone,
    session_name: str,
    confidence: float,
    imgsz: int,
    frame_skip: int,
    max_duration_sec: int,
    pet_threshold_sec: float,
    include_same_category: bool,
    save_annotated_video: bool,
    extract_clips: bool,
    delete_temp_after: bool,
) -> None:
    job_manager.update_job(job_id, status="running", progress=0.02, message="Loading YOLO model...")
    try:
        result = run_video_analysis(
            video_path=video_path,
            zone=zone,
            session_name=session_name,
            confidence=confidence,
            imgsz=imgsz,
            frame_skip=frame_skip,
            max_duration_sec=max_duration_sec,
            pet_threshold_sec=pet_threshold_sec,
            include_same_category=include_same_category,
            save_annotated_video=save_annotated_video,
            extract_clips=extract_clips,
            progress_callback=lambda pct, msg: job_manager.update_job(
                job_id, status="running", progress=float(pct), message=str(msg)
            ),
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
        job_manager.update_job(
            job_id,
            status="completed",
            progress=1.0,
            message="Analysis complete.",
            session_id=result["session_id"],
        )
        logger.info("Job %s completed -> session %s", job_id, result["session_id"])
    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        job_manager.update_job(
            job_id,
            status="failed",
            message=f"Analysis failed: {exc}",
            error=str(exc),
        )
    finally:
        if delete_temp_after:
            storage.cleanup(video_path)


@app.post("/api/analysis/jobs", status_code=202)
def create_analysis_job(
    file: UploadFile = File(...),
    session_name: str = Form("Intersection Analysis"),
    zone_x: int = Form(...),
    zone_y: int = Form(...),
    zone_width: int = Form(...),
    zone_height: int = Form(...),
    confidence: float = Form(DEFAULT_CONFIDENCE),
    imgsz: int = Form(DEFAULT_IMGSZ),
    frame_skip: int = Form(DEFAULT_FRAME_SKIP),
    max_duration_sec: int = Form(DEFAULT_MAX_DURATION_SEC),
    pet_threshold_sec: float = Form(DEFAULT_PET_THRESHOLD_SEC),
    include_same_category: bool = Form(False),
    save_annotated_video: bool = Form(True),
    extract_clips: bool = Form(True),
    delete_temp_after: bool = Form(True),
) -> Dict[str, Any]:
    _check_upload_extension(file.filename or "")
    data = _read_upload_limited(file)
    temp_path = storage.save_upload(file.filename or "upload.mp4", data)

    meta, _ = validate_video(temp_path)
    if not meta.is_valid:
        storage.cleanup(temp_path)
        raise HTTPException(status_code=400, detail=meta.error_message or "Invalid video file.")

    zone = ConflictZone(x=zone_x, y=zone_y, width=zone_width, height=zone_height).validate_and_clamp(
        meta.width, meta.height
    )
    job = job_manager.create_job(session_name=session_name.strip() or meta.filename)
    job_manager.submit(
        _execute_analysis_job,
        job.job_id,
        temp_path,
        zone,
        session_name.strip() or meta.filename,
        max(0.05, min(0.95, float(confidence))),
        int(imgsz),
        max(1, min(10, int(frame_skip))),
        max(5, min(600, int(max_duration_sec))),
        max(0.25, min(10.0, float(pet_threshold_sec))),
        bool(include_same_category),
        bool(save_annotated_video),
        bool(extract_clips),
        bool(delete_temp_after),
    )
    return job.to_dict()


@app.get("/api/analysis/jobs/{job_id}")
def get_analysis_job(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


# ---------------------------------------------------------------------------
# Sessions & Events
# ---------------------------------------------------------------------------
@app.get("/api/sessions")
def list_sessions() -> Dict[str, Any]:
    return {"sessions": session_manager.list_sessions()}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> Dict[str, Any]:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = session_manager.get_events(session_id)
    return {
        "session": session,
        "events": events,
    }


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, delete_files: bool = Query(True)) -> Dict[str, Any]:
    res = session_manager.delete_session(session_id, delete_files=delete_files)
    if not res.get("deleted"):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return res


@app.get("/api/sessions/{session_id}/events")
def list_session_events(
    session_id: str,
    review_status: Optional[str] = Query(None),
    pair_category: Optional[str] = Query(None),
    movement_type: Optional[str] = Query(None),
    low_confidence_only: bool = Query(False),
) -> Dict[str, Any]:
    if not session_manager.get_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = session_manager.get_events(session_id)
    filtered = [
        e
        for e in events
        if (not review_status or e.get("review_status") == review_status)
        and (not pair_category or e.get("pair_category") == pair_category)
        and (not movement_type or e.get("movement_type") == movement_type)
        and (not low_confidence_only or e.get("is_low_confidence"))
    ]
    return {"events": filtered, "total": len(events), "filtered_count": len(filtered)}


@app.patch("/api/events/{event_id}/review")
def update_event_review(event_id: str, body: ReviewUpdateRequest) -> Dict[str, Any]:
    if body.review_status not in REVIEW_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid review_status '{body.review_status}'. Allowed: {', '.join(REVIEW_STATUSES)}.",
        )
    ok = session_manager.update_event_review(event_id, body.review_status, body.review_notes)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
    return {"event_id": event_id, "review_status": body.review_status, "review_notes": body.review_notes}


# ---------------------------------------------------------------------------
# Recommendations, Comparison, Heatmaps & Media
# ---------------------------------------------------------------------------
@app.get("/api/sessions/{session_id}/recommendations")
def get_recommendations(session_id: str) -> Dict[str, Any]:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = session_manager.get_events(session_id)
    exposure = session.get("exposure") or {}
    recs = generate_audit_recommendations(events, zone_passages=int(exposure.get("zone_passages", 0)))
    return {
        "label": AUDIT_LABEL,
        "recommendations": [r.to_dict() for r in recs],
    }


@app.post("/api/comparison")
def compare_two_sessions(body: ComparisonRequest) -> Dict[str, Any]:
    if body.session_id_before == body.session_id_after:
        raise HTTPException(status_code=400, detail="Select two distinct sessions to compare.")
    sess_a = session_manager.get_session(body.session_id_before)
    sess_b = session_manager.get_session(body.session_id_after)
    if not sess_a or not sess_b:
        raise HTTPException(status_code=404, detail="One or both selected sessions were not found.")
    events_a = session_manager.get_events(body.session_id_before)
    events_b = session_manager.get_events(body.session_id_after)
    return compare_sessions(sess_a, events_a, sess_b, events_b)


@app.get("/api/sessions/{session_id}/heatmaps/{kind}")
def get_heatmap_image(session_id: str, kind: str) -> Response:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = session_manager.get_events(session_id)
    meta = session.get("video_metadata") or {}
    cfg = session.get("config") or {}
    vw = int(meta.get("width", 640)) or 640
    vh = int(meta.get("height", 360)) or 360
    frame_path = session.get("preview_frame_path")
    bg_bgr = cv2.imread(str(frame_path)) if frame_path and Path(frame_path).exists() else None
    zone_dict = cfg.get("conflict_zone")
    zone_obj = ConflictZone.from_dict(zone_dict) if zone_dict else None

    bundle = generate_heatmap_bundle(
        background_bgr=bg_bgr,
        trajectories=session.get("trajectories") or {},
        track_classes=session.get("track_classes") or {},
        events=events,
        width=vw,
        height=vh,
        zone=zone_obj,
    )
    if kind not in bundle:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown heatmap kind '{kind}'. Valid: {', '.join(bundle.keys())}.",
        )
    ok, png = cv2.imencode(".png", bundle[kind]["image_bgr"])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode heatmap image.")
    return Response(content=png.tobytes(), media_type="image/png")


@app.get("/api/sessions/{session_id}/frame0")
def get_frame0(session_id: str) -> FileResponse:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    fp = session.get("preview_frame_path")
    if not fp or not Path(fp).exists():
        raise HTTPException(status_code=404, detail="Reference frame not available for this session.")
    return FileResponse(fp, media_type="image/jpeg")


@app.get("/api/sessions/{session_id}/media/annotated")
def get_annotated_video(session_id: str) -> FileResponse:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    ap = session.get("annotated_video_path")
    if not ap or not Path(ap).exists():
        raise HTTPException(status_code=404, detail="Annotated video not available for this session.")
    return FileResponse(ap, media_type="video/mp4", filename=Path(ap).name)


@app.get("/api/events/{event_id}/clip")
def get_event_clip(event_id: str) -> FileResponse:
    # Look up clip path directly via SQLite sessions
    for s in session_manager.list_sessions():
        for ev in session_manager.get_events(s["session_id"]):
            if ev.get("event_id") == event_id:
                cp = ev.get("clip_path")
                if cp and Path(cp).exists():
                    return FileResponse(cp, media_type="video/mp4", filename=Path(cp).name)
                raise HTTPException(status_code=404, detail="Video clip not available for this event.")
    raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")


# ---------------------------------------------------------------------------
# Reports & Downloads
# ---------------------------------------------------------------------------
@app.post("/api/sessions/{session_id}/reports/{report_type}")
def generate_report(session_id: str, report_type: str) -> Dict[str, Any]:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = session_manager.get_events(session_id)

    if report_type == "pdf":
        path = generate_pdf_report(session, events, REPORTS_DIR / f"{session_id}_report.pdf")
    elif report_type == "events_csv":
        path = export_events_csv(events, REPORTS_DIR / f"{session_id}_events.csv")
    elif report_type == "stats_csv":
        path = export_road_user_stats_csv(session, REPORTS_DIR / f"{session_id}_road_user_stats.csv")
    elif report_type == "json":
        path = export_summary_json(session, events, REPORTS_DIR / f"{session_id}_summary.json")
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported report_type. Choose from: pdf, events_csv, stats_csv, json.",
        )

    session_manager.record_export_path(session_id, report_type, str(path))
    return {
        "session_id": session_id,
        "report_type": report_type,
        "filename": path.name,
        "download_url": f"/api/sessions/{session_id}/reports/{report_type}/download",
    }


@app.get("/api/sessions/{session_id}/reports/{report_type}/download")
def download_report(session_id: str, report_type: str) -> FileResponse:
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    export_paths = session.get("export_paths") or {}
    saved = export_paths.get(report_type)
    if not saved or not Path(saved).exists():
        # Generate on demand if missing.
        res = generate_report(session_id, report_type)
        session = session_manager.get_session(session_id) or {}
        saved = (session.get("export_paths") or {}).get(res["report_type"])

    if not saved or not Path(saved).exists():
        raise HTTPException(status_code=404, detail="Report file could not be generated.")

    media_types = {
        "pdf": "application/pdf",
        "events_csv": "text/csv",
        "stats_csv": "text/csv",
        "json": "application/json",
    }
    return FileResponse(saved, media_type=media_types.get(report_type, "application/octet-stream"), filename=Path(saved).name)
