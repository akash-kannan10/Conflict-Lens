"""Vercel Python Function entrypoint for ConflictLens.

NOTE: Vercel serverless functions have strict bundle-size, memory, and timeout limits
that make them unsuitable for heavy PyTorch/Ultralytics YOLO, OpenCV video processing,
and ByteTrack inference. This entrypoint exposes lightweight API metadata, health,
and pure-Python endpoints, and returns clear 503 guidance when heavy CV endpoints are
invoked without a persistent Python worker host (`VITE_API_BASE_URL`).

It does NOT import Streamlit `app.py`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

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
    REVIEW_STATUSES,
    STATIONARY_CAMERA_NOTICE,
    THRESHOLD_DISCLAIMER,
)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
]

app = FastAPI(
    title=f"{APP_NAME} Serverless API",
    version=APP_VERSION,
    description=(
        "Lightweight Vercel Python Function entrypoint for ConflictLens. "
        "Connect a persistent Python worker running `backend.main:app` via "
        "`VITE_API_BASE_URL` for full YOLO/ByteTrack video analysis and persistence."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WORKER_REQUIRED_DETAIL = (
    "Heavy video processing (YOLO, OpenCV, ByteTrack, clip extraction, PDF rendering, "
    "and persistent SQLite storage) cannot run reliably inside Vercel serverless functions. "
    "Deploy `backend.main:app` on a persistent Python host (e.g., Render, Railway, Fly.io, "
    "or a VPS) and set `VITE_API_BASE_URL` in your Vercel project environment variables."
)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": "vercel-serverless",
        "heavy_processing_available": False,
        "storage_backend": "ephemeral-serverless",
        "version": APP_VERSION,
        "note": WORKER_REQUIRED_DETAIL,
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


@app.get("/api/sessions")
def list_sessions_serverless() -> Dict[str, Any]:
    return {
        "sessions": [],
        "mode": "vercel-serverless",
        "note": WORKER_REQUIRED_DETAIL,
    }


@app.post("/api/videos/validate")
@app.post("/api/analysis/jobs")
@app.post("/api/comparison")
@app.post("/api/sessions/{session_id}/reports/{report_type}")
def worker_required() -> None:
    raise HTTPException(status_code=503, detail=WORKER_REQUIRED_DETAIL)


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def worker_only_fallback(path: str) -> None:
    raise HTTPException(status_code=503, detail=WORKER_REQUIRED_DETAIL)
