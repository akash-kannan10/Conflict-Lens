"""Asynchronous background job manager for heavy YOLO/ByteTrack video analysis."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class AnalysisJob:
    """Tracks lifecycle, progress, and outcome of one video-analysis task."""

    job_id: str
    session_name: str
    status: str = "queued"  # queued | running | completed | failed
    progress: float = 0.0
    message: str = "Queued for processing"
    session_id: Optional[str] = None
    error: Optional[str] = None
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class JobManager:
    """Thread-safe in-process job tracker for persistent Python workers."""

    def __init__(self, max_workers: int = 1) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, AnalysisJob] = {}
        # Single worker by default to avoid saturating CPU/RAM with concurrent YOLO jobs.
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers))

    def create_job(self, session_name: str) -> AnalysisJob:
        job_id = f"JOB-{uuid.uuid4().hex[:8].upper()}"
        job = AnalysisJob(job_id=job_id, session_name=session_name)
        with self._lock:
            self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        session_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0.0, min(1.0, float(progress)))
            if message is not None:
                job.message = message
            if session_id is not None:
                job.session_id = session_id
            if error is not None:
                job.error = error
            job.updated_at = _utc_now()

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        self._executor.submit(fn, *args, **kwargs)
