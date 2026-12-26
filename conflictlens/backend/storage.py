"""Storage adapter interface for local filesystem vs external object storage.

Vercel serverless functions have an ephemeral filesystem. Configure an external
persistent worker and object storage via environment variables in production.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from config import TEMP_DIR


class StorageAdapter(ABC):
    """Abstract storage interface for uploaded videos and generated artifacts."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable name of the active storage backend."""

    @abstractmethod
    def save_upload(self, filename: str, data: bytes) -> Path:
        """Persist an uploaded video temporarily and return its local path."""

    @abstractmethod
    def cleanup(self, path: Path) -> None:
        """Safely remove a temporary file if it exists."""


class LocalStorageAdapter(StorageAdapter):
    """Local disk storage adapter for self-hosted / persistent Python workers."""

    def __init__(self, base_dir: Path = TEMP_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def backend_name(self) -> str:
        return "local-disk"

    def save_upload(self, filename: str, data: bytes) -> Path:
        # Never trust raw uploaded filenames; sanitize via basename and stem hash prefix.
        safe_suffix = Path(filename).suffix.lower()
        import hashlib

        digest = hashlib.sha256(data).hexdigest()[:16]
        target = self.base_dir / f"upload_{digest}{safe_suffix}"
        if not target.exists():
            target.write_bytes(data)
        return target

    def cleanup(self, path: Path) -> None:
        try:
            if path and path.exists() and path.is_file():
                path.unlink()
        except OSError:
            pass


def get_storage_adapter() -> StorageAdapter:
    """Return configured storage adapter based on STORAGE_BACKEND env var."""
    backend = os.getenv("STORAGE_BACKEND", "local").strip().lower()
    if backend == "s3":
        # Clean extension point: requires boto3 + S3_* env vars on a persistent worker.
        raise NotImplementedError(
            "S3 storage adapter requires configuring boto3 and S3_BUCKET/S3_REGION credentials "
            "on your persistent worker host. Using local disk is supported out of the box."
        )
    return LocalStorageAdapter()
