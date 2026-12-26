"""Vercel serverless entrypoint.

This module uses the lightweight ConflictLens API implementation under
``conflictlens/api/index.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFLICTLENS_ROOT = PROJECT_ROOT / "conflictlens"

for path in (str(PROJECT_ROOT), str(CONFLICTLENS_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from conflictlens.api.index import app

__all__ = ["app"]
