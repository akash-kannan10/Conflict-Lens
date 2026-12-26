"""Local SQLite persistence for ConflictLens analysis sessions, events, and reviews."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from config import DB_PATH, REVIEW_STATUSES


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class SessionManager:
    """Manages local SQLite storage for analysis sessions, candidates, reviews, and exports."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    session_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    video_metadata_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    exposure_json TEXT NOT NULL,
                    pet_summary_json TEXT NOT NULL,
                    trajectories_json TEXT NOT NULL,
                    track_classes_json TEXT NOT NULL,
                    zone_intervals_json TEXT NOT NULL,
                    model_info_json TEXT NOT NULL,
                    annotated_video_path TEXT,
                    preview_frame_path TEXT,
                    export_paths_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS conflict_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    track_id_first INTEGER NOT NULL,
                    track_id_second INTEGER NOT NULL,
                    class_first TEXT NOT NULL,
                    class_second TEXT NOT NULL,
                    pair_category TEXT NOT NULL,
                    movement_type TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    is_overlap INTEGER NOT NULL,
                    pet_seconds REAL,
                    overlap_duration_sec REAL NOT NULL,
                    event_timestamp REAL NOT NULL,
                    first_entry_time REAL NOT NULL,
                    first_exit_time REAL NOT NULL,
                    second_entry_time REAL NOT NULL,
                    second_exit_time REAL NOT NULL,
                    confidence_first REAL NOT NULL,
                    confidence_second REAL NOT NULL,
                    min_confidence REAL NOT NULL,
                    involves_pedestrian INTEGER NOT NULL,
                    involves_two_wheeler INTEGER NOT NULL,
                    involves_animal INTEGER NOT NULL,
                    is_low_confidence INTEGER NOT NULL,
                    reliability_flags_json TEXT NOT NULL,
                    event_point_json TEXT NOT NULL,
                    trajectory_first_json TEXT NOT NULL,
                    trajectory_second_json TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'Needs Review',
                    review_notes TEXT NOT NULL DEFAULT '',
                    clip_path TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_events_session
                    ON conflict_events(session_id);
                """
            )

    def save_session(
        self,
        session_id: str,
        session_name: str,
        video_metadata: Dict[str, Any],
        config: Dict[str, Any],
        stats: Dict[str, Any],
        exposure: Dict[str, Any],
        pet_summary: Dict[str, Any],
        events: Sequence[Dict[str, Any]],
        trajectories: Dict[str, Any],
        track_classes: Dict[str, str],
        zone_intervals: Sequence[Dict[str, Any]],
        model_info: Dict[str, Any],
        annotated_video_path: Optional[str] = None,
        preview_frame_path: Optional[str] = None,
        export_paths: Optional[Dict[str, str]] = None,
    ) -> str:
        """Persist a completed (or safely stopped) analysis session and its events."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, session_name, created_at, video_metadata_json,
                    config_json, stats_json, exposure_json, pet_summary_json,
                    trajectories_json, track_classes_json, zone_intervals_json,
                    model_info_json, annotated_video_path, preview_frame_path,
                    export_paths_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    session_name,
                    now,
                    json.dumps(video_metadata),
                    json.dumps(config),
                    json.dumps(stats),
                    json.dumps(exposure),
                    json.dumps(pet_summary),
                    json.dumps(trajectories),
                    json.dumps(track_classes),
                    json.dumps(list(zone_intervals)),
                    json.dumps(model_info),
                    annotated_video_path,
                    preview_frame_path,
                    json.dumps(export_paths or {}),
                ),
            )

            conn.execute("DELETE FROM conflict_events WHERE session_id = ?", (session_id,))
            for ev in events:
                conn.execute(
                    """
                    INSERT INTO conflict_events (
                        event_id, session_id, zone_id, track_id_first, track_id_second,
                        class_first, class_second, pair_category, movement_type,
                        event_type, is_overlap, pet_seconds, overlap_duration_sec,
                        event_timestamp, first_entry_time, first_exit_time,
                        second_entry_time, second_exit_time, confidence_first,
                        confidence_second, min_confidence, involves_pedestrian,
                        involves_two_wheeler, involves_animal, is_low_confidence,
                        reliability_flags_json, event_point_json,
                        trajectory_first_json, trajectory_second_json,
                        review_status, review_notes, clip_path, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(ev["event_id"]),
                        session_id,
                        str(ev.get("zone_id", "zone_1")),
                        int(ev["track_id_first"]),
                        int(ev["track_id_second"]),
                        str(ev["class_first"]),
                        str(ev["class_second"]),
                        str(ev["pair_category"]),
                        str(ev["movement_type"]),
                        str(ev["event_type"]),
                        1 if ev.get("is_overlap") else 0,
                        ev.get("pet_seconds"),
                        float(ev.get("overlap_duration_sec", 0.0)),
                        float(ev.get("event_timestamp", 0.0)),
                        float(ev.get("first_entry_time", 0.0)),
                        float(ev.get("first_exit_time", 0.0)),
                        float(ev.get("second_entry_time", 0.0)),
                        float(ev.get("second_exit_time", 0.0)),
                        float(ev.get("confidence_first", 0.0)),
                        float(ev.get("confidence_second", 0.0)),
                        float(ev.get("min_confidence", 0.0)),
                        1 if ev.get("involves_pedestrian") else 0,
                        1 if ev.get("involves_two_wheeler") else 0,
                        1 if ev.get("involves_animal") else 0,
                        1 if ev.get("is_low_confidence") else 0,
                        json.dumps(ev.get("reliability_flags", [])),
                        json.dumps(list(ev.get("event_point", (0.0, 0.0)))),
                        json.dumps(ev.get("trajectory_first", [])),
                        json.dumps(ev.get("trajectory_second", [])),
                        str(ev.get("review_status", "Needs Review")),
                        str(ev.get("review_notes", "")),
                        ev.get("clip_path"),
                        now,
                    ),
                )
        return session_id

    def _row_to_session(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "session_name": row["session_name"],
            "created_at": row["created_at"],
            "video_metadata": json.loads(row["video_metadata_json"]),
            "config": json.loads(row["config_json"]),
            "stats": json.loads(row["stats_json"]),
            "exposure": json.loads(row["exposure_json"]),
            "pet_summary": json.loads(row["pet_summary_json"]),
            "trajectories": json.loads(row["trajectories_json"]),
            "track_classes": json.loads(row["track_classes_json"]),
            "zone_intervals": json.loads(row["zone_intervals_json"]),
            "model_info": json.loads(row["model_info_json"]),
            "annotated_video_path": row["annotated_video_path"],
            "preview_frame_path": row["preview_frame_path"],
            "export_paths": json.loads(row["export_paths_json"] or "{}"),
        }

    def _row_to_event(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "event_id": row["event_id"],
            "session_id": row["session_id"],
            "zone_id": row["zone_id"],
            "track_id_first": row["track_id_first"],
            "track_id_second": row["track_id_second"],
            "class_first": row["class_first"],
            "class_second": row["class_second"],
            "pair_category": row["pair_category"],
            "movement_type": row["movement_type"],
            "event_type": row["event_type"],
            "is_overlap": bool(row["is_overlap"]),
            "pet_seconds": row["pet_seconds"],
            "overlap_duration_sec": row["overlap_duration_sec"],
            "event_timestamp": row["event_timestamp"],
            "first_entry_time": row["first_entry_time"],
            "first_exit_time": row["first_exit_time"],
            "second_entry_time": row["second_entry_time"],
            "second_exit_time": row["second_exit_time"],
            "confidence_first": row["confidence_first"],
            "confidence_second": row["confidence_second"],
            "min_confidence": row["min_confidence"],
            "involves_pedestrian": bool(row["involves_pedestrian"]),
            "involves_two_wheeler": bool(row["involves_two_wheeler"]),
            "involves_animal": bool(row["involves_animal"]),
            "is_low_confidence": bool(row["is_low_confidence"]),
            "reliability_flags": json.loads(row["reliability_flags_json"]),
            "event_point": json.loads(row["event_point_json"]),
            "trajectory_first": json.loads(row["trajectory_first_json"]),
            "trajectory_second": json.loads(row["trajectory_second_json"]),
            "review_status": row["review_status"],
            "review_notes": row["review_notes"],
            "clip_path": row["clip_path"],
            "updated_at": row["updated_at"],
        }

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Return lightweight session summaries ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, session_name, created_at, video_metadata_json,
                       stats_json, exposure_json, pet_summary_json, config_json,
                       export_paths_json
                FROM sessions
                ORDER BY created_at DESC
                """
            ).fetchall()
        summaries: List[Dict[str, Any]] = []
        for r in rows:
            summaries.append(
                {
                    "session_id": r["session_id"],
                    "session_name": r["session_name"],
                    "created_at": r["created_at"],
                    "video_metadata": json.loads(r["video_metadata_json"]),
                    "stats": json.loads(r["stats_json"]),
                    "exposure": json.loads(r["exposure_json"]),
                    "pet_summary": json.loads(r["pet_summary_json"]),
                    "config": json.loads(r["config_json"]),
                    "export_paths": json.loads(r["export_paths_json"] or "{}"),
                }
            )
        return summaries

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return self._row_to_session(row) if row else None

    def get_events(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conflict_events
                WHERE session_id = ?
                ORDER BY event_timestamp ASC, track_id_first ASC
                """,
                (session_id,),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def update_event_review(self, event_id: str, review_status: str, review_notes: str) -> bool:
        """Update human review decision and notes for one conflict candidate."""
        status = review_status if review_status in REVIEW_STATUSES else "Needs Review"
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE conflict_events
                SET review_status = ?, review_notes = ?, updated_at = ?
                WHERE event_id = ?
                """,
                (status, str(review_notes).strip(), _utc_now_iso(), event_id),
            )
            return cur.rowcount > 0

    def record_export_path(self, session_id: str, export_key: str, file_path: str) -> None:
        session = self.get_session(session_id)
        if not session:
            return
        exports = dict(session.get("export_paths") or {})
        exports[export_key] = str(file_path)
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET export_paths_json = ? WHERE session_id = ?",
                (json.dumps(exports), session_id),
            )

    def delete_session(self, session_id: str, delete_files: bool = True) -> Dict[str, Any]:
        """Delete a session, its conflict events, and optionally all associated generated files."""
        session = self.get_session(session_id)
        if not session:
            return {"deleted": False, "removed_files": []}

        removed_files: List[str] = []
        if delete_files:
            events = self.get_events(session_id)
            candidate_paths: List[Optional[str]] = [
                session.get("annotated_video_path"),
                session.get("preview_frame_path"),
                (session.get("video_metadata") or {}).get("path"),
            ]
            candidate_paths.extend((session.get("export_paths") or {}).values())
            candidate_paths.extend(ev.get("clip_path") for ev in events)

            for raw_p in candidate_paths:
                if not raw_p:
                    continue
                p = Path(raw_p)
                try:
                    if p.exists() and p.is_file():
                        p.unlink()
                        removed_files.append(str(p))
                except OSError:
                    pass

        with self._connect() as conn:
            conn.execute("DELETE FROM conflict_events WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

        return {"deleted": True, "removed_files": removed_files}
