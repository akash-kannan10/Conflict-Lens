"""Reports & Session Management page: PDF/CSV/JSON exports and local session deletion."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

from config import REPORTS_DIR
from core.report_generator import (
    export_events_csv,
    export_road_user_stats_csv,
    export_summary_json,
    generate_pdf_report,
)
from core.session_manager import SessionManager
from ui.styles import banner, empty_state, page_header


def render_reports(
    session_manager: SessionManager,
    session: Optional[Dict[str, Any]],
    events: List[Dict[str, Any]],
    sessions: List[Dict[str, Any]],
    on_session_deleted: Callable[[str], None],
) -> None:
    page_header(
        "Reports & Session Management",
        "Export structured PDF reports, CSV datasets, and JSON summaries—or delete locally stored sessions and generated files.",
    )

    if session is None:
        empty_state(
            "No Active Session to Export",
            "Analyze a video in <b>Analyze Video</b> to generate downloadable road-safety screening reports.",
        )
    else:
        sid = session["session_id"]
        banner(
            f"Exports are generated strictly from real session <code>{sid}</code> ({session['session_name']}) "
            f"stored locally in SQLite. No fabricated data is ever inserted.",
            "info",
        )

        st.markdown("### Generate Downloadable Exports")
        e1, e2, e3, e4 = st.columns(4)

        with e1:
            if st.button("Generate PDF Report", type="primary", use_container_width=True):
                with st.spinner("Rendering ReportLab PDF with charts & heatmaps..."):
                    pdf_path = generate_pdf_report(session, events, REPORTS_DIR / f"{sid}_report.pdf")
                    session_manager.record_export_path(sid, "pdf", str(pdf_path))
                    st.session_state[f"export_pdf_{sid}"] = str(pdf_path)
                    st.success("PDF generated.")

            pdf_saved = st.session_state.get(f"export_pdf_{sid}") or (session.get("export_paths") or {}).get("pdf")
            if pdf_saved and Path(pdf_saved).exists():
                with open(pdf_saved, "rb") as fh:
                    st.download_button(
                        "Download PDF Report",
                        data=fh.read(),
                        file_name=Path(pdf_saved).name,
                        mime="application/pdf",
                        use_container_width=True,
                    )

        with e2:
            if st.button("Export Events CSV", use_container_width=True):
                csv_path = export_events_csv(events, REPORTS_DIR / f"{sid}_events.csv")
                session_manager.record_export_path(sid, "events_csv", str(csv_path))
                st.session_state[f"export_evcsv_{sid}"] = str(csv_path)
                st.success("Events CSV generated.")

            evcsv_saved = st.session_state.get(f"export_evcsv_{sid}") or (session.get("export_paths") or {}).get("events_csv")
            if evcsv_saved and Path(evcsv_saved).exists():
                with open(evcsv_saved, "rb") as fh:
                    st.download_button(
                        "Download Events CSV",
                        data=fh.read(),
                        file_name=Path(evcsv_saved).name,
                        mime="text/csv",
                        use_container_width=True,
                    )

        with e3:
            if st.button("Export Road-User Stats CSV", use_container_width=True):
                scsv_path = export_road_user_stats_csv(session, REPORTS_DIR / f"{sid}_road_user_stats.csv")
                session_manager.record_export_path(sid, "stats_csv", str(scsv_path))
                st.session_state[f"export_scsv_{sid}"] = str(scsv_path)
                st.success("Stats CSV generated.")

            scsv_saved = st.session_state.get(f"export_scsv_{sid}") or (session.get("export_paths") or {}).get("stats_csv")
            if scsv_saved and Path(scsv_saved).exists():
                with open(scsv_saved, "rb") as fh:
                    st.download_button(
                        "Download Stats CSV",
                        data=fh.read(),
                        file_name=Path(scsv_saved).name,
                        mime="text/csv",
                        use_container_width=True,
                    )

        with e4:
            if st.button("Export JSON Summary", use_container_width=True):
                json_path = export_summary_json(session, events, REPORTS_DIR / f"{sid}_summary.json")
                session_manager.record_export_path(sid, "json", str(json_path))
                st.session_state[f"export_json_{sid}"] = str(json_path)
                st.success("JSON summary generated.")

            json_saved = st.session_state.get(f"export_json_{sid}") or (session.get("export_paths") or {}).get("json")
            if json_saved and Path(json_saved).exists():
                with open(json_saved, "rb") as fh:
                    st.download_button(
                        "Download JSON Summary",
                        data=fh.read(),
                        file_name=Path(json_saved).name,
                        mime="application/json",
                        use_container_width=True,
                    )

        st.caption(f"Local export folder: `{REPORTS_DIR}`")

    st.markdown("---")
    st.markdown("### Stored Local Sessions (SQLite)")
    if not sessions:
        st.info("No sessions are currently stored in the local database.")
        return

    rows = []
    for s in sessions:
        st_d = s.get("stats") or {}
        ex_d = s.get("exposure") or {}
        rows.append(
            {
                "Session ID": s["session_id"],
                "Label": s["session_name"],
                "Created (UTC)": s["created_at"],
                "Road Users": st_d.get("unique_road_users", 0),
                "Zone Passages": ex_d.get("zone_passages", 0),
                "Candidates": st_d.get("conflict_candidates", 0),
                "Video": (s.get("video_metadata") or {}).get("filename", ""),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    d1, d2 = st.columns([2, 1])
    with d1:
        del_target = st.selectbox(
            "Select Session to Delete",
            options=[s["session_id"] for s in sessions],
            format_func=lambda x: next(
                (f"{s['session_name']} ({x})" for s in sessions if s["session_id"] == x), x
            ),
        )
    with d2:
        delete_files = st.checkbox("Also delete generated clips, videos & reports", value=True)
        confirm = st.checkbox("Confirm permanent deletion", value=False)
        if st.button("Delete Selected Session", type="secondary", disabled=not confirm, use_container_width=True):
            res = session_manager.delete_session(del_target, delete_files=delete_files)
            if res.get("deleted"):
                st.success(
                    f"Deleted session `{del_target}` and removed {len(res.get('removed_files', []))} generated file(s)."
                )
                on_session_deleted(del_target)
                st.rerun()
            else:
                st.error("Session could not be deleted.")
