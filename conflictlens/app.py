"""ConflictLens — Main Streamlit application entrypoint."""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, HACKATHON_NAME, NAV_PAGES
from core.session_manager import SessionManager
from ui.about import render_about
from ui.comparison import render_comparison
from ui.dashboard import render_dashboard
from ui.heatmaps import render_heatmaps
from ui.investigation import render_investigation
from ui.recommendations import render_recommendations
from ui.reports import render_reports
from ui.styles import inject_theme
from ui.video_analysis import render_video_analysis

st.set_page_config(
    page_title=f"{APP_NAME} — Road Safety Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_theme()
    session_manager = SessionManager()
    sessions = session_manager.list_sessions()

    # Initialize active session pointer safely
    if "active_session_id" not in st.session_state:
        st.session_state["active_session_id"] = sessions[0]["session_id"] if sessions else None
    elif st.session_state["active_session_id"] and not any(
        s["session_id"] == st.session_state["active_session_id"] for s in sessions
    ):
        st.session_state["active_session_id"] = sessions[0]["session_id"] if sessions else None

    with st.sidebar:
        st.markdown(
            f"""
            <div class="cl-brand">
                <div class="cl-brand-name">◈ {APP_NAME}</div>
                <div class="cl-brand-sub">Road Safety Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**Active Analysis Session**")
        if sessions:
            sid_list = [s["session_id"] for s in sessions]
            current_sid = st.session_state.get("active_session_id")
            idx = sid_list.index(current_sid) if current_sid in sid_list else 0
            selected_sid = st.selectbox(
                "Session",
                options=sid_list,
                index=idx,
                label_visibility="collapsed",
                format_func=lambda x: next(
                    (f"{s['session_name']} ({x})" for s in sessions if s["session_id"] == x), x
                ),
            )
            st.session_state["active_session_id"] = selected_sid
            sel_meta = next((s for s in sessions if s["session_id"] == selected_sid), None)
            if sel_meta:
                st.caption(
                    f"Date: `{sel_meta['created_at'][:10]}` · "
                    f"Passages: **{sel_meta['exposure'].get('zone_passages', 0)}** · "
                    f"Candidates: **{sel_meta['stats'].get('conflict_candidates', 0)}**"
                )
        else:
            st.caption("No saved sessions yet. Analyze a video to begin.")

        st.markdown("---")
        st.caption(
            f"Local-first · Zero external APIs\n\n"
            f"{HACKATHON_NAME}"
        )

    active_sid = st.session_state.get("active_session_id")
    active_session = session_manager.get_session(active_sid) if active_sid else None
    active_events = session_manager.get_events(active_sid) if active_sid else []

    def _on_created(new_sid: str) -> None:
        st.session_state["active_session_id"] = new_sid

    def _on_deleted(deleted_sid: str) -> None:
        if st.session_state.get("active_session_id") == deleted_sid:
            st.session_state["active_session_id"] = None

    if page == "Overview":
        render_dashboard(active_session, active_events, session_count=len(sessions))
    elif page == "Analyze Video":
        render_video_analysis(session_manager, on_session_created=_on_created)
    elif page == "Conflict Investigation":
        render_investigation(session_manager, active_session, active_events)
    elif page == "Heatmaps":
        render_heatmaps(active_session, active_events)
    elif page == "Recommendations":
        render_recommendations(active_session, active_events)
    elif page == "Before-and-After Comparison":
        render_comparison(session_manager, sessions)
    elif page == "Reports":
        render_reports(session_manager, active_session, active_events, sessions, on_session_deleted=_on_deleted)
    elif page == "About and Limitations":
        render_about()


if __name__ == "__main__":
    main()
