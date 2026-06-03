"""Session browser, repository statistics, and reset controls."""

from __future__ import annotations

import streamlit as st

import api_client


def _load_active_messages(session_id: str) -> None:
    ok, history = api_client.get_history(session_id)
    if not ok:
        st.session_state.messages = []
        return
    st.session_state.messages = [
        {
            "role": msg["role"],
            "content": msg["content"],
            **({"citations": msg["citations"]} if msg.get("citations") else {}),
        }
        for msg in history
    ]


def render_session_panel() -> None:
    st.sidebar.divider()
    st.sidebar.subheader("Saved repositories")

    ok, sessions = api_client.list_sessions()
    if not ok:
        st.sidebar.error(sessions)
        return

    if not sessions:
        st.sidebar.info("No repositories indexed yet. Upload files above to begin.")
        return

    options = {f"{s['label']} ({s['file_count']} files)": s["session_id"] for s in sessions}
    labels = list(options.keys())

    current_id = st.session_state.get("active_session")
    default_index = 0
    for i, sid in enumerate(options.values()):
        if sid == current_id:
            default_index = i
            break

    chosen_label = st.sidebar.radio("Active repository", labels, index=default_index)
    chosen_id = options[chosen_label]

    if chosen_id != st.session_state.get("active_session"):
        st.session_state.active_session = chosen_id
        _load_active_messages(chosen_id)
        st.rerun()

    _render_stats(chosen_id)
    _render_controls(chosen_id)


def _render_stats(session_id: str) -> None:
    ok, stats = api_client.get_stats(session_id)
    if not ok:
        return

    st.sidebar.markdown("**Repository overview**")
    col_a, col_b, col_c = st.sidebar.columns(3)
    col_a.metric("Files", stats["file_count"])
    col_b.metric("Chunks", stats["chunk_count"])
    col_c.metric("Q&A", stats["message_count"])

    if stats["by_extension"]:
        with st.sidebar.expander("File type breakdown"):
            for row in stats["by_extension"]:
                st.write(
                    f"`{row['file_extension'] or 'n/a'}` - "
                    f"{row['file_count']} files, {row['chunk_count']} chunks"
                )


def _render_controls(session_id: str) -> None:
    st.sidebar.divider()
    col_left, col_right = st.sidebar.columns(2)

    if col_left.button("Delete repo", use_container_width=True):
        ok, result = api_client.delete_session(session_id)
        if ok:
            st.session_state.active_session = None
            st.session_state.messages = []
            st.sidebar.success("Repository deleted.")
            st.rerun()
        else:
            st.sidebar.error(result)

    if col_right.button("Reset all", use_container_width=True):
        ok, result = api_client.reset_all()
        if ok:
            st.session_state.active_session = None
            st.session_state.messages = []
            st.sidebar.success("All data cleared.")
            st.rerun()
        else:
            st.sidebar.error(result)
