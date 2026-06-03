"""RepoLens AI - Streamlit frontend entry point."""

from __future__ import annotations

import streamlit as st

import api_client
from chat_panel import render_chat_panel
from insights_panel import render_insights_panel
from session_panel import render_session_panel
from upload_panel import render_upload_panel

st.set_page_config(
    page_title="RepoLens AI",
    page_icon="RL",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("active_session", None)
    st.session_state.setdefault("model", "gpt-4o-mini")
    st.session_state.setdefault("architecture_overview", None)


def _render_header() -> None:
    st.title("RepoLens AI")
    st.caption(
        "Generative AI codebase intelligence: RAG chat, source-grounded citations, "
        "architecture synthesis, retrieval context, and change-impact reasoning."
    )

    ok, health = api_client.check_health()
    if not ok:
        st.warning(f"Backend not reachable: {health}")
    elif not health.get("openai_configured"):
        st.warning(
            "OPENAI_API_KEY is not configured. Insights and chat synthesis require a valid key."
        )


def main() -> None:
    _init_state()
    _render_header()

    st.sidebar.title("Workspace")
    st.sidebar.selectbox("Answer model", options=["gpt-4o-mini", "gpt-4o"], key="model")
    render_upload_panel()
    render_session_panel()

    tab_chat, tab_insights = st.tabs(["RAG chat", "Insights dashboard"])
    with tab_chat:
        render_chat_panel()
    with tab_insights:
        render_insights_panel()

    st.sidebar.divider()
    st.sidebar.caption("RepoLens AI - Nitin Reddy Bommidi")


main()
