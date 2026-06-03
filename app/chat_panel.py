"""Conversational chat surface with ranked source citations."""

from __future__ import annotations

import streamlit as st

import api_client

SUGGESTED_PROMPTS = [
    "Generate a source-grounded architecture overview.",
    "What are the riskiest parts of this codebase?",
    "Which files are most tightly coupled?",
    "What context did retrieval use for the main API routes?",
    "If I modify main.py, what files may be affected?",
]


def _relevance_label(score: float | None) -> str:
    if score is None:
        return ""
    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def _render_citations(citations: list) -> None:
    if not citations:
        return
    with st.expander(f"Grounded sources ({len(citations)})", expanded=True):
        for i, cite in enumerate(citations, start=1):
            score = cite.get("relevance_score")
            rel = _relevance_label(score)
            score_txt = f" | retrieval rank **{score:.0%}** ({rel})" if score is not None else ""
            st.markdown(
                f"**{i}. `{cite['filename']}`** "
                f"- chunk `{cite['chunk_index']}` "
                f"- `{cite.get('file_extension') or 'n/a'}`{score_txt}"
            )
            st.code(cite["snippet"], language="text")


def render_chat_panel() -> None:
    session_id = st.session_state.get("active_session")

    if not session_id:
        st.info(
            "Upload a repository from the sidebar, then ask grounded GenAI questions "
            "about architecture, risks, dependencies, retrieval context, or change impact."
        )
        st.markdown("#### Suggested questions")
        cols = st.columns(2)
        for idx, prompt in enumerate(SUGGESTED_PROMPTS):
            if cols[idx % 2].button(prompt, key=f"suggest_{idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()
        return

    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("query_intent"):
                st.caption(f"Analysis mode: `{message['query_intent']}`")
            if message.get("citations"):
                _render_citations(message["citations"])

    pending = st.session_state.pop("pending_prompt", None)
    prompt = pending or st.chat_input("Ask a source-grounded RAG question...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving repository context and reasoning..."):
            ok, result = api_client.ask_question(
                prompt, session_id, st.session_state.get("model", "gpt-4o-mini")
            )

        if not ok:
            st.error(result)
            st.session_state.messages.pop()
            return

        if result.get("query_intent"):
            st.caption(
                f"Mode: `{result['query_intent']}`"
                + (" | static analysis injected" if result.get("analysis_context_used") else "")
            )
        st.markdown(result["answer"])
        _render_citations(result["citations"])
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "citations": result["citations"],
                "query_intent": result.get("query_intent"),
            }
        )
