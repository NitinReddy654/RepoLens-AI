"""Repository ingestion panel for the RepoLens AI sidebar."""

from __future__ import annotations

import mimetypes

import streamlit as st

import api_client

SUPPORTED_TYPES = ["py", "js", "ts", "tsx", "jsx", "md", "txt", "json", "yaml", "yml", "html", "css"]


def render_upload_panel() -> None:
    st.sidebar.subheader("Ingest a repository")
    st.sidebar.caption("Drop source, docs, and config files to build a RAG knowledge base.")

    label = st.sidebar.text_input("Repository label", value="", placeholder="e.g. payments-service")
    uploaded = st.sidebar.file_uploader(
        "Select files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        key="repo_uploader",
    )

    if st.sidebar.button("Index repository", use_container_width=True, type="primary"):
        if not uploaded:
            st.sidebar.warning("Please choose at least one file to index.")
            return

        payload = []
        for file in uploaded:
            mime = file.type or mimetypes.guess_type(file.name)[0] or "text/plain"
            payload.append((file.name, file.getvalue(), mime))

        with st.spinner("Chunking and embedding your repository..."):
            ok, result = api_client.ingest_repository(payload, label.strip() or "Untitled repository")

        if not ok:
            st.sidebar.error(result)
            return

        st.session_state.active_session = result["session_id"]
        st.session_state.messages = []
        st.sidebar.success(
            f"Indexed {len(result['files'])} file(s) into {result['total_chunks']} chunks."
        )
        st.rerun()
