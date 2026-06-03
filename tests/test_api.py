"""Smoke tests for the RepoLens AI backend.

These tests exercise the HTTP surface end to end without contacting OpenAI:
the ingestion chunker and the RAG engine are monkeypatched so the suite runs
fast and offline while still validating routing, persistence, validation, and
session lifecycle behaviour.
"""

from __future__ import annotations

import os
import tempfile

import pytest

# Configure an isolated, throwaway environment BEFORE importing the app so the
# config singleton picks up test paths and a dummy key.
_TMP = tempfile.mkdtemp(prefix="repolens_test_")
os.environ["REPOLENS_DB_PATH"] = os.path.join(_TMP, "test.db")
os.environ["REPOLENS_VECTOR_DIR"] = os.path.join(_TMP, "chroma")
os.environ["OPENAI_API_KEY"] = "sk-test-dummy-key"

from fastapi.testclient import TestClient  # noqa: E402

from api import main  # noqa: E402
from api.schemas import Citation  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    # Avoid real embeddings/LLM calls.
    def fake_chunk_file(filename, raw_bytes, session_id, uploaded_at):
        return [
            Document(
                page_content=raw_bytes.decode("utf-8", errors="ignore") or "placeholder",
                metadata={
                    "session_id": session_id,
                    "filename": filename,
                    "file_extension": "." + filename.rsplit(".", 1)[-1],
                    "chunk_index": 0,
                    "uploaded_at": uploaded_at,
                },
            )
        ]

    def fake_index_documents(documents):
        return len(documents)

    def fake_delete_vectors(session_id):
        return True

    def fake_reset_vectors():
        return None

    def fake_answer(question, session_id, history, model=None, analysis=None):
        return {
            "answer": f"Stubbed answer for: {question}",
            "citations": [
                Citation(
                    filename="example.py",
                    file_extension=".py",
                    chunk_index=0,
                    snippet="def handler(): ...",
                    relevance_score=0.91,
                )
            ],
            "query_intent": "general",
            "analysis_context_used": bool(analysis),
        }

    monkeypatch.setattr(main, "chunk_file", fake_chunk_file)
    monkeypatch.setattr(main, "index_documents", fake_index_documents)
    monkeypatch.setattr(main, "delete_session_vectors", fake_delete_vectors)
    monkeypatch.setattr(main, "reset_vectors", fake_reset_vectors)
    monkeypatch.setattr(main, "answer_question", fake_answer)

    with TestClient(main.app) as test_client:
        test_client.delete("/reset")
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "repolens-ai"


def test_sessions_start_empty(client):
    resp = client.get("/sessions")
    assert resp.status_code == 200
    assert resp.json() == []


def test_chat_unknown_session_returns_404(client):
    resp = client.post(
        "/chat",
        json={"question": "What does this do?", "session_id": "missing", "model": "gpt-4o-mini"},
    )
    assert resp.status_code == 404


def test_ingest_rejects_unsupported_files(client):
    files = [("files", ("notes.exe", b"binary", "application/octet-stream"))]
    resp = client.post("/ingest", files=files, data={"label": "bad"})
    assert resp.status_code == 400


def test_full_lifecycle(client):
    # Ingest
    files = [
        ("files", ("main.py", b"print('hello world')", "text/x-python")),
        ("files", ("README.md", b"# Title\nsome docs", "text/markdown")),
    ]
    resp = client.post("/ingest", files=files, data={"label": "demo-repo"})
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]
    assert resp.json()["total_chunks"] == 2

    # Listed
    sessions = client.get("/sessions").json()
    assert any(s["session_id"] == session_id for s in sessions)

    # Detail + stats
    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["label"] == "demo-repo"
    assert len(detail["files"]) == 2

    stats = client.get(f"/sessions/{session_id}/stats").json()
    assert stats["file_count"] == 2
    assert stats["chunk_count"] == 2

    # Chat (stubbed)
    chat = client.post(
        "/chat",
        json={"question": "What is here?", "session_id": session_id, "model": "gpt-4o-mini"},
    )
    assert chat.status_code == 200
    assert chat.json()["citations"]

    # History reflects the exchange
    history = client.get(f"/sessions/{session_id}/history").json()
    assert len(history) == 2

    # Insights (static analysis from ingest)
    insights = client.get(f"/sessions/{session_id}/insights")
    assert insights.status_code == 200
    body = insights.json()
    assert body["file_count"] == 2
    assert "languages" in body

    # Repository health (GET /health?session_id=...)
    repo_health = client.get("/health", params={"session_id": session_id})
    assert repo_health.status_code == 200
    health_body = repo_health.json()
    assert 0 <= health_body["health_score"] <= 100
    assert "score_breakdown" in health_body
    assert "recommendations" in health_body

    session_health = client.get(f"/sessions/{session_id}/health")
    assert session_health.status_code == 200
    assert session_health.json()["health_score"] == health_body["health_score"]

    # Impact (RAG stubbed via answer_question patch on impact endpoint)
    impact = client.get(
        f"/sessions/{session_id}/impact",
        params={"file": "main.py", "include_rag": "false"},
    )
    assert impact.status_code == 200
    assert "target_file" in impact.json()

    # Delete
    deleted = client.delete(f"/sessions/{session_id}")
    assert deleted.status_code == 200
    assert client.get(f"/sessions/{session_id}").status_code == 404
