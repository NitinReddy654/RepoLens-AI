"""Thin HTTP client used by the Streamlit UI to reach the RepoLens backend."""

from __future__ import annotations

import os
from typing import Any, List, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("REPOLENS_API_URL", "http://localhost:8000").rstrip("/")
_TIMEOUT = 120


def _safe_request(method: str, path: str, **kwargs) -> Tuple[bool, Any]:
    url = f"{API_URL}{path}"
    try:
        response = requests.request(method, url, timeout=_TIMEOUT, **kwargs)
    except requests.exceptions.ConnectionError:
        return False, "Cannot reach the RepoLens backend. Is the API running?"
    except requests.exceptions.RequestException as exc:
        return False, f"Request error: {exc}"

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return False, f"{response.status_code}: {detail}"

    try:
        return True, response.json()
    except ValueError:
        return True, response.text


def check_health() -> Tuple[bool, Any]:
    return _safe_request("GET", "/health")


def ingest_repository(files: List[Tuple[str, bytes, str]], label: str) -> Tuple[bool, Any]:
    multipart = [("files", (name, content, mime)) for name, content, mime in files]
    return _safe_request("POST", "/ingest", files=multipart, data={"label": label})


def ask_question(question: str, session_id: str, model: str) -> Tuple[bool, Any]:
    payload = {"question": question, "session_id": session_id, "model": model}
    return _safe_request("POST", "/chat", json=payload)


def list_sessions() -> Tuple[bool, Any]:
    return _safe_request("GET", "/sessions")


def get_session_detail(session_id: str) -> Tuple[bool, Any]:
    return _safe_request("GET", f"/sessions/{session_id}")


def get_history(session_id: str) -> Tuple[bool, Any]:
    return _safe_request("GET", f"/sessions/{session_id}/history")


def get_stats(session_id: str) -> Tuple[bool, Any]:
    return _safe_request("GET", f"/sessions/{session_id}/stats")


def get_insights(session_id: str) -> Tuple[bool, Any]:
    return _safe_request("GET", f"/sessions/{session_id}/insights")


def get_repository_health(session_id: str) -> Tuple[bool, Any]:
    """Repository health score (GET /health?session_id=...)."""
    return _safe_request("GET", "/health", params={"session_id": session_id})


def get_architecture(session_id: str, model: str = None) -> Tuple[bool, Any]:
    params = {}
    if model:
        params["model"] = model
    return _safe_request("GET", f"/sessions/{session_id}/architecture", params=params)


def get_change_impact(session_id: str, filename: str, include_rag: bool = True) -> Tuple[bool, Any]:
    return _safe_request(
        "GET",
        f"/sessions/{session_id}/impact",
        params={"file": filename, "include_rag": str(include_rag).lower()},
    )


def delete_session(session_id: str) -> Tuple[bool, Any]:
    return _safe_request("DELETE", f"/sessions/{session_id}")


def reset_all() -> Tuple[bool, Any]:
    return _safe_request("DELETE", "/reset")
