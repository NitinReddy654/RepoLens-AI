"""SQLite persistence for RepoLens AI.

Three tables back the platform:

* ``sessions``      - one row per ingested repository upload session
* ``repo_files``    - file-level metadata captured during ingestion
* ``chat_messages`` - the conversational transcript (with serialized citations)

Connections are opened per call (the SQLite recommendation for short-lived web
requests) and rows are returned as dictionaries for easy serialization.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .config import settings
from .logging_config import get_logger

logger = get_logger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def init_db() -> None:
    """Create tables if they do not already exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                label      TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS repo_files (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id     TEXT NOT NULL,
                filename       TEXT NOT NULL,
                file_extension TEXT NOT NULL,
                chunk_count    INTEGER NOT NULL DEFAULT 0,
                uploaded_at    TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
            )
            """
        )
        _ensure_column(conn, "sessions", "analysis_json", "analysis_json TEXT")
        _ensure_column(conn, "repo_files", "size_bytes", "size_bytes INTEGER DEFAULT 0")
        _ensure_column(conn, "repo_files", "line_count", "line_count INTEGER DEFAULT 0")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id     TEXT NOT NULL,
                role           TEXT NOT NULL,
                content        TEXT NOT NULL,
                model          TEXT,
                citations_json TEXT,
                created_at     TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()
    logger.info("SQLite schema ready at %s", settings.db_path)


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def create_session(session_id: str, label: str) -> None:
    ts = _now()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, label, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, label, ts, ts),
        )


def touch_session(session_id: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (_now(), session_id),
        )


def session_exists(session_id: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    return row is not None


def list_sessions() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT s.session_id, s.label, s.created_at, s.updated_at,
                   COUNT(f.id) AS file_count
            FROM sessions s
            LEFT JOIN repo_files f ON f.session_id = s.session_id
            GROUP BY s.session_id
            ORDER BY s.updated_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT session_id, label, created_at, updated_at FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return dict(row) if row else None


def delete_session(session_id: str) -> bool:
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    return cur.rowcount > 0


def reset_all() -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM chat_messages")
        conn.execute("DELETE FROM repo_files")
        conn.execute("DELETE FROM sessions")
    logger.info("All RepoLens session data cleared")


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def add_file_record(
    session_id: str,
    filename: str,
    file_extension: str,
    chunk_count: int,
    size_bytes: int = 0,
    line_count: int = 0,
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO repo_files (
                session_id, filename, file_extension, chunk_count,
                uploaded_at, size_bytes, line_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, filename, file_extension, chunk_count, _now(), size_bytes, line_count),
        )
        return int(cur.lastrowid)


def save_analysis(session_id: str, analysis: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE sessions SET analysis_json = ?, updated_at = ? WHERE session_id = ?",
            (json.dumps(analysis), _now(), session_id),
        )


def get_analysis(session_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT analysis_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if not row or not row["analysis_json"]:
        return None
    return json.loads(row["analysis_json"])


def list_files(session_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, session_id, filename, file_extension, chunk_count,
                   uploaded_at, COALESCE(size_bytes, 0) AS size_bytes,
                   COALESCE(line_count, 0) AS line_count
            FROM repo_files WHERE session_id = ? ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]


# --------------------------------------------------------------------------- #
# Chat messages
# --------------------------------------------------------------------------- #
def add_message(
    session_id: str,
    role: str,
    content: str,
    model: Optional[str] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
) -> None:
    citations_json = json.dumps(citations) if citations else None
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, model, citations_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, model, citations_json, _now()),
        )


def get_history(session_id: str) -> List[Dict[str, Any]]:
    """Return the full transcript for a session, oldest first (includes citations when stored)."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content, model, citations_json, created_at
            FROM chat_messages WHERE session_id = ? ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    messages = []
    for row in rows:
        item = dict(row)
        raw = item.pop("citations_json", None)
        item["citations"] = json.loads(raw) if raw else []
        messages.append(item)
    return messages


def get_history_pairs(session_id: str) -> List[Dict[str, str]]:
    """Return history as role/content dicts suitable for LangChain prompts."""
    return [
        {"role": row["role"], "content": row["content"]}
        for row in get_history(session_id)
    ]


def count_messages(session_id: str) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM chat_messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return int(row["n"]) if row else 0


def extension_breakdown(session_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT file_extension,
                   COUNT(*) AS file_count,
                   COALESCE(SUM(chunk_count), 0) AS chunk_count
            FROM repo_files WHERE session_id = ?
            GROUP BY file_extension ORDER BY chunk_count DESC
            """,
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]
