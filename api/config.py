"""Centralized configuration for RepoLens AI.

All environment access funnels through a single ``Settings`` object so the rest
of the codebase never reaches into ``os.environ`` directly. This keeps tuning
values (models, chunk sizes, storage paths) in one auditable place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _resolve_path(value: str) -> str:
    """Resolve a possibly-relative path against the project root."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return str(path)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded once at import time."""

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    chat_model: str = field(default_factory=lambda: os.getenv("REPOLENS_CHAT_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("REPOLENS_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    retrieval_k: int = field(default_factory=lambda: _env_int("REPOLENS_RETRIEVAL_K", 4))
    retrieval_fetch_k: int = field(default_factory=lambda: _env_int("REPOLENS_RETRIEVAL_FETCH_K", 12))
    use_mmr: bool = field(
        default_factory=lambda: os.getenv("REPOLENS_USE_MMR", "true").lower() in ("1", "true", "yes")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("REPOLENS_CHUNK_SIZE", 1200))
    chunk_overlap: int = field(default_factory=lambda: _env_int("REPOLENS_CHUNK_OVERLAP", 200))

    db_path: str = field(
        default_factory=lambda: _resolve_path(os.getenv("REPOLENS_DB_PATH", "repolens.db"))
    )
    vector_dir: str = field(
        default_factory=lambda: _resolve_path(os.getenv("REPOLENS_VECTOR_DIR", "chroma_store"))
    )

    api_url: str = field(default_factory=lambda: os.getenv("REPOLENS_API_URL", "http://localhost:8000"))

    max_upload_bytes: int = field(
        default_factory=lambda: _env_int("REPOLENS_MAX_UPLOAD_BYTES", 2_000_000)
    )
    max_files_per_ingest: int = field(
        default_factory=lambda: _env_int("REPOLENS_MAX_FILES_PER_INGEST", 200)
    )
    cors_origins: str = field(
        default_factory=lambda: os.getenv("REPOLENS_CORS_ORIGINS", "*")
    )
    expose_error_details: bool = field(
        default_factory=lambda: os.getenv("REPOLENS_EXPOSE_ERROR_DETAILS", "false").lower()
        in ("1", "true", "yes")
    )

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.startswith("sk-"))

    @property
    def cors_origin_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw == "*":
            return ["*"]
        return [o.strip() for o in raw.split(",") if o.strip()]


settings = Settings()
