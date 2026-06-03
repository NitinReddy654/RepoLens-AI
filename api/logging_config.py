"""Logging setup for RepoLens AI.

Provides a single ``configure_logging`` entry point plus a ``get_logger``
helper so every module emits consistently formatted, timestamped records to
both stdout and a rotating-style log file.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .config import BASE_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_LOG_DIR = BASE_DIR / "logs"
_LOG_FILE = _LOG_DIR / "repolens.log"
_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Initialise root logging handlers exactly once."""
    global _configured
    if _configured:
        return

    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(_LOG_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(stream_handler)
    root.addHandler(file_handler)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger, configuring logging on first use."""
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
