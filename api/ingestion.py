"""Repository file parsing and language-aware chunking.

Source files, documentation and configuration files each benefit from
different splitting strategies. This module decodes uploaded bytes, picks an
appropriate ``RecursiveCharacterTextSplitter`` per file type, and emits
LangChain ``Document`` objects enriched with metadata used both for retrieval
filtering and for building source citations.
"""

from __future__ import annotations

from typing import Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from .config import settings
from .logging_config import get_logger

logger = get_logger(__name__)

# Extensions the platform accepts for ingestion.
SUPPORTED_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".html",
    ".css",
}

# Map file extensions to a LangChain Language profile when one exists. This lets
# the splitter break along syntactic boundaries (functions, classes, blocks).
_LANGUAGE_BY_EXTENSION: Dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".md": Language.MARKDOWN,
    ".html": Language.HTML,
}


def extension_of(filename: str) -> str:
    dot = filename.rfind(".")
    return filename[dot:].lower() if dot != -1 else ""


def is_supported(filename: str) -> bool:
    return extension_of(filename) in SUPPORTED_EXTENSIONS


def _build_splitter(extension: str) -> RecursiveCharacterTextSplitter:
    language = _LANGUAGE_BY_EXTENSION.get(extension)
    if language is not None:
        return RecursiveCharacterTextSplitter.from_language(
            language=language,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    # Plain text / JSON / YAML / CSS fall back to the generic recursive splitter.
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
    )


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    # Last resort: drop undecodable bytes rather than failing the whole upload.
    return raw.decode("utf-8", errors="ignore")


def chunk_file(
    filename: str,
    raw_bytes: bytes,
    session_id: str,
    uploaded_at: str,
) -> List[Document]:
    """Split a single uploaded file into metadata-rich documents."""
    extension = extension_of(filename)
    text = _decode(raw_bytes).strip()
    if not text:
        logger.warning("Skipping empty file: %s", filename)
        return []

    splitter = _build_splitter(extension)
    pieces = splitter.split_text(text)

    documents: List[Document] = []
    for index, piece in enumerate(pieces):
        documents.append(
            Document(
                page_content=piece,
                metadata={
                    "session_id": session_id,
                    "filename": filename,
                    "file_extension": extension,
                    "chunk_index": index,
                    "uploaded_at": uploaded_at,
                },
            )
        )

    logger.info("Chunked %s into %d pieces", filename, len(documents))
    return documents
