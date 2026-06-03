"""ChromaDB vector storage with per-session isolation.

A single persisted Chroma collection holds chunks for every repository, but all
indexing and retrieval is filtered by ``session_id`` so questions asked about
one repository never leak context from another.

Retrieval uses MMR (maximal marginal relevance) when enabled to diversify chunks
and reduce redundant context in large files.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from .config import settings
from .logging_config import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "repolens_chunks"


@lru_cache(maxsize=1)
def _embeddings() -> OpenAIEmbeddings:
    """Lazily construct the embedding client (needs OPENAI_API_KEY)."""
    return OpenAIEmbeddings(model=settings.embedding_model)


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Return the singleton persisted Chroma store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_embeddings(),
        persist_directory=settings.vector_dir,
    )


def index_documents(documents: List[Document]) -> int:
    """Embed and persist a batch of documents. Returns the count stored."""
    if not documents:
        return 0
    store = get_vector_store()
    store.add_documents(documents)
    logger.info("Indexed %d chunks into Chroma", len(documents))
    return len(documents)


def session_retriever(session_id: str):
    """Build a retriever scoped to a single session via metadata filtering."""
    store = get_vector_store()
    filt = {"session_id": session_id}
    if settings.use_mmr:
        return store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": settings.retrieval_k,
                "fetch_k": settings.retrieval_fetch_k,
                "filter": filt,
            },
        )
    return store.as_retriever(
        search_kwargs={
            "k": settings.retrieval_k,
            "filter": filt,
        }
    )


def retrieve_with_scores(session_id: str, query: str, k: int = None) -> List[Tuple[Document, float]]:
    """
    Return (document, ranking_hint) pairs for citation ordering.

    Chroma L2 distance is mapped to ``1/(1+d)`` for display ranking.
    Requires ``session_id`` metadata on every indexed chunk.
    """
    store = get_vector_store()
    k = k or settings.retrieval_k
    results = store.similarity_search_with_score(
        query,
        k=k,
        filter={"session_id": session_id},
    )
    scored: List[Tuple[Document, float]] = []
    for doc, distance in results:
        relevance = round(1.0 / (1.0 + float(distance)), 4)
        scored.append((doc, relevance))
    return scored


def delete_session_vectors(session_id: str) -> bool:
    """Remove every chunk belonging to a session."""
    try:
        store = get_vector_store()
        store.delete(where={"session_id": session_id})
        logger.info("Deleted vectors for session %s", session_id)
        return True
    except Exception as exc:  # noqa: BLE001 - surface failure to caller
        logger.error("Failed to delete vectors for session %s: %s", session_id, exc)
        return False


def reset_vectors() -> None:
    """Drop the entire collection and rebuild an empty one."""
    store = get_vector_store()
    try:
        store.delete_collection()
    except Exception as exc:  # noqa: BLE001
        logger.warning("delete_collection failed (continuing): %s", exc)
    get_vector_store.cache_clear()
    logger.info("Vector collection reset")
