"""LangChain retrieval-augmented generation engine for RepoLens AI.

Supports intent-aware prompts (architecture, risk, change-impact) and injects
pre-computed static analysis context before vector retrieval. Citations include
relevance scores from Chroma distance metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from .config import settings
from .logging_config import get_logger
from .query_router import QueryIntent, classify_intent
from .repo_analysis import format_analysis_context, get_change_impact
from .schemas import Citation
from .vector_store import retrieve_with_scores, session_retriever

logger = get_logger(__name__)

_QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the developer's follow-up into a standalone search query about "
            "a software repository. Resolve pronouns using chat history. Output only "
            "the rewritten query.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

_PROMPTS: Dict[QueryIntent, str] = {
    QueryIntent.GENERAL: (
        "You are RepoLens, a Generative AI codebase assistant. Answer using ONLY the repository "
        "excerpts and static analysis below. Reference file names, functions, and routes. "
        "If information is missing, say so explicitly.\n\n"
        "{analysis_block}\n\nRepository excerpts:\n{context}"
    ),
    QueryIntent.ARCHITECTURE: (
        "You are RepoLens architecture analyst. Produce a clear architecture overview: "
        "major components, modules, service boundaries, and data flow. Use ONLY the "
        "excerpts and static analysis. Structure the answer with headings.\n\n"
        "{analysis_block}\n\nRepository excerpts:\n{context}"
    ),
    QueryIntent.RISK: (
        "You are RepoLens risk analyst. Identify coupling hotspots, large modules, "
        "TODO/FIXME debt, security-sensitive areas, and configuration risks. Prioritize "
        "actionable findings. Use ONLY the excerpts and static analysis.\n\n"
        "{analysis_block}\n\nRepository excerpts:\n{context}"
    ),
    QueryIntent.CHANGE_IMPACT: (
        "You are RepoLens change-impact analyst. Explain which files and components may "
        "be affected by modifying the target file. Use dependency hints from static "
        "analysis AND repository excerpts. List direct and transitive dependents.\n\n"
        "{analysis_block}\n\nRepository excerpts:\n{context}"
    ),
}


def _to_lc_messages(history: List[Dict[str, str]]) -> List[Any]:
    messages: List[Any] = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "human"):
            messages.append(HumanMessage(content=content))
        elif role in ("assistant", "ai"):
            messages.append(AIMessage(content=content))
    return messages


def _build_answer_prompt(intent: QueryIntent, analysis_block: str) -> ChatPromptTemplate:
    template = _PROMPTS[intent].format(analysis_block=analysis_block or "(No static analysis.)")
    return ChatPromptTemplate.from_messages(
        [
            ("system", template),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )


def _build_chain(model: str, session_id: str, intent: QueryIntent, analysis_block: str):
    llm = ChatOpenAI(model=model, temperature=0)
    retriever = session_retriever(session_id)
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, _QUERY_REWRITE_PROMPT
    )
    answer_chain = create_stuff_documents_chain(
        llm, _build_answer_prompt(intent, analysis_block)
    )
    return create_retrieval_chain(history_aware_retriever, answer_chain)


def _distance_to_relevance(distance: float) -> float:
    return round(1.0 / (1.0 + float(distance)), 4)


def _build_citations_from_docs(
    documents: List[Document],
    score_map: Optional[Dict[tuple, float]] = None,
    limit: int = 6,
) -> List[Citation]:
    citations: List[Citation] = []
    seen = set()
    for doc in documents[:limit]:
        meta = doc.metadata or {}
        key = (meta.get("filename"), meta.get("chunk_index"))
        if key in seen:
            continue
        seen.add(key)
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        relevance = None
        if score_map and key in score_map:
            relevance = score_map[key]
        citations.append(
            Citation(
                filename=str(meta.get("filename", "unknown")),
                file_extension=str(meta.get("file_extension", "")),
                chunk_index=int(meta.get("chunk_index", 0)),
                snippet=snippet,
                relevance_score=relevance,
            )
        )
    citations.sort(key=lambda c: (c.relevance_score or 0), reverse=True)
    return citations


def _build_score_map(session_id: str, question: str) -> Dict[tuple, float]:
    # Note: this issues a separate vector search from the LangChain retriever inside
    # the chain (tradeoff: citation scores vs. extra embedding latency/cost).
    scored = retrieve_with_scores(session_id, question)
    return {
        (d.metadata.get("filename"), d.metadata.get("chunk_index")): score
        for d, score in scored
    }


def _prepare_analysis_block(
    analysis: Optional[Dict[str, Any]],
    intent: QueryIntent,
    target_file: Optional[str],
) -> str:
    if not analysis:
        return ""
    block = format_analysis_context(analysis)
    if intent == QueryIntent.CHANGE_IMPACT and target_file:
        impact = get_change_impact(analysis, target_file)
        block += (
            f"\n\n## Change-impact pre-analysis\n"
            f"- Target: {impact['target_file']}\n"
            f"- Direct dependents: {', '.join(impact['direct_dependents']) or 'none'}\n"
            f"- Direct dependencies: {', '.join(impact['direct_dependencies']) or 'none'}\n"
            f"- Transitive dependents: {', '.join(impact['transitive_dependents']) or 'none'}\n"
            f"- {impact['summary']}"
        )
    return block


def answer_question(
    question: str,
    session_id: str,
    history: List[Dict[str, str]],
    model: str = None,
    analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run intent-aware RAG and return answer, citations, and metadata."""
    chosen_model = model or settings.chat_model
    intent, target_file = classify_intent(question)
    analysis_block = _prepare_analysis_block(analysis, intent, target_file)

    score_map = _build_score_map(session_id, question)
    chain = _build_chain(chosen_model, session_id, intent, analysis_block)

    result = chain.invoke(
        {
            "input": question,
            "chat_history": _to_lc_messages(history),
        }
    )

    answer = result.get("answer", "").strip()
    context_docs = result.get("context", [])
    citations = _build_citations_from_docs(context_docs, score_map)

    logger.info(
        "session=%s intent=%s citations=%d",
        session_id,
        intent.value,
        len(citations),
    )
    return {
        "answer": answer,
        "citations": citations,
        "query_intent": intent.value,
        "analysis_context_used": bool(analysis_block),
    }


def generate_architecture_overview(
    session_id: str,
    analysis: Dict[str, Any],
    model: str = None,
) -> Dict[str, Any]:
    """Synthesize an architecture overview using analysis + targeted retrieval."""
    question = (
        "Provide a comprehensive architecture overview of this repository: "
        "system components, major modules, dependency relationships, service "
        "boundaries, and data flow summary."
    )
    return answer_question(
        question=question,
        session_id=session_id,
        history=[],
        model=model,
        analysis=analysis,
    )
