"""RepoLens AI - FastAPI application entry point.

Exposes the REST surface used by the Streamlit frontend (and any HTTP client):
repository ingestion, conversational querying with citations, and full session
lifecycle management.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional, Union

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from . import database as db
from .config import settings
from .ingestion import SUPPORTED_EXTENSIONS, chunk_file, extension_of, is_supported
from .logging_config import configure_logging, get_logger
from .rag_engine import answer_question, generate_architecture_overview
from .repo_analysis import (
    analyze_file,
    build_session_analysis,
    compute_health_score,
    format_analysis_context,
    get_change_impact as compute_change_impact,
)
from .schemas import (
    ActionResponse,
    ArchitectureOverview,
    ChangeImpactResponse,
    ChatRequest,
    ChatResponse,
    ExtensionStat,
    FileMetadata,
    HealthResponse,
    HistoryMessage,
    IngestedFile,
    IngestResponse,
    RepoInsights,
    RepoStats,
    RepositoryHealthResponse,
    SessionDetail,
    SessionSummary,
    TopRiskFile,
)
from .vector_store import delete_session_vectors, index_documents, reset_vectors

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    logger.info("RepoLens AI backend started (version %s)", __version__)
    yield
    logger.info("RepoLens AI backend shutting down")


app = FastAPI(
    title="RepoLens AI",
    description=(
        "Generative AI codebase-intelligence platform with RAG retrieval, "
        "OpenAI embeddings, grounded citations, and static-analysis context."
    ),
    version=__version__,
    contact={"name": "Nitin Reddy Bommidi"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _http_error(exc: Exception, public_message: str) -> HTTPException:
    """Return a safe client error; log full detail server-side."""
    if settings.expose_error_details:
        return HTTPException(status_code=500, detail=f"{public_message}: {exc}")
    return HTTPException(status_code=500, detail=public_message)


def _require_session(session_id: str) -> dict:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


def _repository_health(session_id: str) -> RepositoryHealthResponse:
    """Build repository health payload from persisted static analysis."""
    _require_session(session_id)
    analysis = db.get_analysis(session_id)
    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="No static analysis for this session. Ingest the repository first.",
        )
    result = compute_health_score(analysis)
    return RepositoryHealthResponse(
        session_id=session_id,
        health_score=result["health_score"],
        top_risks=[TopRiskFile(**r) for r in result["top_risks"]],
        score_breakdown=result["score_breakdown"],
        recommendations=result["recommendations"],
        total_todos=result["total_todos"],
        most_coupled_files=result["most_coupled_files"],
        highest_risk_files=[TopRiskFile(**r) for r in result["highest_risk_files"]],
    )


@app.get("/health", response_model=None)
def health(
    session_id: Optional[str] = Query(
        default=None,
        description="When set, returns repository health score for this session.",
    ),
) -> Union[HealthResponse, RepositoryHealthResponse]:
    """
    Service liveness (no query params) or repository health (with session_id).

    - ``GET /health`` - API status and OpenAI configuration
    - ``GET /health?session_id=<uuid>`` - repository health score 0-100
    """
    if session_id:
        return _repository_health(session_id)
    return HealthResponse(
        status="ok",
        service="repolens-ai",
        openai_configured=settings.openai_configured,
    )


@app.get("/sessions/{session_id}/health", response_model=RepositoryHealthResponse)
def get_session_health(session_id: str) -> RepositoryHealthResponse:
    """Repository health score (same as GET /health?session_id=...)."""
    return _repository_health(session_id)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    files: List[UploadFile] = File(...),
    label: str = Form("Untitled repository"),
):
    """Ingest one or more repository files into a new session."""
    if not files:
        raise HTTPException(status_code=400, detail="No files were provided for ingestion.")

    if len(files) > settings.max_files_per_ingest:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files (max {settings.max_files_per_ingest} per ingest).",
        )

    accepted = [f for f in files if is_supported(f.filename or "")]
    if not accepted:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"None of the uploaded files have a supported extension. Allowed: {allowed}",
        )

    session_id = str(uuid.uuid4())
    uploaded_at = datetime.now(timezone.utc).isoformat()
    db.create_session(session_id, label.strip() or "Untitled repository")

    ingested: List[IngestedFile] = []
    total_chunks = 0
    file_contents: dict = {}
    try:
        for upload in accepted:
            raw = await upload.read()
            if len(raw) > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"File `{upload.filename}` exceeds max size "
                        f"({settings.max_upload_bytes} bytes)."
                    ),
                )
            profile, text = analyze_file(upload.filename, raw)
            file_contents[upload.filename] = text
            documents = chunk_file(upload.filename, raw, session_id, uploaded_at)
            if not documents:
                continue
            indexed = index_documents(documents)
            db.add_file_record(
                session_id,
                upload.filename,
                extension_of(upload.filename),
                indexed,
                size_bytes=profile.size_bytes,
                line_count=profile.line_count,
            )
            ingested.append(
                IngestedFile(
                    filename=upload.filename,
                    file_extension=extension_of(upload.filename),
                    chunk_count=indexed,
                )
            )
            total_chunks += indexed

        if file_contents:
            analysis = build_session_analysis(file_contents)
            db.save_analysis(session_id, analysis)
            logger.info(
                "Static analysis complete for session %s (%d files, %d TODOs)",
                session_id,
                analysis.get("file_count", 0),
                analysis.get("todo_count", 0),
            )
    except Exception as exc:  # noqa: BLE001 - roll back a half-built session
        logger.exception("Ingestion failed for session %s", session_id)
        delete_session_vectors(session_id)
        db.delete_session(session_id)
        raise _http_error(exc, "Ingestion failed") from exc

    if total_chunks == 0:
        delete_session_vectors(session_id)
        db.delete_session(session_id)
        raise HTTPException(
            status_code=422,
            detail="Uploaded files produced no indexable content.",
        )

    db.touch_session(session_id)
    return IngestResponse(
        session_id=session_id,
        label=label.strip() or "Untitled repository",
        files=ingested,
        total_chunks=total_chunks,
        message=f"Indexed {len(ingested)} file(s) into {total_chunks} chunks.",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Ask a grounded question about an ingested repository."""
    if not db.session_exists(request.session_id):
        raise HTTPException(status_code=404, detail="Unknown session_id. Ingest a repository first.")

    if not settings.openai_configured:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured on the server.",
        )

    history = db.get_history_pairs(request.session_id)
    analysis = db.get_analysis(request.session_id)

    try:
        result = answer_question(
            question=request.question,
            session_id=request.session_id,
            history=history,
            model=request.model.value,
            analysis=analysis,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Chat failed for session %s", request.session_id)
        raise _http_error(exc, "Failed to generate answer") from exc

    citations = result["citations"]
    db.add_message(request.session_id, "user", request.question, model=request.model.value)
    db.add_message(
        request.session_id,
        "assistant",
        result["answer"],
        model=request.model.value,
        citations=[c.model_dump() for c in citations],
    )
    db.touch_session(request.session_id)

    return ChatResponse(
        answer=result["answer"],
        session_id=request.session_id,
        model=request.model,
        citations=citations,
        query_intent=result.get("query_intent"),
        analysis_context_used=result.get("analysis_context_used", False),
    )


@app.get("/sessions", response_model=List[SessionSummary])
def get_sessions() -> List[SessionSummary]:
    return [SessionSummary(**row) for row in db.list_sessions()]


@app.get("/sessions/{session_id}", response_model=SessionDetail)
def get_session_detail(session_id: str) -> SessionDetail:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    files = [FileMetadata(**row) for row in db.list_files(session_id)]
    return SessionDetail(**session, files=files)


@app.get("/sessions/{session_id}/history", response_model=List[HistoryMessage])
def get_session_history(session_id: str) -> List[HistoryMessage]:
    if not db.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return [HistoryMessage(**row) for row in db.get_history(session_id)]


@app.get("/sessions/{session_id}/stats", response_model=RepoStats)
def get_session_stats(session_id: str) -> RepoStats:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    files = db.list_files(session_id)
    by_extension = [ExtensionStat(**row) for row in db.extension_breakdown(session_id)]
    return RepoStats(
        session_id=session_id,
        label=session["label"],
        file_count=len(files),
        chunk_count=sum(f["chunk_count"] for f in files),
        message_count=db.count_messages(session_id),
        by_extension=by_extension,
    )


@app.delete("/sessions/{session_id}", response_model=ActionResponse)
def delete_session(session_id: str) -> ActionResponse:
    if not db.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    delete_session_vectors(session_id)
    db.delete_session(session_id)
    return ActionResponse(success=True, message=f"Session {session_id} removed.")


@app.delete("/reset", response_model=ActionResponse)
def reset() -> ActionResponse:
    """Wipe all sessions and vectors. Intended for local development only (no auth)."""
    reset_vectors()
    db.reset_all()
    return ActionResponse(success=True, message="All RepoLens data cleared.")


@app.get("/sessions/{session_id}/insights", response_model=RepoInsights)
def get_session_insights(session_id: str) -> RepoInsights:
    """Repository intelligence dashboard: static analysis + session metrics."""
    session = _require_session(session_id)
    files = db.list_files(session_id)
    analysis = db.get_analysis(session_id) or {}
    by_extension = [ExtensionStat(**row) for row in db.extension_breakdown(session_id)]

    return RepoInsights(
        session_id=session_id,
        label=session["label"],
        file_count=len(files),
        chunk_count=sum(f["chunk_count"] for f in files),
        message_count=db.count_messages(session_id),
        languages=analysis.get("languages", {}),
        todo_count=analysis.get("todo_count", 0),
        risk_count=len(analysis.get("risk_signals", [])),
        circular_dependency_count=len(analysis.get("circular_dependencies", [])),
        largest_files=analysis.get("largest_files", []),
        most_referenced_files=analysis.get("most_referenced_files", []),
        coupling_ranking=analysis.get("coupling_ranking", []),
        architecture_hints=analysis.get("architecture_hints", {}),
        todos_sample=analysis.get("todos", [])[:15],
        risk_signals_sample=analysis.get("risk_signals", [])[:15],
        by_extension=by_extension,
    )


@app.get("/sessions/{session_id}/architecture", response_model=ArchitectureOverview)
def get_architecture_overview(
    session_id: str,
    model: str = Query(default=None, description="Optional OpenAI model override"),
) -> ArchitectureOverview:
    """Generate an architecture overview (LLM + static analysis when configured)."""
    _require_session(session_id)
    analysis = db.get_analysis(session_id) or {}

    components = []
    hints = analysis.get("architecture_hints", {})
    if hints.get("modules"):
        components = [f"{name} ({count} files)" for name, count in hints["modules"].items()]
    if hints.get("entry_points"):
        components.extend([f"entry: {ep}" for ep in hints["entry_points"][:5]])

    if settings.openai_configured:
        result = generate_architecture_overview(session_id, analysis, model=model)
        return ArchitectureOverview(
            session_id=session_id,
            overview=result["answer"],
            components=components,
            data_flow_summary="See overview for data-flow details derived from ingested sources.",
            generated_from="static_analysis_and_rag",
        )

    static = format_analysis_context(analysis)
    return ArchitectureOverview(
        session_id=session_id,
        overview=static or "No analysis available. Ingest repository files first.",
        components=components,
        data_flow_summary="Enable OPENAI_API_KEY for LLM-synthesized data-flow narrative.",
        generated_from="static_analysis_only",
    )


@app.get("/sessions/{session_id}/impact", response_model=ChangeImpactResponse)
def get_change_impact(
    session_id: str,
    file: str = Query(..., min_length=1, description="Target file to assess"),
    include_rag: bool = Query(default=True, description="Augment with grounded LLM reasoning"),
) -> ChangeImpactResponse:
    """Analyze blast radius if a file is modified."""
    _require_session(session_id)
    analysis = db.get_analysis(session_id)
    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="No static analysis for this session. Re-ingest the repository.",
        )

    impact = compute_change_impact(analysis, file)
    grounded_answer = None
    citations = []

    if include_rag and settings.openai_configured:
        question = (
            f"If I modify `{impact['target_file']}`, what files and components may be "
            f"affected? What could break?"
        )
        result = answer_question(
            question=question,
            session_id=session_id,
            history=[],
            analysis=analysis,
        )
        grounded_answer = result["answer"]
        citations = result["citations"]

    return ChangeImpactResponse(
        session_id=session_id,
        target_file=impact["target_file"],
        direct_dependents=impact["direct_dependents"],
        direct_dependencies=impact["direct_dependencies"],
        transitive_dependents=impact["transitive_dependents"],
        summary=impact["summary"],
        grounded_answer=grounded_answer,
        citations=citations,
    )
