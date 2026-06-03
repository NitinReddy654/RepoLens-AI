"""Pydantic request/response models for the RepoLens AI API."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class ChatModel(str, Enum):
    """Chat models exposed to clients."""

    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"


class ChatRequest(BaseModel):
    """Incoming question for an ingested repository session."""

    question: str = Field(..., min_length=1, description="Natural-language question about the repo.")
    session_id: str = Field(..., min_length=1, description="Session to query against.")
    model: ChatModel = Field(default=ChatModel.GPT_4O_MINI)


class Citation(BaseModel):
    """A single grounded source reference attached to an answer."""

    filename: str
    file_extension: str
    chunk_index: int
    snippet: str
    relevance_score: Optional[float] = Field(
        default=None,
        description=(
            "Retrieval ranking hint from Chroma distance (1/(1+d)), not a calibrated probability."
        ),
    )


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    model: ChatModel
    citations: List[Citation] = Field(default_factory=list)
    query_intent: Optional[str] = None
    analysis_context_used: bool = False


class IngestedFile(BaseModel):
    filename: str
    file_extension: str
    chunk_count: int


class IngestResponse(BaseModel):
    session_id: str
    label: str
    files: List[IngestedFile]
    total_chunks: int
    message: str


class FileMetadata(BaseModel):
    id: int
    session_id: str
    filename: str
    file_extension: str
    chunk_count: int
    uploaded_at: datetime
    size_bytes: int = 0
    line_count: int = 0


class SessionSummary(BaseModel):
    session_id: str
    label: str
    file_count: int
    created_at: datetime
    updated_at: datetime


class SessionDetail(BaseModel):
    session_id: str
    label: str
    created_at: datetime
    updated_at: datetime
    files: List[FileMetadata] = Field(default_factory=list)


class HistoryMessage(BaseModel):
    role: str
    content: str
    model: Optional[str] = None
    citations: List[dict] = Field(default_factory=list)
    created_at: datetime


class ExtensionStat(BaseModel):
    file_extension: str
    file_count: int
    chunk_count: int


class RepoStats(BaseModel):
    session_id: str
    label: str
    file_count: int
    chunk_count: int
    message_count: int
    by_extension: List[ExtensionStat] = Field(default_factory=list)


class ActionResponse(BaseModel):
    success: bool
    message: str


class HealthResponse(BaseModel):
    """Service liveness check (API process + OpenAI configuration)."""

    status: str
    service: str
    openai_configured: bool


class TopRiskFile(BaseModel):
    filename: str
    risk_score: float


class RepositoryHealthResponse(BaseModel):
    """Repository health score derived from static analysis."""

    session_id: str
    health_score: int = Field(..., ge=0, le=100)
    top_risks: List[TopRiskFile] = Field(default_factory=list)
    score_breakdown: dict = Field(default_factory=dict)
    recommendations: List[str] = Field(default_factory=list)
    total_todos: int = 0
    most_coupled_files: List[dict] = Field(default_factory=list)
    highest_risk_files: List[TopRiskFile] = Field(default_factory=list)


class ArchitectureOverview(BaseModel):
    session_id: str
    overview: str
    components: List[str] = Field(default_factory=list)
    data_flow_summary: str = ""
    generated_from: str = "static_analysis_and_rag"


class ChangeImpactResponse(BaseModel):
    session_id: str
    target_file: str
    direct_dependents: List[str] = Field(default_factory=list)
    direct_dependencies: List[str] = Field(default_factory=list)
    transitive_dependents: List[str] = Field(default_factory=list)
    summary: str
    grounded_answer: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)


class RepoInsights(BaseModel):
    session_id: str
    label: str
    file_count: int
    chunk_count: int
    message_count: int
    languages: dict = Field(default_factory=dict)
    todo_count: int = 0
    risk_count: int = 0
    circular_dependency_count: int = 0
    largest_files: List[dict] = Field(default_factory=list)
    most_referenced_files: List[dict] = Field(default_factory=list)
    coupling_ranking: List[dict] = Field(default_factory=list)
    architecture_hints: dict = Field(default_factory=dict)
    todos_sample: List[dict] = Field(default_factory=list)
    risk_signals_sample: List[dict] = Field(default_factory=list)
    by_extension: List[ExtensionStat] = Field(default_factory=list)
