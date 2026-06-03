# RepoLens AI - Architecture

## System diagram

```mermaid
flowchart TB
    Dev[Developer] --> UI[Streamlit]
    subgraph Frontend [app/]
        UI --> Chat[chat_panel]
        UI --> Insights[insights_panel]
        Chat --> Client[api_client]
        Insights --> Client
    end
    Client --> API[FastAPI main.py]
    subgraph Backend [api/]
        API --> Ingest[ingestion.py]
        API --> Analysis[repo_analysis.py]
        API --> Router[query_router.py]
        API --> RAG[rag_engine.py]
        Ingest --> Vectors[vector_store.py]
        RAG --> Router
        RAG --> Vectors
        RAG --> Analysis
        API --> DB[database.py]
        Analysis --> DB
    end
    Vectors --> Chroma[(ChromaDB)]
    DB --> SQLite[(SQLite)]
    RAG --> OpenAI[OpenAI]
```

## Ingestion + static analysis

1. Files uploaded via `POST /ingest`.
2. `ingestion.py` language-aware chunking produces LangChain `Document` objects.
3. `repo_analysis.py` parses imports, TODOs, risks, and builds a dependency graph.
4. Chunks embedded into Chroma with `session_id` metadata filter.
5. Analysis snapshot stored in `sessions.analysis_json` (SQLite).

## Intent-aware retrieval workflow

```mermaid
sequenceDiagram
    participant User
    participant API
    participant Router as query_router
    participant RAG as rag_engine
    participant Chroma
    participant LLM as OpenAI

    User->>API: POST /chat
    API->>Router: classify_intent(question)
    API->>RAG: answer_question + analysis snapshot
    RAG->>Chroma: MMR retrieve session_id filter
    RAG->>LLM: history-aware rewrite + grounded answer
    RAG-->>API: answer + citations + relevance scores
    API-->>User: ChatResponse
```

## Vector database design

| Field | Purpose |
| ----- | ------- |
| `session_id` | Isolation filter; every query scoped to one repository |
| `filename` | Citation source |
| `file_extension` | Language analytics |
| `chunk_index` | Precise source location |
| `uploaded_at` | Audit trail |

Retrieval uses **MMR** when `REPOLENS_USE_MMR=true` to balance relevance and diversity.
Citations include `relevance_score = 1 / (1 + distance)` from `similarity_search_with_score`.

## Intelligence endpoints

| Endpoint | Engine |
| -------- | ------ |
| `/insights` | Aggregated static analysis + session metrics |
| `/architecture` | Static hints + LLM synthesis over retrieved context |
| `/impact?file=` | Graph traversal (dependents) + optional grounded RAG |

## Deployment notes

- API keys only via environment variables (never committed).
- Session-scoped deletion removes vectors and SQLite rows together.
- Risk heuristics flag possible secrets in uploaded content for review.
- Shared deployments should restrict CORS and place destructive endpoints behind authentication.

## Known engineering tradeoffs

- **Double vector search per chat:** citation ranking + LangChain retriever (documented in `rag_engine.py`).
- **Chain built per request:** no in-memory chain cache (acceptable for local single-user use).
- **Shared Chroma collection:** safe only because every query filters on `session_id`.
