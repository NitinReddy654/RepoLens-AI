# RepoLens AI

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![LangChain](https://img.shields.io/badge/RAG-LangChain-1f2937)
![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-6b46c1)
![OpenAI](https://img.shields.io/badge/Models-OpenAI-111827)
![CI](https://img.shields.io/badge/CI-pytest%20%2B%20pip%20check-success)
![License](https://img.shields.io/badge/License-MIT-green)

**RepoLens AI** is a Generative AI codebase-intelligence platform that turns
uploaded source files into a searchable, citation-backed RAG knowledge base. It
implements retrieval design, embedding workflows, prompt orchestration,
grounded answer generation, vector-store isolation, and evaluation-ready API
contracts in a cohesive full-stack application.

Instead of returning generic chat answers, RepoLens combines deterministic
static analysis with session-scoped retrieval-augmented generation. It chunks
uploaded files, embeds them into ChromaDB, persists analysis snapshots in
SQLite, classifies query intent, retrieves relevant code context with MMR, and
returns LLM-generated answers with ranked file/chunk citations.

## System Overview

| Area | Implementation |
| --- | --- |
| System purpose | Converts unstructured repository files into grounded LLM answers with retrievable source evidence |
| Runtime API | FastAPI backend with typed Pydantic contracts, session lifecycle APIs, repository insights, and health endpoints |
| GenAI engine | LangChain RAG with OpenAI chat/embeddings, history-aware query rewriting, MMR retrieval, and source citations |
| Retrieval grounding | Session-scoped vector filters, ranked citations, snippet evidence, and static-analysis context injection |
| Static analysis | Import graph, reverse dependencies, coupling score, TODO/FIXME detection, risk flags, entry-point hints, and health scoring |
| User experience | Streamlit workspace with upload flow, chat, citations, repository health, insights dashboard, architecture overview, and impact analysis |
| Persistence | SQLite for sessions/history/analysis metadata and ChromaDB for persisted vector retrieval |
| Delivery | GitHub Actions CI with dependency consistency checks and offline pytest coverage |

## RAG System Design

RepoLens implements the main layers of a retrieval-augmented generation system:

| Layer | Implementation |
| --- | --- |
| RAG ingestion | Multi-format file ingestion, decoding, language-aware chunking, metadata-rich LangChain documents |
| Embeddings | OpenAI embedding model integration with persisted ChromaDB collections |
| Retrieval quality | MMR retrieval with configurable `k`, `fetch_k`, chunk size, and overlap |
| Grounding | Answers include file names, chunk indexes, snippets, and retrieval relevance scores |
| Prompt orchestration | Intent-specific prompts for general Q&A, architecture, risk, and change-impact questions |
| Conversational context | History-aware query rewriting resolves follow-up questions before retrieval |
| Context enrichment | Static-analysis summaries are injected into prompts alongside retrieved chunks |
| Safety against context leakage | Every vector query is filtered by `session_id` to isolate uploaded repositories |
| Evaluation readiness | Offline tests monkeypatch LLM/embedding calls while validating API flow, routing, persistence, and analysis logic |

## Measured Results

Current verification from this codebase:

| Check | Result |
| --- | --- |
| Test suite | 12 passed offline tests |
| Dependency consistency | `python -m pip check` reports no broken requirements |
| API surface | 13 FastAPI endpoints across ingestion, chat, insights, health, architecture, impact, sessions, and reset |
| File ingestion coverage | 12 supported file types: Python, JavaScript, TypeScript, React TS/JS, Markdown, text, JSON, YAML, HTML, and CSS |
| Retrieval configuration | MMR enabled by default with `k=4` retrieved chunks and `fetch_k=12` candidates |
| Chunking defaults | 1,200 character chunks with 200 character overlap |
| Upload guardrails | Up to 200 files per ingest and 2 MB per uploaded file by default |
| Health scoring model | 6 weighted components: TODO hygiene, coupling, dependency density, complexity, security, and maintainability |
| Risk ranking | Top 3 risk files plus top 5 coupled/high-risk files returned through health APIs |
| Runtime health | `/health` returns `{"status":"ok","service":"repolens-ai","openai_configured":false}` without requiring an OpenAI key |

## Architecture

```mermaid
flowchart LR
    U[Uploaded repository files] --> A[FastAPI /ingest]
    A --> C[Language-aware chunking]
    A --> S[Static analysis snapshot]
    C --> E[OpenAI embeddings]
    E --> V[ChromaDB session vectors]
    S --> DB[(SQLite sessions + analysis)]
    Q[Developer question] --> R[Intent router]
    R --> H[History-aware query rewrite]
    H --> M[MMR retrieval]
    V --> M
    DB --> G[Analysis context injection]
    M --> L[OpenAI chat model]
    G --> L
    L --> X[Answer + ranked citations]
    X --> UI[Streamlit chat and insights]
```

Runtime flow:

1. A user uploads source, documentation, and configuration files through the
   Streamlit sidebar.
2. FastAPI validates the request, enforces upload limits, decodes files, and
   creates a session.
3. `ingestion.py` performs language-aware chunking and attaches session/file
   metadata to every chunk.
4. `repo_analysis.py` computes import edges, reverse dependencies, coupling,
   TODOs, risk signals, entry points, and health-score inputs.
5. Chunks are embedded through OpenAI and stored in ChromaDB with a `session_id`
   isolation filter.
6. Questions are classified as general, architecture, risk, or change-impact
   queries before retrieval.
7. LangChain rewrites follow-ups, retrieves diverse session-scoped context with
   MMR, injects static analysis, and returns an answer with ranked citations.

More system-design detail is available in [docs/architecture.md](docs/architecture.md).

## Core Features

| Capability | Implementation |
| --- | --- |
| Repository ingestion | Multi-file upload with extension filtering, size limits, chunk persistence, and per-session metadata |
| Session isolation | Shared Chroma collection filtered by `session_id` for every retrieval path |
| Conversational RAG | LangChain history-aware retriever, OpenAI chat models, intent-specific prompts, and grounded citations |
| Citation ranking | Chroma distance converted into display relevance scores and attached to file/chunk snippets |
| Static analysis | Regex import extraction, dependency graph, reverse graph, circular dependency detection, TODO/FIXME extraction, and risk flags |
| Architecture intelligence | Module grouping, entry-point detection, layered-path inference, and optional LLM-generated architecture summaries |
| Change-impact analysis | Direct dependencies, direct dependents, transitive dependents, and optional RAG reasoning for a target file |
| Repository Health Score | 0-100 score generated from 6 weighted static-analysis components |
| Insights dashboard | Language counts, largest files, coupling hotspots, TODO samples, risk signals, architecture summary, and impact workflow |
| Data persistence | SQLite tables for sessions, files, chat messages, and serialized analysis snapshots |
| Operational controls | Session deletion, full reset, health endpoint, configurable CORS, and configurable error-detail exposure |
| CI validation | GitHub Actions installs dependencies, runs `pip check`, and executes the offline test suite |

## Tech Stack

| Layer | Tools |
| --- | --- |
| API | FastAPI, Uvicorn, Pydantic |
| UI | Streamlit |
| GenAI orchestration | LangChain, LangChain Core, LangChain OpenAI, LangChain Chroma |
| Models | OpenAI chat and embedding models |
| Vector retrieval | ChromaDB with MMR and metadata filters |
| Persistence | SQLite for sessions, files, analysis snapshots, and chat history |
| Static analysis | Python regex parsers, dependency graph heuristics, weighted health scoring |
| Configuration | python-dotenv and environment-backed settings |
| Testing | pytest, FastAPI TestClient, monkeypatched RAG/embedding paths |
| Delivery | GitHub Actions |

## Repository Structure

```text
repolens-ai/
|-- api/                      # FastAPI backend, RAG engine, vector store, static analysis
|-- app/                      # Streamlit GenAI workspace panels and API client
|-- docs/                     # Architecture and health-score documentation
|-- tests/                    # Offline API and static-analysis tests
|-- .github/workflows/ci.yml  # GitHub Actions verification
|-- .env.example              # Environment template
|-- requirements.txt          # Runtime and test dependencies
|-- LICENSE
`-- README.md
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your OpenAI key to `.env`:

```text
OPENAI_API_KEY=sk-your-openai-key-here
```

Run the backend:

```bash
uvicorn api.main:app --reload --port 8000
```

Run the frontend in a second terminal:

```bash
streamlit run app/streamlit_app.py --server.port 8501
```

Open:

```text
http://localhost:8501
```

API documentation is available at:

```text
http://localhost:8000/docs
```

## Main Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | GET | Service health or repository health with `?session_id=` |
| `/sessions/{session_id}/health` | GET | Repository Health Score |
| `/ingest` | POST | Upload, chunk, embed, and analyze repository files |
| `/chat` | POST | Ask grounded repository questions with citations |
| `/sessions` | GET | List indexed repositories |
| `/sessions/{session_id}` | GET | Session metadata and ingested file records |
| `/sessions/{session_id}/history` | GET | Chat transcript |
| `/sessions/{session_id}/stats` | GET | File, chunk, and message counts |
| `/sessions/{session_id}/insights` | GET | Static-analysis dashboard payload |
| `/sessions/{session_id}/architecture` | GET | Architecture overview |
| `/sessions/{session_id}/impact` | GET | Change-impact analysis for a target file |
| `/sessions/{session_id}` | DELETE | Delete one indexed session |
| `/reset` | DELETE | Clear all local RepoLens data |

## API Example

```python
import requests

base = "http://localhost:8000"

files = [
    ("files", ("main.py", open("main.py", "rb"), "text/x-python")),
    ("files", ("README.md", open("README.md", "rb"), "text/markdown")),
]

ingest = requests.post(f"{base}/ingest", files=files, data={"label": "my-service"})
session_id = ingest.json()["session_id"]

chat = requests.post(
    f"{base}/chat",
    json={
        "question": "How does data flow through this application?",
        "session_id": session_id,
        "model": "gpt-4o-mini",
    },
)

print(chat.json()["answer"])
for citation in chat.json()["citations"]:
    print(citation["filename"], citation["chunk_index"], citation["relevance_score"])
```

## Repository Health Score

RepoLens computes a 0-100 Repository Health Score from static analysis captured
during ingestion:

```text
health_score = sum(component_score * weight)
```

| Component | Weight | Signal |
| --- | --- | --- |
| TODO hygiene | 20% | TODO, FIXME, HACK, XXX, and BUG markers |
| Coupling | 20% | Average in-degree plus out-degree across ranked files |
| Dependency density | 15% | Import edges per indexed file |
| Complexity | 20% | Large files and circular dependency chains |
| Security | 15% | Secret-like content, security-sensitive filenames, and dynamic execution |
| Maintainability | 10% | Largest-file size as a change-risk proxy |

Formula details are documented in [docs/health_score.md](docs/health_score.md).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | required for ingestion/chat | OpenAI key for embeddings and completions |
| `REPOLENS_CHAT_MODEL` | `gpt-4o-mini` | Default chat model |
| `REPOLENS_EMBEDDING_MODEL` | `text-embedding-3-small` | Default embedding model |
| `REPOLENS_RETRIEVAL_K` | `4` | Retrieved chunks per query |
| `REPOLENS_RETRIEVAL_FETCH_K` | `12` | Candidate chunks for MMR retrieval |
| `REPOLENS_USE_MMR` | `true` | Enable MMR retrieval |
| `REPOLENS_CHUNK_SIZE` | `1200` | Chunk size in characters |
| `REPOLENS_CHUNK_OVERLAP` | `200` | Chunk overlap in characters |
| `REPOLENS_MAX_UPLOAD_BYTES` | `2000000` | Max bytes per uploaded file |
| `REPOLENS_MAX_FILES_PER_INGEST` | `200` | Max files per ingest request |
| `REPOLENS_DB_PATH` | `repolens.db` | SQLite database path |
| `REPOLENS_VECTOR_DIR` | `chroma_store` | Chroma persistence directory |
| `REPOLENS_API_URL` | `http://localhost:8000` | Backend URL used by Streamlit |
| `REPOLENS_CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `REPOLENS_EXPOSE_ERROR_DETAILS` | `false` | Include exception details in 500 responses |

## Verification

Run local checks:

```bash
python -m pip check
python -m pytest -q
```

The tests run without OpenAI calls by monkeypatching embedding and RAG paths.
This validates API routing, persistence, session lifecycle behavior, static
analysis, query intent classification, and health-score computation.

GitHub Actions runs the same dependency and test checks on pushes and pull
requests to `main`.

## Deployment Notes

- Provide `OPENAI_API_KEY` through environment variables; never commit `.env`.
- Persist `REPOLENS_DB_PATH` and `REPOLENS_VECTOR_DIR` for durable sessions.
- Set `REPOLENS_API_URL` in the Streamlit environment when the API is not on
  `localhost:8000`.
- Restrict `REPOLENS_CORS_ORIGINS` to trusted frontend origins for shared
  deployments.
- Place the API behind authentication or a trusted gateway before exposing
  destructive endpoints in a shared environment.

## Roadmap

- RAG evaluation harness for answer quality, citation faithfulness, and retrieval recall.
- Hybrid BM25 plus vector retrieval with cross-encoder re-ranking.
- Streaming LLM responses and response caching.
- GitHub URL ingestion and repository archive upload.
- AST-based parsing with tree-sitter for higher-fidelity dependency analysis.
- Interactive dependency graph visualization for retrieved and analyzed context.

## Author

Created by **Nitin Reddy Bommidi**.

## License

Released under the [MIT License](LICENSE).
