# AI-Powered Codebase RAG Assistant

A local-first software repository intelligence and Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **React 19 + TypeScript**, **Sentence Transformers**, **ChromaDB**, **Okapi BM25 + Reciprocal Rank Fusion (RRF)**, and **GroqCloud**.

Instead of relying solely on vector similarity or ungrounded LLM prompts, the application combines **AST-aware Python parsing**, **Jupyter Notebook cell extraction**, **local CPU embeddings (`sentence-transformers/all-MiniLM-L6-v2`)**, **hybrid sparse + dense retrieval**, **static dependency graph analysis**, **reverse-BFS change impact analysis**, **retrieval evaluation telemetry**, and **evidence-backed AI code review** inside a dual-theme developer workbench.

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Key Features](#2-key-features)
3. [Technology Stack](#3-technology-stack)
4. [Project Folder Structure](#4-project-folder-structure)
5. [System Architecture](#5-system-architecture)
6. [Windows PowerShell Installation](#6-windows-powershell-installation)
7. [Backend Setup & Execution](#7-backend-setup--execution)
8. [Frontend Setup & Execution](#8-frontend-setup--execution)
9. [Environment Variables & Configuration](#9-environment-variables--configuration)
10. [API Endpoint Documentation](#10-api-endpoint-documentation)
11. [Testing (Pytest & Vitest)](#11-testing-pytest--vitest)
12. [GitHub Actions CI/CD](#12-github-actions-cicd)
13. [Screenshots](#13-screenshots)
14. [Deployment (Next Milestone)](#14-deployment-next-milestone)

---

## 1. Project Overview & Problem Statement

### The Problem

Understanding unfamiliar codebases and data science repositories presents several recurring challenges:

- **Semantic-only search misses exact symbols:** Dense embeddings struggle with exact function names, `snake_case` / `camelCase` identifiers, and file paths.
- **Keyword-only search misses conceptual intent:** Pure lexical search fails when developers ask natural-language architecture or behavior questions.
- **LLM hallucinations break engineering trust:** Standard code chat tools can fabricate file paths, line ranges, or nonexistent symbols without grounded verification.
- **Notebook and noise pollution in ML repositories:** Raw `.ipynb` cell outputs, base64-encoded images, dependency lockfiles, Haar Cascade XML files, and multi-megabyte CSV datasets drown out real source logic during retrieval.
- **Lack of structural impact visibility:** Chat alone does not reveal import coupling, circular dependencies, or downstream blast radius prior to modifying a module.

### The Solution

**AI-Powered Codebase RAG Assistant** solves these issues with an end-to-end grounded pipeline:

- Ingests public GitHub HTTPS repositories in the background via shallow clones (`git clone --depth 1 --single-branch`) while excluding lockfiles, secrets, binary blobs, and noisy generated assets.
- Parses Python files at the AST level, extracts clean code/markdown cells from Jupyter Notebooks, and applies overlapping line chunking with deterministic content-sensitive IDs.
- Generates **384-dimensional L2-normalized local CPU embeddings** using `sentence-transformers/all-MiniLM-L6-v2` and stores chunks in a persistent local **ChromaDB** collection (`codebase_rag_local`) strictly isolated per `repo_id`.
- Pairs dense vector retrieval with a pure-Python **Okapi BM25** index fused via **Reciprocal Rank Fusion (RRF)** and bounded exact identifier/path boosts.
- Validates every `[Source N]` citation returned by **GroqCloud (`openai/gpt-oss-20b`)** against retrieved ChromaDB metadata, rejecting fabricated references and returning an explicit insufficient-evidence response when context is missing.
- Computes repository analytics, Python/JS/TS dependency graphs, circular dependency detection, change impact traversal, IR evaluation metrics, and grounded code review directly on top of indexed repository data.

---

## 2. Key Features

### GitHub Repository Ingestion & Progress Tracking
- Validates public `https://github.com/<owner>/<repo>` URLs and performs shallow cloning (`timeout=120s`).
- Filters out ignored directories (`.git`, `node_modules`, `venv`, `__pycache__`, `.ipynb_checkpoints`, etc.), sensitive files (`.env`, `.pem`, `.key`, `credentials.json`, etc.), lockfiles (`package-lock.json`, `poetry.lock`, `yarn.lock`, etc.), binaries, Haar Cascade / large XML files (`> 50 KB` by default), and large CSV datasets (`> 5 KB` or `> 50` lines by default).
- Extracts `.ipynb` code and markdown cells (`# [Cell N] (code|markdown)`), stripping execution outputs, bulky metadata, and embedded base64 images.
- Executes ingestion asynchronously in a bounded single-worker `ThreadPoolExecutor(max_workers=1)` with real-time stage polling (`queued -> cloning -> scanning -> parsing -> embedding -> indexing -> completed | failed`).
- Enforces path-traversal protection and prevents duplicate concurrent ingestion of the same repository (`HTTP 409 Conflict`), while the frontend polls job status and auto-attaches to in-progress jobs.

### Code-Aware Chunking
- **Python AST Parsing (`chunk_python_ast`):** Extracts top-level `def` / `async def` functions, classes, methods, decorators, and module-level blocks with accurate 1-based `start_line` / `end_line` ranges, falling back cleanly to line chunking on `SyntaxError`.
- **Sliding-Window Line Chunking:** Splits non-Python source files and oversized AST definitions (`DEFAULT_MAX_LINES=60`, `DEFAULT_OVERLAP_LINES=15`, `DEFAULT_MAX_CHARS=2500`) while maintaining line continuity.
- **Content-Sensitive Chunk IDs:** Generates deterministic `{repo_id}_{sha256_prefix}` IDs so unchanged chunks can be skipped cleanly during incremental indexing or resume.

### Local Embeddings & ChromaDB Vector Storage
- Runs `sentence-transformers/all-MiniLM-L6-v2` locally on CPU (`384` dimensions, normalized embeddings) with startup lifespan preloading (`local_files_only=True` cache fast-path with hub fallback).
- Optimizes CPU inference on resource-constrained machines (`8 GB RAM`) via `torch.inference_mode()`, length-sorted batching that restores exact input order, and automatic OOM recovery (`batch_size=8`, `threads=1`).
- Persists vectors and metadata into ChromaDB `PersistentClient` (`./chroma_db`, collection `codebase_rag_local`) using batched upserts (`100` chunks/batch) and strict `where={"repo_id": repo_id}` query isolation.

### Hybrid Search (Semantic + BM25 + RRF)
- **Semantic Search (`semantic`):** Queries ChromaDB dense vectors directly for conceptual code matches.
- **BM25 Keyword Retrieval:** Tokenizes source code and queries (`tokenize_code`) while preserving both full identifiers and split `snake_case` / `camelCase` sub-tokens, scored with Okapi BM25 (`k1=1.5`, `b=0.75`).
- **LRU-Cached & Synchronized Index:** Maintains an in-memory LRU cache (`MAX_BM25_CACHE_REPOS=3`) built safely with per-repository double-checked locking and automatic version-based invalidation whenever repository chunks change or are deleted.
- **Reciprocal Rank Fusion (`hybrid`, default):** Merges dense and BM25 candidate rankings with RRF (`rrf_k=60`) plus bounded boosts (capped at `0.035`) for exact symbol names and file-path/stem matches while guarding against short-symbol false positives.

### Grounded AI Code Chat (GroqCloud)
- Queries `openai/gpt-oss-20b` via GroqCloud with `<retrieved_context>` boundary delimiters and strict prompt-injection guardrails treating code purely as untrusted data.
- Validates citation markers strictly against retrieved chunks, strips unverified references, and falls back to `"The repository does not provide enough evidence to answer this question."` when evidence is lacking.
- Implements exponential backoff retry handling (`MAX_GENERATION_ATTEMPTS=3`, `45000 ms` timeout) for `429`, `503`, and timeout errors, redacts `gsk_...` API keys / secrets from error responses, and preserves per-repository chat history, search mode (`hybrid` / `semantic`), and exact mode-preserving retries in the React UI.

### Repository Analytics Dashboard
- Computes on-demand metrics from indexed ChromaDB chunks without re-ingesting:
  - Total indexed chunks, unique files, average chunks per file, and deduplicated indexed line span.
  - Language distribution (chunks and unique files), file extension distribution, symbol type counts (`functions`, `classes`, `methods`, `blocks`), notebook vs. source split, and top 10 files by chunk count.

### Dependency Graph
- Statically parses Python imports (`import`, `from ... import`, relative package resolution) and JavaScript/TypeScript imports (`import ... from`, `export ... from`, comment-stripped relative resolution across `.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs`).
- Produces file and external-module nodes, directed edges, in-degree/out-degree counts, unresolved import diagnostics, and true directed cycle detection using **Tarjan's strongly connected components (SCC)** algorithm.
- Renders an interactive graph preview alongside a full node list and detailed node dependency inspector in the Source Explorer view.

### Change Impact Analysis
- Performs reverse-BFS traversal over the static dependency graph from user-selected `changed_files` and optional `changed_symbols`.
- Separates **direct dependents** (`depth = 1`) from **indirect dependents** (`depth >= 2`), preserves full dependency chains explaining why each file is impacted, classifies blast radius (`low` / `medium` / `high`) with explainable rationale, identifies affected test files, and highlights potential semantic references when an embedding service is available.

### RAG Evaluation & Runtime Telemetry
- **Ground-Truth Benchmark Runner (`POST /api/eval/run`):** Evaluates retrieval queries against optional ground-truth `relevant_files`, `relevant_chunk_ids`, and `expected_symbols` to compute `Precision@K`, `Recall@K`, `MRR`, `Symbol Hit Rate`, and latency across `hybrid` or `semantic` modes.
- **Non-Fatal Runtime Telemetry (`GET /api/eval/metrics`):** Logs query timestamps, search modes, retrieved chunk IDs/paths, citation counts, citation coverage, insufficient-evidence flags, and latencies to JSONL without storing API keys or raw source code (automatically disabled during `pytest` runs unless explicitly overridden).

### Evidence-Backed AI Code Review
- Analyzes repository-wide or file-scoped code across six review categories: `security_vulnerabilities`, `potential_bugs`, `performance_issues`, `code_quality_and_maintainability`, `complexity_and_anti_patterns`, and `data_and_error_handling`.
- Bounds LLM context to `MAX_REVIEW_CHUNKS=12`, validates finding file paths/line numbers strictly against retrieved chunks, explicitly surfaces review scope (`full_repository`, `partial_repository`, `file`, `partial_file`, `empty`) and `limitations`, and links findings straight to the Citation Source Viewer.

### Dual-Theme Developer UI
- 8 sidebar workflows (`Dashboard`, `Repository Analyzer`, `AI Chat`, `Source Explorer`, `Dependency Graph`, `Change Impact`, `RAG Evaluation`, `AI Code Review`) mapped across 4 persistently mounted React views so switching panels preserves live state.
- Supports **Midnight Graphite** (dark) and **Premium Arctic** (light) themes persisted under `localStorage` (`codebase-rag-theme`) with an anti-flash bootstrap script in `index.html`, plus a custom zero-dependency XSS-safe `MarkdownRenderer`.

---

## 3. Technology Stack

| Layer | Technologies & Versions (Verified from Manifests & CI) |
|---|---|
| **Backend Runtime & API** | Python `3.13` (CI), FastAPI `0.165.0`, Uvicorn `0.54.0`, Pydantic / `python-dotenv` `1.2.4` |
| **Local Embeddings** | `sentence-transformers` `6.3.0` (`sentence-transformers/all-MiniLM-L6-v2`, CPU, 384-dim) |
| **Vector Database** | `chromadb` `1.5.9` (`PersistentClient`, collection `codebase_rag_local`) |
| **Sparse / Hybrid Retrieval** | Custom pure-Python Okapi BM25 + Reciprocal Rank Fusion (`k=60`) |
| **LLM Generation** | `groq` `1.7.0` SDK using GroqCloud `openai/gpt-oss-20b` |
| **Static Analysis & Parsing** | Python standard library `ast`, JSON `.ipynb` parser, regex JS/TS import parser, Tarjan SCC |
| **Frontend UI** | Node.js `24` (CI), React `19.3.1`, TypeScript `^7.0.2`, Vite `8.4.0`, `lucide-react` `1.82.0` |
| **Testing** | Backend: `pytest` `9.2.0`, `httpx` `0.29.0`; Frontend: `vitest` `5.1.2` |
| **System Prerequisites** | Git CLI (required for repository cloning) |

---

## 4. Project Folder Structure

```text
Codebase-RAG/
├── .github/
│   └── workflows/
│       ├── backend-ci.yml                  # Python 3.13 pytest CI workflow
│       └── frontend-ci.yml                 # Node 24 vitest + tsc/vite build CI workflow
├── .gitignore
├── README.md
├── backend/
│   ├── .env.example                        # Safe configuration template
│   ├── railpack.json                       # Railway Railpack Python 3.13 + git + CPU PyTorch config
│   ├── requirements.txt                    # Pinned Python dependencies
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                       # Frozen Settings dataclass (python-dotenv)
│   │   ├── main.py                         # FastAPI app, background preload, middleware, CORS, / & /health
│   │   ├── schemas.py                      # API & domain Pydantic schemas
│   │   ├── security.py                     # Body size guard, per-IP rate limiter & optional token auth
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   ├── chat.py                     # POST /api/chat
│   │   │   └── ingest.py                   # /api/ingest*, /api/repos*, /api/analyze*, /api/eval*
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── analytics.py                # On-demand repository metrics
│   │       ├── chunker.py                  # Python AST + line-window code chunker
│   │       ├── code_review.py              # Grounded AI code review engine
│   │       ├── dependency_graph.py         # Python/JS/TS import graph & Tarjan SCC
│   │       ├── embeddings.py               # Local SentenceTransformer provider + OOM fallback
│   │       ├── evaluator.py                # IR benchmark metrics & JSONL telemetry
│   │       ├── impact_analysis.py          # Reverse-BFS downstream impact analyzer
│   │       ├── ingestor.py                 # Git clone, filters, .ipynb parser, background jobs
│   │       ├── pipeline.py                 # BM25 index, RRF hybrid search & indexing pipeline
│   │       ├── rag.py                      # Groq generation, retries & citation validation
│   │       └── vector_store.py             # ChromaDB persistence & repo isolation
│   └── tests/
│       ├── __init__.py
│       ├── test_analytics.py
│       ├── test_auto_indexing.py
│       ├── test_chunker.py
│       ├── test_code_review.py
│       ├── test_dependency_graph.py
│       ├── test_evaluator.py
│       ├── test_impact_analysis.py
│       ├── test_ingestor.py
│       ├── test_local_embeddings_and_groq.py
│       ├── test_main.py
│       ├── test_rag.py
│       ├── test_rate_limiting.py
│       ├── test_security.py
│       └── test_vector_store.py
├── docs/                                   # Reserved for screenshots & documentation assets
└── frontend/
    ├── .env.example                        # Optional production API origin template
    ├── index.html                          # Theme bootstrap & font imports
    ├── package.json                        # Frontend scripts & dependencies
    ├── package-lock.json
    ├── tsconfig.json
    ├── vercel.json                         # Vercel SPA fallback rewrite configuration
    ├── vite.config.ts                      # Dev server (127.0.0.1:5174) & backend proxies
    ├── public/
    │   └── favicon.svg
    └── src/
        ├── App.tsx                         # Persistent 4-view shell, chat state & theme state
        ├── index.css                       # Dark/Light theme tokens & responsive styles
        ├── main.tsx
        ├── vite-env.d.ts
        ├── api/
        │   ├── client.ts                   # Typed fetch wrapper & ApiError handling
        │   └── client.test.ts              # Vitest API client unit tests
        ├── components/
        │   ├── Header.tsx                  # Active title, repo pill, health badge, theme switch
        │   ├── MarkdownRenderer.tsx        # XSS-safe markdown & syntax-highlighted code viewer
        │   └── Sidebar.tsx                 # 8-item workspace/intelligence navigation sidebar
        ├── types/
        │   └── index.ts                    # TypeScript interfaces mirroring backend schemas
        └── views/
            ├── AnalyzerView.tsx            # Repo ingestion form & real-time progress stepper
            ├── ChatView.tsx                # Hybrid/Semantic Q&A, evidence & citations
            ├── DashboardView.tsx           # KPI cards, analytics charts & RAG evaluation UI
            └── ExplorerView.tsx            # Source viewer, dependency graph, impact & code review
```

> **Note:** At runtime, running the backend locally also creates local storage paths such as `backend/chroma_db/` (ChromaDB persistence and, by default, `eval_telemetry.jsonl`), configured for local development.

---

## 5. System Architecture

```mermaid
flowchart TB
    subgraph Client ["Frontend (Vite + React 19 on 127.0.0.1:5174)"]
        UI["Workspace Views: Dashboard, Analyzer, Chat, Explorer"]
        Proxy["Vite Dev Proxy (/api and /health -> 127.0.0.1:8001)"]
        UI --> Proxy
    end

    subgraph API ["FastAPI Backend (127.0.0.1:8001)"]
        Routes["Routers: /health, /api/ingest, /api/chat, /api/repos, /api/analyze, /api/eval"]
        Proxy --> Routes
    end

    subgraph Ingestion ["Ingestion & Parsing Pipeline"]
        Git["Shallow Git Clone (depth 1) + Allowlist & Noise Filters"]
        Parser["Python AST Chunker + Jupyter .ipynb Extractor + Line Chunker"]
        Git --> Parser
        Routes -->|POST /api/ingest| Git
    end

    subgraph Storage ["Local Embeddings, Vector Store & Sparse Index"]
        Embed["Local SentenceTransformer (all-MiniLM-L6-v2, 384d CPU)"]
        Chroma[("ChromaDB PersistentClient (collection: codebase_rag_local)")]
        BM25["In-Memory Okapi BM25 Cache (LRU max 3 repos + version lock)"]
        Parser --> Embed
        Embed --> Chroma
        Chroma --> BM25
    end

    subgraph Retrieval ["Hybrid Search Engine"]
        RRF["Reciprocal Rank Fusion (k=60) + Bounded Symbol/Path Boosts"]
        Chroma -->|"Dense Top-K (repo_id scoped)"| RRF
        BM25 -->|"Sparse Top-K (snake_case & camelCase)"| RRF
    end

    subgraph Intelligence ["AI & Static Code Intelligence Engines"]
        RAG["Grounded Chat + Strict Citation Validator"]
        Review["Evidence-Backed AI Code Review"]
        Graph["Static Dependency Graph (Python AST + JS/TS + Tarjan SCC)"]
        Impact["Reverse-BFS Change Impact Analysis"]
        Analytics["On-Demand Repository Analytics"]
        Eval["Evaluation Runner + JSONL Telemetry"]
        Groq["GroqCloud API (openai/gpt-oss-20b)"]

        Routes --> RAG
        Routes --> Review
        Routes --> Graph
        Routes --> Impact
        Routes --> Analytics
        Routes --> Eval

        RRF --> RAG
        RRF --> Review
        RRF --> Eval
        Chroma --> Graph
        Chroma --> Analytics
        Graph --> Impact
        RAG --> Groq
        Review --> Groq
        RAG -.->|"Non-fatal metrics"| Eval
    end
```

---

## 6. Windows PowerShell Installation

### Prerequisites

- **Python `3.13`** (matching CI) with `pip`
- **Node.js `24`** (matching CI) with `npm`
- **Git** installed and available on `PATH`
- **GroqCloud API Key** (`GROQ_API_KEY`) for `/api/chat` and `/api/analyze/review`

### Clone & Install Dependencies

```powershell
# 1. Clone the repository and open the workspace root
git clone <your-repository-url>
cd Codebase-RAG

# 2. Set up the Python backend virtual environment
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Create your local environment file from the template
Copy-Item .env.example .env

# 4. Install frontend dependencies
cd ..\frontend
npm ci
```

Next, open `backend\.env` and replace `your_groq_api_key_here` with your real GroqCloud API key.

> **First-Run Model Download Note:** On the first backend startup (or when `all-MiniLM-L6-v2` is not yet cached locally), `sentence-transformers` downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face into the local cache. Subsequent startups load directly with `local_files_only=True`.

---

## 7. Backend Setup & Execution

Start the FastAPI backend from the `backend` directory on `127.0.0.1:8001` (matching `backend\.env.example` and the Vite proxy target):

```powershell
cd backend
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Or for development auto-reload:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Verification endpoints once running:
- **Health Check:** `http://127.0.0.1:8001/health` (returns `{"status": "ok"}`)
- **OpenAPI / Swagger Docs:** `http://127.0.0.1:8001/docs`

> On startup, FastAPI launches embedding model preloading in a background thread so `/health` responds immediately while `all-MiniLM-L6-v2` warms in cache. If preloading fails (for example, offline without a local cache), the error is logged without crashing API startup.

---

## 8. Frontend Setup & Execution

Open a second PowerShell terminal and start the Vite development server from the `frontend` directory:

```powershell
cd frontend
npm run dev
```

- **Frontend URL:** `http://127.0.0.1:5174` (CORS on the backend also explicitly allows `http://localhost:5174` and `http://127.0.0.1:5174`).
- **Vite Proxies (`frontend/vite.config.ts`):** All relative `/api/*` and `/health` requests from the browser are automatically proxied to `http://127.0.0.1:8001`.

To produce a type-checked production bundle (`frontend/dist`):

```powershell
cd frontend
npm run build
```

---

## 9. Environment Variables & Configuration

Backend configuration is loaded from `backend/.env` (when present, otherwise standard environment variables via `python-dotenv`) into the frozen `Settings` dataclass in `backend/app/config.py`.

| Variable | Default / Example Value | Description |
|---|---|---|
| `HOST` | `127.0.0.1` | Host interface bound by the backend server config (`0.0.0.0` via Railway Railpack `startCommand`) |
| `PORT` | `8001` | Port configured for Codebase RAG backend (overridden dynamically by Railway `$PORT`) |
| `CORS_ORIGINS` | `http://localhost:5174,http://127.0.0.1:5174` | Comma-separated or JSON array of allowed browser origins for CORS (set to your Vercel URL in production) |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Local/volume filesystem path for persistent ChromaDB storage (e.g. `/data/chroma_db` on Railway) |
| `CHROMA_COLLECTION_NAME` | `codebase_rag_local` | Base collection fallback setting |
| `LOCAL_CHROMA_COLLECTION_NAME` | `codebase_rag_local` | Active ChromaDB collection name used across services and `ChromaVectorStore` |
| `EMBEDDING_PROVIDER` | `local` | Active embedding provider (`local` only supported) |
| `LOCAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face / cached SentenceTransformer model ID (384 dimensions) |
| `LOCAL_EMBEDDING_BATCH_SIZE` | `16` | Batch size for CPU embedding generation (auto-reduces to `8` on memory errors) |
| `LOCAL_EMBEDDING_THREADS` | `2` | Torch CPU thread count for local embeddings (auto-reduces to `1` on fallback) |
| `HF_HOME` | `""` | Optional Hugging Face model cache directory (set e.g. `/data/huggingface` on Railway Volume) |
| `GENERATION_PROVIDER` | `groq` | Active LLM generation provider (`groq` only supported) |
| `GROQ_API_KEY` | `your_groq_api_key_here` | Secret GroqCloud API key required for chat and AI code review (keep private in `.env` / Railway secrets) |
| `GROQ_GENERATION_MODEL` | `openai/gpt-oss-20b` | GroqCloud chat completion model ID |
| `CSV_MAX_FILE_SIZE_BYTES` | `5120` | Maximum raw size in bytes for `.csv` files (`5 KB`) before ingestion skips them |
| `CSV_MAX_LINES` | `50` | Maximum line count allowed for `.csv` files |
| `XML_MAX_FILE_SIZE_BYTES` | `51200` | Maximum size in bytes for `.xml` files (`50 KB`); Haar cascades / `<opencv_storage>` XML files are always skipped |
| `HYBRID_RRF_K` | `60` | Reciprocal Rank Fusion constant `k` used when combining dense and BM25 rankings |
| `DEFAULT_SEARCH_MODE` | `hybrid` | Default retrieval mode (`hybrid` or `semantic`) when omitted in requests |
| `EVAL_TELEMETRY_PATH` | `""` | Optional custom path for JSONL telemetry (empty defaults to `<CHROMA_PERSIST_DIR>/eval_telemetry.jsonl`) |
| `MAX_REQUEST_BODY_BYTES` | `1048576` | Maximum HTTP request body size (`1 MB`) enforced by `ApiProtectionMiddleware` (`413` if exceeded) |
| `MAX_REPO_DISK_BYTES` | `104857600` | Maximum cloned repository size (`100 MB`) before rejecting ingestion |
| `MAX_FILES_PER_REPO` | `2000` | Maximum supported files processed per repository |
| `MAX_CHUNKS_PER_REPO` | `10000` | Maximum generated code chunks permitted per repository |
| `MAX_QUEUED_INGESTION_JOBS` | `5` | Maximum concurrent/queued background ingestion jobs (`429` when full) |
| `RATE_LIMIT_ENABLED` | `true` | Enables sliding-window per-IP rate limiting on HTTP `POST` write/AI endpoints |
| `INGEST_RATE_LIMIT_PER_HOUR` | `10` | Per-IP hourly limit on `POST /api/ingest` |
| `CHAT_RATE_LIMIT_PER_MINUTE` | `20` | Per-IP per-minute limit on `POST /api/chat` |
| `ANALYSIS_RATE_LIMIT_PER_MINUTE` | `20` | Per-IP per-minute limit shared by `/api/analyze/*` and `/api/eval/run` |
| `TRUST_PROXY_HEADERS` | `true` | Reads `X-Forwarded-For` / `X-Real-IP` behind reverse proxies such as Railway |
| `API_ACCESS_TOKEN` | `""` | Optional server-side `X-API-Key` / Bearer guard on `/api/*` (leave empty for public browser UIs) |

### Frontend Environment Variables (`frontend/.env.example`)

| Variable | Default / Example Value | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `""` (unset locally) | Production Railway backend origin (`https://your-backend.up.railway.app`); leave unset locally to use Vite's `/api` and `/health` proxy |

> **Security:** Never commit `backend/.env`, never expose `GROQ_API_KEY`, and **never** put shared secrets or API tokens in `VITE_*` frontend variables (Vite bundles `VITE_*` values into client JavaScript). The backend also sanitizes `gsk_...` tokens and strips internal trace structures from HTTP 500 responses.

---

## 10. API Endpoint Documentation

All routes below are verified directly from `backend/app/main.py`, `backend/app/routers/ingest.py`, `backend/app/routers/chat.py`, and `backend/app/schemas.py`.

| Method | Endpoint | Purpose | Request Schema / Params | Response Schema |
|---|---|---|---|---|
| `GET` | `/` | Root service metadata | — | JSON service info |
| `GET` | `/health` | Backend liveness probe | — | `{"status": "ok"}` |
| `POST` | `/api/ingest` | Validate GitHub URL & queue background clone/chunk/embed/index job | `IngestRequest` | `IngestionSummary` (`400`, `409`, `413`, `429`) |
| `GET` | `/api/ingest/{repo_id}/status` | Poll real-time stage and counter progress for an ingestion job | Path: `repo_id` | `IngestionStatusResponse` (`404`) |
| `POST` | `/api/chat` | Ask a grounded question about an indexed repository | `ChatRequest` | `ChatResponse` (`400`, `429`, `503`, `504`, `500`) |
| `GET` | `/api/repos/{repo_id}/analytics` | Compute structural metrics, symbol counts & language splits | Path: `repo_id` | `RepoAnalyticsResponse` |
| `GET` | `/api/repos/{repo_id}/graph` | Build static Python + JS/TS dependency graph & detect SCC cycles | Path: `repo_id` | `RepoGraphResponse` |
| `POST` | `/api/analyze/impact` | Run reverse-BFS direct/indirect change impact analysis | `ImpactAnalysisRequest` | `ImpactAnalysisResponse` (`400`) |
| `GET` | `/api/eval/metrics` | Read aggregated non-fatal query telemetry from JSONL | Query: optional `repo_id` | `EvalTelemetryMetricsResponse` |
| `POST` | `/api/eval/run` | Run retrieval evaluation (`Precision@K`, `Recall@K`, `MRR`, `Symbol Hit Rate`) | `EvalRunRequest` | `EvalRunResponse` (`400`) |
| `POST` | `/api/analyze/review` | Run grounded AI code review scoped by repo or file path | `CodeReviewRequest` | `CodeReviewResponse` (`400`, `429`, `503`, `504`, `500`) |

### Key Request & Response Examples

#### 1. Start Background Repository Ingestion — `POST /api/ingest`

Request (`IngestRequest`):
```json
{
  "repo_url": "https://github.com/pallets/flask.git"
}
```

Response (`IngestionSummary` immediately after scheduling):
```json
{
  "repo_id": "a1b2c3d4e5f6",
  "repo_url": "https://github.com/pallets/flask.git",
  "total_files_discovered": 0,
  "supported_files": 0,
  "ignored_files": 0,
  "files_processed": 0,
  "language_counts": {},
  "status": "queued",
  "ingestion_status": "queued",
  "indexing_status": "pending",
  "total_chunks": 0,
  "indexed_chunks": 0,
  "indexing_error": null,
  "error": null
}
```
Returns `400` if `repo_url` is not a valid `https://github.com/...` URL and `409 Conflict` if an ingestion job for that repository URL is already queued or running.

#### 2. Poll Ingestion Progress — `GET /api/ingest/{repo_id}/status`

`current_stage` transitions through `queued`, `cloning`, `scanning`, `parsing`, `embedding`, `indexing`, and terminal `completed` or `failed`. Once `completed`, `summary` contains the finalized `IngestionSummary`. Returns `404` if `repo_id` does not match an active/recorded job in backend memory.

#### 3. Ask Grounded Code Questions — `POST /api/chat`

Request (`ChatRequest`):
```json
{
  "repo_id": "a1b2c3d4e5f6",
  "question": "How is routing dispatched in the main Flask app class?",
  "top_k": 5,
  "search_mode": "hybrid"
}
```
- `top_k`: integer from `1` to `20` (default `5`)
- `search_mode`: optional `"hybrid"` or `"semantic"` (defaults to `settings.default_search_mode`, `"hybrid"`)

Response (`ChatResponse`):
```json
{
  "answer": "Request dispatching invokes full_dispatch_request and matches URL rules... [Source 1]",
  "citations": [
    {
      "citation_id": 1,
      "file_path": "src/flask/app.py",
      "start_line": 840,
      "end_line": 890,
      "symbol_name": "dispatch_request",
      "symbol_type": "method",
      "chunk_id": "a1b2c3d4e5f6_...",
      "snippet": "def dispatch_request(self):"
    }
  ],
  "retrieved_chunks_count": 5,
  "repo_id": "a1b2c3d4e5f6"
}
```

#### 4. Change Impact Analysis — `POST /api/analyze/impact`

Request (`ImpactAnalysisRequest`):
```json
{
  "repo_id": "a1b2c3d4e5f6",
  "changed_files": ["src/flask/app.py"],
  "changed_symbols": ["Flask"]
}
```

Response (`ImpactAnalysisResponse`) includes `analyzed_files`, `unknown_files`, `directly_affected_files` (`depth`, `dependency_path`, `matched_symbols`, `evidence_type`), `indirectly_affected_files`, `affected_tests`, `impact_level` (`"low" | "medium" | "high"`), `potential_semantic_references`, `summary`, and `limitations`.

#### 5. Retrieval Evaluation — `POST /api/eval/run`

Request (`EvalRunRequest`):
```json
{
  "repo_id": "a1b2c3d4e5f6",
  "top_k": 5,
  "search_mode": "hybrid",
  "dataset": [
    {
      "query": "Where are HTTP exceptions registered?",
      "relevant_files": ["src/flask/app.py"],
      "expected_symbols": ["register_error_handler"]
    }
  ]
}
```

Response (`EvalRunResponse`) returns per-query latency/hits (`precision_at_k`, `recall_at_k`, `reciprocal_rank`, `symbol_hit`, `retrieved_files`) alongside aggregated summary metrics and explicit `limitations` when ground-truth labels are omitted.

#### 6. AI Code Review — `POST /api/analyze/review`

Request (`CodeReviewRequest`):
```json
{
  "repo_id": "a1b2c3d4e5f6",
  "file_path": "src/flask/app.py",
  "categories": ["security_vulnerabilities", "data_and_error_handling"],
  "max_findings": 10
}
```
- `file_path`: optional relative file path; omit for repository-wide review.
- `categories`: optional subset of `security_vulnerabilities`, `potential_bugs`, `performance_issues`, `code_quality_and_maintainability`, `complexity_and_anti_patterns`, `data_and_error_handling`.
- `max_findings`: integer from `1` to `25` (default `10`).

---

## 11. Testing (Pytest & Vitest)

### Backend Unit & Integration Tests (`pytest`)

Run all 14 backend test modules from the `backend` directory:

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest tests -q
```

Verified locally: **`199 passed` in `31.53s`** using mocked `SentenceTransformer` and `Groq` clients plus isolated temporary directories (no network API calls or mutations to `./chroma_db`).

Test suite coverage across `backend/tests/`:
- `test_ingestor.py` & `test_auto_indexing.py` — URL validation, filters, `.ipynb` parsing, background stages, duplicate `409` protection, rollback behavior, memory bounds
- `test_chunker.py` — Python AST function/class/method splitting, `SyntaxError` fallback, sliding window overlap
- `test_vector_store.py` — ChromaDB isolation, incremental upsert, tokenizer (`snake_case`/`camelCase`), BM25, RRF fusion, cache invalidation, concurrency locks
- `test_local_embeddings_and_groq.py`, `test_rag.py`, `test_rate_limiting.py` — 384-d embeddings, citation validation, retry/backoff, API key redaction
- `test_security.py` — HTTP request body limits (`413`), per-IP rate limiting (`429`), optional `API_ACCESS_TOKEN` (`401`), repository disk/file/chunk/queue limits, error sanitization
- `test_analytics.py`, `test_dependency_graph.py`, `test_impact_analysis.py`, `test_evaluator.py`, `test_code_review.py`, `test_main.py` — analytics deduplication, Tarjan cycles, reverse-BFS impact, IR evaluation metrics, grounded review findings, CORS/config routes

### Frontend Unit Tests & TypeScript Build (`vitest` & `tsc`)

Run frontend tests and the production bundle check from the `frontend` directory:

```powershell
cd frontend
npm test
npm run build
```

Verified locally:
- `npm test` (`vitest run`): **`12 passed`** (`src/api/client.test.ts` covering endpoints, `VITE_API_BASE_URL` normalization, query/path encoding, FastAPI `422` validation formatting, network errors, empty/invalid JSON, and `204` responses).
- `npm run build` (`tsc && vite build`): compiled `2,162` modules cleanly without TypeScript errors.

---

## 12. GitHub Actions CI/CD

Continuous integration workflows live in `.github/workflows/` and run on pushes and pull requests to `main` as well as manual `workflow_dispatch`:

- **Backend CI (`.github/workflows/backend-ci.yml`)**
  - Runner: `ubuntu-latest` with Python `3.13` and `pip` caching keyed on `backend/requirements.txt`
  - Installs `backend/requirements.txt` and runs `python -m pytest tests -q` in `backend/`
  - Uses isolated test environment variables (`GROQ_API_KEY: ""`, `CHROMA_PERSIST_DIR: ./chroma_db`, `EVAL_TELEMETRY_PATH: /tmp/eval-telemetry.jsonl`, `HF_HOME: /tmp/huggingface`, `TOKENIZERS_PARALLELISM: "false"`)

- **Frontend CI (`.github/workflows/frontend-ci.yml`)**
  - Runner: `ubuntu-latest` with Node.js `24` and `npm` caching keyed on `frontend/package-lock.json`
  - Runs `npm ci`, `npm test` (Vitest), and `npm run build` (`tsc && vite build`) in `frontend/`

---

## 13. Screenshots

The `docs/` directory is currently reserved for visual documentation, and screenshot assets have not yet been committed to the repository. Planned screenshot captures:

| View | Planned Asset Path (Placeholder) | Coverage |
|---|---|---|
| **Dashboard & Analytics** | `docs/screenshots/dashboard-dark.png` *(placeholder — not yet added)* | KPI cards, language/extension charts, symbol metrics, top files |
| **Repository Analyzer** | `docs/screenshots/analyzer-progress.png` *(placeholder — not yet added)* | GitHub URL input, stage progress stepper, ingestion summary |
| **AI Chat Workspace** | `docs/screenshots/chat-citations.png` *(placeholder — not yet added)* | Hybrid/Semantic selector, grounded markdown response, `[Source N]` cards |
| **Source Explorer & Graph** | `docs/screenshots/explorer-graph.png` *(placeholder — not yet added)* | Dependency graph SVG preview, cycle diagnostics, change impact & code review |
| **Light Theme (Premium Arctic)** | `docs/screenshots/light-theme.png` *(placeholder — not yet added)* | High-contrast light mode toggle comparison |

---

## 14. Deployment (Next Milestone)

**Status:** Backend deployment is standardized on **Python 3.13 + Railway Railpack** (`backend/railpack.json`) paired with **Vercel** (`frontend/vercel.json`) for the frontend. Railway Railpack is the **only** supported backend deployment method. Live cloud deployment has not yet been executed.

### Target Architecture (Vercel + Railway Railpack + Persistent Volume)

#### Frontend (Vercel)
- **Root Directory:** `frontend`
- **Build Command:** `npm run build` (outputs `dist/`, using `frontend/vercel.json` for SPA fallback rewrites without serverless proxying of long-running ingestion requests)
- **Vercel Environment Variable:**
  - `VITE_API_BASE_URL=https://<your-railway-service>.up.railway.app`

#### Backend (Railway Railpack — Only Supported Backend Method)
Deploy directly from **`backend/railpack.json`**, which configures:
- **Python Version:** `3.13`
- **Virtual Environment & Path:** Builds `/app/.venv` during `steps.install`, copies `/app/.venv` into the final image (`deploy.inputs`), and adds `/app/.venv/bin` to `PATH` (`deploy.paths`)
- **CPU-Only PyTorch Installation:** Installs CPU-only `torch` from `https://download.pytorch.org/whl/cpu` first, pins its exact version into a pip constraint file, and installs `backend/requirements.txt` against that constraint so CUDA wheels are not pulled in
- **Runtime System Dependencies:** Installs `git` via `deploy.aptPackages` alongside Railpack defaults for shallow repository cloning
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001} --workers 1`

#### Required Railway Service & Volume Settings
Configure the following platform settings in the Railway Dashboard for the backend service:

| Platform Setting | Value | Rationale |
|---|---|---|
| **Root Directory** | `backend` | Points Railpack directly at `backend/railpack.json` and `backend/requirements.txt` |
| **Builder** | `Railpack` | Uses `backend/railpack.json` as the sole backend build definition |
| **Replicas** | `1` (One replica) | Required for single-replica Railway Volume attachment and in-process state |
| **Uvicorn Workers** | `1` (`--workers 1`) | Required because `ChromaVectorStore` (`PersistentClient`), ingestion jobs, and the BM25 LRU cache reside in one process |
| **Health Check Path** | `/health` | Verifies FastAPI liveness without waiting on background embedding preload |
| **Health Check Timeout** | `120` seconds | Allows initial startup and Hugging Face model warm-up |
| **Restart Policy** | `ON_FAILURE` (max retries: `5`) | Automatically recovers from unexpected process crashes |
| **Railway Volume Mount** | `/data` | Persists ChromaDB (`CHROMA_PERSIST_DIR`), Hugging Face cache (`HF_HOME`), and JSONL telemetry across deploys |

#### Railway Backend Environment Variables
Set these environment variables in the Railway backend service (keep secrets such as `GROQ_API_KEY` private in Railway Variables; never commit them):
- `HOST=0.0.0.0`
- `PORT=8001` *(overridden dynamically when Railway injects `PORT`)*
- `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`
- `CHROMA_PERSIST_DIR=/data/chroma_db`
- `CHROMA_COLLECTION_NAME=codebase_rag_local`
- `LOCAL_CHROMA_COLLECTION_NAME=codebase_rag_local`
- `EVAL_TELEMETRY_PATH=/data/chroma_db/eval_telemetry.jsonl`
- `HF_HOME=/data/huggingface`
- `EMBEDDING_PROVIDER=local`
- `GENERATION_PROVIDER=groq`
- `LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`
- `LOCAL_EMBEDDING_BATCH_SIZE=16`
- `LOCAL_EMBEDDING_THREADS=2`
- `OMP_NUM_THREADS=2`
- `MKL_NUM_THREADS=2`
- `TOKENIZERS_PARALLELISM=false`
- `PYTHONDONTWRITEBYTECODE=1`
- `PYTHONUNBUFFERED=1`
- `PIP_NO_CACHE_DIR=1`
- `GROQ_API_KEY=<your_groq_api_key>`
- `GROQ_GENERATION_MODEL=openai/gpt-oss-20b`
- `RATE_LIMIT_ENABLED=true`
- `TRUST_PROXY_HEADERS=true`
- `API_ACCESS_TOKEN=` *(leave unset for public browser deployments, or configure a strong secret token; never place secrets in `VITE_*` variables)*
