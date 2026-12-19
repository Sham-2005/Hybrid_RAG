# Retrievo AI

**Local document ingestion and hybrid retrieval system.**

Document extraction, embeddings, FAISS vector search, BM25 keyword search, and rank fusion run locally with zero external embedding APIs.

## Tech Stack
- **Frontend**: React.js (Vite)
- **Backend**: Python + FastAPI
- **Document Processing**: PyMuPDF (`fitz`), `python-docx`, `pandas` (`openpyxl`)
- **Text Splitting**: LangChain Text Splitters (`RecursiveCharacterTextSplitter`)
- **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Search**: FAISS (`IndexIDMap2` + `IndexFlatIP`)
- **Keyword Search**: BM25 (`rank-bm25`)
- **Fusion**: Reciprocal Rank Fusion (RRF)
- **Local LLM**: Ollama (`llama3.1`, configurable)
- **Database**: SQLite (WAL mode)
- **Deployment**: Docker & Docker Compose

## Quick Start (Local Development)

### 1. Local LLM Setup
```bash
ollama pull llama3.1
```

### 2. Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Quick Start (Docker Compose)
```bash
docker compose up --build
```
- Frontend UI: `http://localhost:3000`
- Backend API Docs: `http://localhost:8000/docs`
- Ollama API: `http://localhost:11434`

## Running Tests
```bash
# Backend unit, integration & retrieval evaluation tests
cd backend
pytest

# Frontend component tests
cd frontend
npm test
```

## Phase 2: Chunking and Local Embeddings

After Phase 1 stores extracted page/section segments in SQLite, the ingestion pipeline splits each segment with LangChain's `RecursiveCharacterTextSplitter`. The default is 500 deterministic word-and-punctuation tokens with 100 tokens of overlap; both values can be configured with `CHUNK_SIZE` and `CHUNK_OVERLAP`. Every chunk keeps its document ID/name and source page, receives a UUID, and stores its content hash and metadata in SQLite.

The embedding service loads `sentence-transformers/all-MiniLM-L6-v2` locally through Sentence Transformers. It encodes unique chunk texts in configurable batches (`EMBEDDING_BATCH_SIZE`, default 32), validates the returned 384-dimensional vectors, L2-normalizes them by default, and persists float32 vector bytes in SQLite. Matching content, model, and normalization mode reuse a stored vector. Reprocessing uses saved Phase 1 segments, can change chunk settings, and accepts `force_reembed` to rebuild vectors.

Example (shortened):

```text
chunk_index=0 page=1: "Retrievo AI stores extracted text in SQLite. Each page is preserved..."
chunk_index=1 page=1: "Each page is preserved... [next 400 tokens]"
chunk_id=4a…  embedding_status=completed  embedding_dim=384
```

Sentence Transformers tokenizes each chunk into model subwords, maps them through the MiniLM transformer, and pools the token representations into one 384-number vector. For example, `[0.021, -0.084, ...]` is a point in the model's semantic space; nearby vectors indicate text with related meaning. Normalization scales the vector to length 1, making dot product comparable to cosine similarity. The values are persisted locally; this pipeline makes no external embedding API calls.

Inspect stored chunks through `GET /api/v1/documents/{id}/chunks`; trigger reprocessing through `POST /api/v1/documents/{id}/reprocess`.

## Phase 3: FAISS Semantic Search

Successful chunk embeddings are indexed in a persistent `IndexIDMap2(IndexFlatIP)` FAISS index. Unit-normalized vectors make inner product equivalent to cosine similarity. FAISS IDs use the SQLite chunk row ID; results are joined back to SQLite for the stable chunk UUID, content, document name, and page metadata. On backend startup, SQLite embeddings rebuild and reconcile the index, allowing recovery from a missing, stale, or unreadable index file. New ingestion, reprocessing, and document deletion update the index as well.

Semantic search is available at `POST /api/v1/search/semantic`:

```json
{"query":"Explain machine learning","top_k":10}
```

The response contains ranked passages, cosine similarity scores, document names, page numbers, and chunk UUIDs. The semantic-only route remains available alongside the hybrid interface. Phase 3 implemented vector retrieval on its own; Phase 4 adds BM25 and fusion.

## Phase 4: BM25 and Hybrid Retrieval

BM25 indexes the tokenized text of SQLite chunks and persists its corpus locally. At startup, the corpus is reconciled from SQLite; ingestion, reprocessing, and deletion update it incrementally. Hybrid search runs BM25 and FAISS in parallel, returns both independent result lists, then merges unique chunks with Reciprocal Rank Fusion (`1 / (60 + rank)` from each retriever where present). Original BM25 and FAISS ranks and scores remain attached to combined results. If one retriever fails, the other can still return results.

Use `POST /api/search/hybrid` (also available under `/api/v1/search/hybrid`):

```json
{"query":"Explain Random Forest","top_k":20}
```

Optional `vector_k`, `bm25_k`, `rrf_k`, and `document_ids` fields tune the candidate lists, RRF constant, and corpus filter. The Hybrid Retrieval page compares BM25 keyword scores, FAISS cosine scores, and the fused ranking. This phase does not apply a cross-encoder reranker.

## Phase 5: Cross-Encoder Reranking

`POST /api/search/rerank` (also `/api/v1/search/rerank`) first retrieves a configurable number of RRF candidates, then scores query-passage pairs with the cached local `BAAI/bge-reranker-base` CrossEncoder. The reranker uses the configured CPU or automatically selected CUDA device and processes candidates in batches. It returns all scored candidates in their original hybrid order plus the requested final top K, including original/new rank positions and source metadata. Cross-encoder relevance scores are raw model outputs, not probabilities or percentages, and are distinct from FAISS cosine and RRF scores. Model load and inference errors return a reranker-unavailable error.

```json
{"query":"How does Random Forest reduce overfitting?","candidate_count":20,"top_k":5}
```

The Reranking page visualizes before and after positions, scores, and rank changes. Retrieval evaluation helpers report Precision@K, Recall@K, MRR, NDCG@K, and latency for labeled ranking fixtures.

## Phase 6: Grounded Local Chat

The `/chat` API composes hybrid retrieval, BGE reranking, a context-only prompt, and Ollama generation. `OLLAMA_MODEL` selects the local model (default `llama3.1`); `OLLAMA_BASE_URL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TOP_P`, `LLM_REPEAT_PENALTY`, and `OLLAMA_TIMEOUT_SECONDS` configure the local server and generation. The API checks `/api/tags` and returns a service-unavailable error if Ollama or the selected model is missing. No paid or remote LLM API is used.

`POST /api/chat` accepts `question`, optional `conversation_id`, optional `document_ids`, and generation controls. It returns the grounded answer, source references, retrieved/reranked chunks, raw reranker scores, and timing breakdown. Use `POST /api/chat/stream` for server-sent answer tokens; `GET /api/chat/health` checks Ollama and model availability. The Ask Documents interface keeps local conversation history, streams answers, and lets you expand the supporting passages and page references. Unsupported questions receive a clear insufficient-evidence response.

## Phase 7: Retrieval Evaluation

The Evaluation page compares FAISS, BM25, BM25+FAISS RRF, and RRF+BGE reranking using the same judged query set. Metrics are computed from ranked stable chunk UUIDs and graded labels (0–3), using Precision@K, Recall@K, MRR, and graded NDCG@K. Each run persists its per-query rankings, scores, timings, answer text, and optional local Ollama judge scores in SQLite. Results and rankings can be exported as CSV; failed experiments are retained with their error reason. Answer faithfulness/relevance scores are local LLM judge estimates and are not probabilities.

No benchmark dataset or corpus judgments are bundled. Download the blank CSV template from the Evaluation page, add at least 100 real queries with chunk UUIDs from the current corpus, and import the reviewer-assigned labels. Each query must have at least one label above 0. The importer validates that all referenced UUIDs exist; update judgments after corpus reprocessing changes chunk IDs. The template has one row per query/chunk judgment, with optional expected answer and rationales. Dashboard metrics show “Not evaluated” until a real run records them; no sample performance values are seeded.

The API is available under `/api/v1/evaluation` and `/api/evaluation`: `GET /dashboard`, `GET /dataset/template.csv`, `POST /dataset/import` (multipart field `file`), `POST /runs`, `GET /runs/{run_id}`, and `GET /runs/{run_id}/export.csv`. Runs require 100 currently judged queries. Answer generation and evaluation use the configured local Ollama model; unavailability leaves retrieval measurements intact and records answer evaluation as unavailable. The database and BM25/FAISS index must be populated, and the declared backend dependencies including `faiss-cpu`, Sentence Transformers, and `rank-bm25` installed, before running real experiments.

## Phase 8: Application, Security, and Deployment

### Architecture and folders

```text
backend/
  app/
    api/routes/       FastAPI document, search, chat, health, and evaluation routes
    core/             Settings, security helpers, logging, exceptions
    db/               SQLite schema, entities, and repositories
    evaluation/       Evaluation runner, metrics aggregation
    ingestion/        Extraction, chunking, embedding, index synchronization
    llm/              Local Ollama client and grounded RAG prompts
    ml/               Cached Sentence Transformer and Cross-Encoder models
    retrieval/        FAISS, BM25, RRF, hybrid retrieval, metrics, reranking
    schemas/           Validated API request and response models
  tests/               Unit, integration, and evaluation tests
frontend/
  src/api/             Backend clients
  src/components/      Navigation, upload, citation, and document components
  src/pages/            Landing, dashboard, documents, upload, chat, search,
                        reranking, evaluation, history, and settings
  Dockerfile            Multi-stage Vite build and Nginx static server
data/                   Persistent local SQLite, uploads, indexes, and logs
docker-compose.yml      Frontend, backend, Ollama, and model initialization
```

The backend uses FastAPI and SQLite as the canonical store. FAISS and BM25 are rebuildable local indexes. Sentence Transformers caches the embedding and BGE Cross-Encoder models. Ollama runs as a separate local service. The React single-page frontend is built by Vite and served by Nginx, which proxies API calls and applies an additional request limit.

### Installation and local execution

Requirements: Python 3.12, Node.js 22, npm, and Ollama. Install the configured local model with `ollama pull llama3.1`. The first Sentence Transformers model load downloads weights if they are not already cached.

1. Copy `.env.example` to `.env`. Generate a secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`; set it as `API_KEY` for direct backend use and as `RETRIEVO_API_KEY` for Compose. For a local direct run, `OLLAMA_BASE_URL` should be `http://localhost:11434` and `DATA_DIR` should point to the repository's `data` directory (the sample `../data` is relative to `backend/`).
2. Install backend packages and start FastAPI:

   ```powershell
   cd backend
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```

3. In another terminal, start the frontend:

   ```powershell
   cd frontend
   npm ci
   npm run dev
   ```

4. Open `http://localhost:5173`, go to Settings, and enter the configured backend API key when one is set. The API is `http://localhost:8000/api/v1`; OpenAPI docs are at `http://localhost:8000/docs`.

### Docker deployment

Docker Compose runs Ollama separately from the API and UI. From the repository root, configure `.env` with a strong `RETRIEVO_API_KEY`, then start the services:

```powershell
docker compose up --build -d
docker compose logs -f backend ollama-init
```

Open `http://localhost:3000` and enter the same API key in Settings. The frontend is available on port 3000. The backend is available on host port 18000 (container port 8000) and is bound to loopback only; Ollama is available at host port 11435 (container port 11434) for local administration. `data/` persists SQLite, uploaded files, and retrieval indexes; named volumes persist Hugging Face model caches and Ollama models. To stop services, use `docker compose down`; to remove model caches, explicitly remove the named volumes. First startup downloads Python packages, embedding/reranker model weights, and the selected Ollama model, so it requires network access and substantial disk space. No Docker build or live deployment is claimed unless it has been run and verified.

### Security and operating limits

- Production startup refuses to run without an API key of at least 32 characters. Send it as `X-API-Key`; all API paths except health require it. The React settings page stores the key in that browser's local storage. This is single-user shared-key access control, not multi-user identity or per-document ownership.
- API requests are limited per client in the backend; Nginx enforces an additional per-source-IP limit. The built-in backend limiter is in-memory and per process. For multi-worker or public deployments, use a shared rate-limit service and identity-aware authorization.
- Uploads accept PDF, DOCX, TXT, or CSV, verify the declared MIME type and file signature/structure, sanitize the display name, enforce `MAX_UPLOAD_SIZE_MB`, and store bytes under generated UUID names. Reads stop after the configured limit plus one byte. Deletion resolves the stored file path and refuses to unlink outside the configured uploads directory.
- API errors are structured and unexpected exceptions hide implementation details. Document processing errors returned to clients are generic; server logs retain diagnostic detail. Health checks do not return raw SQLite exceptions.
- CORS is configurable with `CORS_ORIGINS`. Do not expose the service to untrusted networks without TLS termination, strong secrets, backups, and appropriate identity controls.

### API reference

All endpoints are under `/api/v1` (the search, chat, Q&A, and evaluation endpoints also have selected `/api` aliases). Use the `X-API-Key` header when enabled.

| Route | Purpose |
| --- | --- |
| `GET /health`, `GET /stats` | Liveness and corpus totals |
| `POST /documents/upload`, `GET /documents`, `GET /documents/{id}` | Upload and manage source documents |
| `GET /documents/{id}/content`, `GET /documents/{id}/chunks` | Inspect extracted text and chunks |
| `POST /documents/{id}/reprocess`, `DELETE /documents/{id}` | Reprocess or delete a document and its indexes |
| `POST /search/semantic` | FAISS semantic retrieval |
| `POST /search/hybrid` | BM25, FAISS, and RRF comparison |
| `POST /search/rerank` | Hybrid retrieval with BGE Cross-Encoder reranking |
| `POST /chat`, `POST /chat/stream`, `GET /chat/health` | Local grounded chat and Ollama check |
| `POST /qa/ask`, `POST /qa/stream` | Q&A API and SSE response |
| `GET /qa/sessions`, `GET /qa/sessions/{uuid}`, `DELETE /qa/sessions/{uuid}` | Conversation history |
| `/evaluation/*` | Human-judged evaluation, runs, and CSV export (see Phase 7) |

FastAPI's interactive schema and request models at `/docs` are the detailed API contract. Responses include citations and page references when available; they do not expose stored filesystem paths.

### Database schema

SQLite creates these principal tables on startup: `documents` (file metadata/status/hash), `document_segments` (extracted page or section text), `chunks` (content, page/document metadata, embedding status and vector blob), `ingestion_jobs`, `chat_sessions`, `chat_messages`, `chat_query_logs`, `evaluation_queries`, `evaluation_judgments`, `evaluation_runs`, `evaluation_run_queries` (immutable per-run query/label snapshots), and `evaluation_run_results` (rankings, metrics, latencies, answers, and judge scores). Foreign keys cascade document children, conversation messages, and evaluation run data. The FAISS and BM25 files are persisted indexes rebuilt from SQLite on backend startup if necessary.

### Model configuration

Set `EMBEDDING_MODEL_NAME` (default `sentence-transformers/all-MiniLM-L6-v2`), `EMBEDDING_BATCH_SIZE` (32), `EMBEDDING_NORMALIZE` (true), `RERANKER_MODEL_NAME` (default `BAAI/bge-reranker-base`), `RERANKER_BATCH_SIZE` (16), and `MODEL_DEVICE` (`auto`, `cpu`, or supported accelerator). Embeddings are 384-dimensional and normalized for inner-product/cosine FAISS search. Set `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (default `llama3.1`), `OLLAMA_TIMEOUT_SECONDS`, and `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TOP_P`, `LLM_REPEAT_PENALTY` for local generation. Keep the Hugging Face and Ollama storage volumes persistent to avoid repeated downloads.

### Tests and evaluation report

Run `cd backend; pytest` for Python tests and `cd frontend; npm test -- --run` plus `npm run build` for UI checks. Integration tests use temporary SQLite storage and local service/model requirements; live integration coverage cannot be inferred from unit-test success. Phase 7 evaluation must be run with at least 100 human-labeled queries against a populated document corpus. The dashboard and per-run CSV are the source of measured precision, recall, MRR, NDCG, latency, answer faithfulness, and answer relevance. With an empty evaluation dataset, those results remain “Not evaluated.” Consult `PHASE8_REPORT.md` for the checks actually completed in the current environment and known blockers.
