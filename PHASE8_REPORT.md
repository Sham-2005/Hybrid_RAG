# Retrievo AI Phase 8 Report

Date: 2026-12-14

## Architecture

React/Vite provides the single-page workspace, served by Nginx in the containerized setup. Nginx serves static assets, proxies `/api/`, adds browser security headers, and applies a source-IP request limit. FastAPI validates inputs, enforces a shared API key when configured, applies a per-process sliding-window limit, and coordinates local retrieval and generation services. SQLite is the canonical document, chunk, embedding, conversation, and evaluation store. FAISS and BM25 are persisted derived indexes that can be rebuilt from SQLite. Sentence Transformers loads `all-MiniLM-L6-v2` and `BAAI/bge-reranker-base` locally. Ollama is a separate local service for Llama 3.1 generation.

## User interface

The application now has routes for Home/Landing, Dashboard, Document Management, Upload, Search Explorer, Reranking Visualization, AI Chat, Evaluation Dashboard, Conversation History, and Settings. Mobile navigation becomes a horizontally scrollable top bar. The existing upload component reports transfer progress; document management previews extracted text; chat shows streaming tokens and citations; evaluation shows measured experiment comparisons only when actual runs exist.

## Security and deployment changes

- Production configuration requires an API key with at least 32 characters. Protected API requests use `X-API-Key`; health checks are public for container liveness. The Settings page stores the key in the current browser's local storage.
- Backend API requests use a per-process sliding window (default 120 requests/minute); Nginx has an additional 120 requests/minute limit and burst allowance.
- Upload reads are capped at the configured maximum plus one byte before validation. Upload names are sanitized; disk names are generated UUIDs. Document deletion resolves the saved file and will only unlink a direct child of the uploads directory.
- API document/job/embedding failures are returned as generic messages, rather than exposing stored paths or model diagnostics. Raw database errors are omitted from health output.
- Compose binds the UI, backend, and Ollama ports to loopback; it persists app data, Hugging Face cache, and Ollama models. Ollama model initialization gates backend startup, and backend health gates frontend startup.
- `docker compose config -q` passed with a temporary validation key. Docker images were not built and containers were not started.

## Testing report

| Check | Result |
| --- | --- |
| Frontend production build (`npm run build`) | Passed |
| Frontend tests (`npm test -- --run`) | 3 passed |
| Backend selected tests (security, evaluation, semantic/hybrid retrieval, reranking, local chat) | 23 passed |
| Backend Python compile check (`python -m compileall -q app tests`) | Passed |
| Docker Compose configuration validation | Passed |
| Full backend suite (`pytest -q`) | Could not collect: missing `python-docx` and `langchain-text-splitters` in the active Python environment |
| Live app startup / full ingestion integration | Not verified: `faiss-cpu` is absent in the active Python environment |
| Ollama integration | Not verified: `http://localhost:11434` did not respond during the environment check |
| Docker image build or deployment | Not run |

The selected backend tests do not replace the blocked full integration suite. In particular, a live document upload through extraction and embedding, a real FAISS search, and an Ollama answer were not exercised in this environment. Pydantic and pytest also reported existing configuration warnings during the passing tests.

## Evaluation report

The Phase 7 evaluation workflow is implemented, including human-labeled graded relevance, a 100-query readiness gate, run-time label snapshots, four retrieval experiments, CSV exports, failure logging, and optional local LLM answer judging. The workspace has no evaluation corpus or human query judgments, so no retrieval or answer-quality scores are available. The dashboard correctly remains “Not evaluated”; no synthetic benchmark scores are reported.

## Known limitations

- The shared API key is single-user access control; it does not provide user identities, per-document ownership, or multi-tenant isolation. Development mode may run without an API key; production mode refuses this configuration.
- Backend rate limiting is in-memory and per process. Nginx supplies an additional single-container source-IP limit. Multi-instance deployments need shared rate-limit state and identity-aware access control.
- No TLS terminator, automated backup/restore, or multi-host storage is included. Use a trusted local network or add a secured reverse proxy before remote exposure.
- The live local embedding/reranker models and Ollama generation need model weights, suitable memory/compute, and local storage. First-time container startup requires network access to download dependencies and model weights.
- Benchmark conclusions depend on a real corpus and reviewer-labeled queries. Answer faithfulness/relevance values are estimates from the selected local LLM judge, not human ground truth or probabilities.
