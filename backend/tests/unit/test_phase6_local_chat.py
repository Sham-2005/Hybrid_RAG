"""SQLite conversation persistence and grounded Ollama orchestration tests."""

import asyncio
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import LLMServiceError
from app.db.database import Database
from app.db.repositories import ChatRepository
from app.llm.ollama_client import OllamaClient
from app.llm.rag_service import RAGService
from app.schemas.chat import OllamaHealthResponse
from app.retrieval.hybrid_retriever import HydratedHit


def test_chat_repository_persists_history_citations_and_query_timings(tmp_path):
    db = Database(tmp_path / "retrievo.sqlite")
    db.init_schema()
    repo = ChatRepository(db)
    session = repo.create_session(title="Random Forest")
    repo.add_message(session_id=session["id"], role="user", content="Why use trees?")
    citation = {"filename": "guide.pdf", "page_number": 2}
    repo.add_message(
        session_id=session["id"], role="assistant", content="They generalize.", citations=[citation]
    )
    repo.log_query(
        session_id=session["id"], query_text="Why use trees?", document_filter=None,
        vector_top_k=20, bm25_top_k=20, rerank_top_n=5, retrieval_ms=7, rerank_ms=3,
        generation_ms=12, total_ms=22, status="success",
    )

    assert repo.list_sessions()[0]["message_count"] == 2
    assert repo.get_session_messages(session["id"], limit=1)[0]["citations"] == [citation]
    with db.connection() as conn:
        log = conn.execute("SELECT * FROM chat_query_logs").fetchone()
        assert log["retrieval_ms"] == 7 and log["generation_ms"] == 12
    assert repo.delete_session(session["uuid"])
    assert repo.get_session_by_uuid(session["uuid"]) is None


def test_ollama_health_checks_reachability_and_model_installation(monkeypatch):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "llama3.1:8b"}]}

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            assert url == "http://localhost:11434/api/tags"
            return Response()

    monkeypatch.setattr("app.llm.ollama_client.httpx.AsyncClient", Client)
    client = OllamaClient(base_url="http://localhost:11434", model="llama3.1")
    status = asyncio.run(client.ensure_ready())
    assert status["reachable"] and status["model_available"]
    assert OllamaHealthResponse(**status).error is None

    missing = OllamaClient(base_url="http://localhost:11434", model="qwen-local")
    with pytest.raises(LLMServiceError, match="not installed"):
        asyncio.run(missing.ensure_ready())


def test_rag_service_uses_reranked_context_and_persists_conversation(tmp_path):
    db = Database(tmp_path / "chat.sqlite")
    db.init_schema()
    repo = ChatRepository(db)
    session = repo.create_session(title="Follow-up")
    repo.add_message(session_id=session["id"], role="user", content="Earlier question")
    repo.add_message(session_id=session["id"], role="assistant", content="Earlier grounded answer")

    hit = HydratedHit(
        chunk_id="chunk-uuid", vector_id=17, document_id=3, document_name="forest-guide.pdf",
        filename="forest-guide.pdf", content="Random Forest trains many trees on sampled data.",
        page_number=8, section_label="Ensembles", vector_score=0.72, vector_rank=2,
        bm25_score=1.4, bm25_rank=1, rrf_score=0.032, rrf_rank=1,
    )
    hit.rerank_score = 2.8
    hit.original_rank = 1
    hit.final_rank = 1

    class Retriever:
        async def retrieve(self, query, **kwargs):
            self.query = query
            return SimpleNamespace(rrf_hits=[hit], retrieval_ms=6)

    class Reranker:
        async def rerank(self, query, candidates, **kwargs):
            return candidates, 4

    class Ollama:
        model = "llama3.1"

        async def ensure_ready(self):
            return {"reachable": True, "model_available": True}

        async def chat(self, messages, **options):
            self.messages = messages
            self.options = options
            return "Random Forest trains many trees on sampled data. [Source 1] (forest-guide.pdf, page 8)"

    ollama = Ollama()
    retriever = Retriever()
    service = RAGService(
        settings=Settings(data_dir=tmp_path), chat_repo=repo, retriever=retriever,
        reranker=Reranker(), ollama_client=ollama,
    )
    result = asyncio.run(service.ask(
        query="How does the model use trees?", session_uuid=session["uuid"],
        max_tokens=256, top_p=0.8,
    ))

    assert result["grounded"] is True
    assert result["citations"][0]["page_number"] == 8
    assert retriever.query == "Earlier question\nFollow-up: How does the model use trees?"
    assert "forest-guide.pdf" in ollama.messages[-1]["content"]
    assert "Page 8" in ollama.messages[-1]["content"]
    assert any(message["content"] == "Earlier grounded answer" for message in ollama.messages)
    assert ollama.options["max_tokens"] == 256 and ollama.options["top_p"] == 0.8
    persisted = repo.get_session_messages(session["id"])
    assert persisted[-1]["content"] == result["answer"]
    assert persisted[-1]["citations"][0]["chunk_id"] == "chunk-uuid"
