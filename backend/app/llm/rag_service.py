"""End-to-end Hybrid RAG question-answering service."""

import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from app.core.config import Settings
from app.core.exceptions import SessionNotFoundError
from app.db.repositories import ChatRepository
from app.llm.ollama_client import OllamaClient
from app.llm.prompts import build_rag_messages
from app.retrieval.hybrid_retriever import HybridRetriever, HydratedHit
from app.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = (
    "I could not find relevant information in the uploaded documents to answer your question. "
    "Try uploading relevant documents or broadening your document filter."
)


class RAGService:
    """Orchestrates hybrid retrieval, cross-encoder reranking, and Ollama answer generation."""

    def __init__(
        self,
        *,
        settings: Settings,
        chat_repo: ChatRepository,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        ollama_client: OllamaClient,
    ):
        self.settings = settings
        self.chat_repo = chat_repo
        self.retriever = retriever
        self.reranker = reranker
        self.ollama_client = ollama_client

    def _resolve_session(self, session_uuid: Optional[str], query: str) -> Dict[str, Any]:
        if session_uuid:
            session = self.chat_repo.get_session_by_uuid(session_uuid)
            if not session:
                raise SessionNotFoundError(f"Chat session '{session_uuid}' not found.")
            return session
        title = query[:60] + ("..." if len(query) > 60 else "")
        return self.chat_repo.create_session(title=title)

    async def _retrieve_and_rerank(
        self,
        *,
        query: str,
        document_ids: Optional[List[int]],
        top_n: int,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[List[HydratedHit], int, int]:
        prior_question = next(
            (msg.get("content", "") for msg in reversed(history or []) if msg.get("role") == "user"),
            "",
        )
        retrieval_query = (
            f"{prior_question[-500:]}\nFollow-up: {query}"
            if prior_question and query.strip()
            else query
        )
        hybrid_out = await self.retriever.retrieve(
            retrieval_query,
            document_ids=document_ids,
            vector_k=self.settings.vector_top_k,
            bm25_k=self.settings.bm25_top_k,
            rrf_k=self.settings.rrf_k,
            rrf_top_k=self.settings.rrf_top_k,
        )
        reranked, rerank_ms = await self.reranker.rerank(
            retrieval_query,
            hybrid_out.rrf_hits,
            top_n=top_n,
            min_score=self.settings.rerank_min_score,
        )
        return reranked, hybrid_out.retrieval_ms, rerank_ms

    async def ask(
        self,
        *,
        query: str,
        session_uuid: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
        top_n: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run full synchronous Hybrid RAG Q&A and persist session logs."""
        total_start = time.perf_counter()
        await self.ollama_client.ensure_ready()
        eff_top_n = top_n or self.settings.rerank_top_n
        eff_temp = self.settings.llm_temperature if temperature is None else temperature
        eff_max_tokens = self.settings.llm_max_tokens if max_tokens is None else max_tokens
        eff_top_p = self.settings.llm_top_p if top_p is None else top_p

        session = self._resolve_session(session_uuid, query)
        history = self.chat_repo.get_session_messages(session["id"], limit=8)
        self.chat_repo.add_message(session_id=session["id"], role="user", content=query)

        citations, retrieval_ms, rerank_ms = await self._retrieve_and_rerank(
            query=query, document_ids=document_ids, top_n=eff_top_n, history=history
        )

        if not citations:
            total_ms = int((time.perf_counter() - total_start) * 1000)
            self.chat_repo.add_message(
                session_id=session["id"],
                role="assistant",
                content=NO_CONTEXT_ANSWER,
                citations=[],
                model_name=self.ollama_client.model,
                latency_ms=total_ms,
            )
            self.chat_repo.log_query(
                session_id=session["id"],
                query_text=query,
                document_filter=document_ids,
                vector_top_k=self.settings.vector_top_k,
                bm25_top_k=self.settings.bm25_top_k,
                rerank_top_n=eff_top_n,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=0,
                total_ms=total_ms,
                status="no_context",
            )
            return {
                "session_uuid": session["uuid"],
                "query": query,
                "answer": NO_CONTEXT_ANSWER,
                "model_name": self.ollama_client.model,
                "citations": [],
                "timings_ms": {
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "generation_ms": 0,
                    "total_ms": total_ms,
                },
                "grounded": False,
            }

        messages = build_rag_messages(query=query, chunks=citations, history=history)
        gen_start = time.perf_counter()
        answer = await self.ollama_client.chat(
            messages,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            top_p=eff_top_p,
            repeat_penalty=self.settings.llm_repeat_penalty,
        )
        generation_ms = int((time.perf_counter() - gen_start) * 1000)
        total_ms = int((time.perf_counter() - total_start) * 1000)

        citation_dicts = [c.to_dict() for c in citations]
        self.chat_repo.add_message(
            session_id=session["id"],
            role="assistant",
            content=answer,
            citations=citation_dicts,
            model_name=self.ollama_client.model,
            latency_ms=total_ms,
        )
        self.chat_repo.log_query(
            session_id=session["id"],
            query_text=query,
            document_filter=document_ids,
            vector_top_k=self.settings.vector_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            rerank_top_n=eff_top_n,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            status="success",
        )

        return {
            "session_uuid": session["uuid"],
            "query": query,
            "answer": answer,
            "model_name": self.ollama_client.model,
            "citations": citation_dicts,
            "timings_ms": {
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "generation_ms": generation_ms,
                "total_ms": total_ms,
            },
            "grounded": True,
        }

    async def stream_ask(
        self,
        *,
        query: str,
        session_uuid: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
        top_n: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        readiness_checked: bool = False,
    ) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) for retrieval citations, token deltas, and final metrics."""
        total_start = time.perf_counter()
        if not readiness_checked:
            await self.ollama_client.ensure_ready()
        eff_top_n = top_n or self.settings.rerank_top_n
        eff_temp = self.settings.llm_temperature if temperature is None else temperature
        eff_max_tokens = self.settings.llm_max_tokens if max_tokens is None else max_tokens
        eff_top_p = self.settings.llm_top_p if top_p is None else top_p

        session = self._resolve_session(session_uuid, query)
        history = self.chat_repo.get_session_messages(session["id"], limit=8)
        self.chat_repo.add_message(session_id=session["id"], role="user", content=query)

        citations, retrieval_ms, rerank_ms = await self._retrieve_and_rerank(
            query=query, document_ids=document_ids, top_n=eff_top_n, history=history
        )
        citation_dicts = [c.to_dict() for c in citations]

        source_refs = [
            {
                "source_index": idx,
                "chunk_id": citation["chunk_id"],
                "document_id": citation["document_id"],
                "document_name": citation.get("document_name") or citation["filename"],
                "page_number": citation.get("page_number"),
            }
            for idx, citation in enumerate(citation_dicts, start=1)
        ]
        yield f"event: citations\ndata: {json.dumps({'session_uuid': session['uuid'], 'conversation_id': session['uuid'], 'citations': citation_dicts, 'sources': source_refs, 'retrieved_chunks': citation_dicts, 'retrieval_ms': retrieval_ms, 'rerank_ms': rerank_ms})}\n\n"

        if not citations:
            total_ms = int((time.perf_counter() - total_start) * 1000)
            self.chat_repo.add_message(
                session_id=session["id"],
                role="assistant",
                content=NO_CONTEXT_ANSWER,
                citations=[],
                model_name=self.ollama_client.model,
                latency_ms=total_ms,
            )
            self.chat_repo.log_query(
                session_id=session["id"],
                query_text=query,
                document_filter=document_ids,
                vector_top_k=self.settings.vector_top_k,
                bm25_top_k=self.settings.bm25_top_k,
                rerank_top_n=eff_top_n,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=0,
                total_ms=total_ms,
                status="no_context",
            )
            yield f"event: delta\ndata: {json.dumps({'token': NO_CONTEXT_ANSWER})}\n\n"
            yield f"event: done\ndata: {json.dumps({'grounded': False, 'conversation_id': session['uuid'], 'model_name': self.ollama_client.model, 'timings_ms': {'retrieval_ms': retrieval_ms, 'rerank_ms': rerank_ms, 'generation_ms': 0, 'total_ms': total_ms}})}\n\n"
            return

        messages = build_rag_messages(query=query, chunks=citations, history=history)
        gen_start = time.perf_counter()
        chunks_collected: List[str] = []

        try:
            async for token in self.ollama_client.stream_chat(
                messages,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                top_p=eff_top_p,
                repeat_penalty=self.settings.llm_repeat_penalty,
            ):
                chunks_collected.append(token)
                yield f"event: delta\ndata: {json.dumps({'token': token})}\n\n"
        except Exception as exc:
            logger.warning("Streaming generation interrupted: %s", exc)
            yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"
            return

        answer = "".join(chunks_collected).strip()
        generation_ms = int((time.perf_counter() - gen_start) * 1000)
        total_ms = int((time.perf_counter() - total_start) * 1000)

        self.chat_repo.add_message(
            session_id=session["id"],
            role="assistant",
            content=answer,
            citations=citation_dicts,
            model_name=self.ollama_client.model,
            latency_ms=total_ms,
        )
        self.chat_repo.log_query(
            session_id=session["id"],
            query_text=query,
            document_filter=document_ids,
            vector_top_k=self.settings.vector_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            rerank_top_n=eff_top_n,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            status="success",
        )
        yield f"event: done\ndata: {json.dumps({'grounded': True, 'conversation_id': session['uuid'], 'model_name': self.ollama_client.model, 'timings_ms': {'retrieval_ms': retrieval_ms, 'rerank_ms': rerank_ms, 'generation_ms': generation_ms, 'total_ms': total_ms}})}\n\n"
