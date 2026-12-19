"""FastAPI application state container and dependency providers (Phases 1–7)."""

from dataclasses import dataclass
from fastapi import Request

from app.core.config import Settings, get_settings
from app.db.database import Database
from app.db.repositories import ChatRepository, DocumentRepository, EvaluationRepository
from app.evaluation.service import EvaluationService
from app.ingestion.pipeline import IngestionPipeline
from app.llm.ollama_client import OllamaClient
from app.llm.rag_service import RAGService
from app.ml.embedding_service import EmbeddingService
from app.ml.model_registry import ModelRegistry
from app.retrieval.bm25_store import BM25Store
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.vector_store import FaissVectorStore


@dataclass
class AppContainer:
    """Holds initialized services and SQLite repositories across all Retrievo AI phases."""

    settings: Settings
    db: Database
    doc_repo: DocumentRepository
    chat_repo: ChatRepository
    evaluation_repository: EvaluationRepository
    model_registry: ModelRegistry
    embedding_service: EmbeddingService
    vector_store: FaissVectorStore
    bm25_store: BM25Store
    ingestion_pipeline: IngestionPipeline
    semantic_retriever: SemanticRetriever
    hybrid_retriever: HybridRetriever
    reranker: CrossEncoderReranker
    ollama_client: OllamaClient
    rag_service: RAGService
    evaluation_service: EvaluationService


def build_container(settings: Settings | None = None) -> AppContainer:
    """Instantiate all repositories, indexes, local ML models, and RAG services."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    db = Database(cfg.sqlite_path)
    db.init_schema()

    doc_repo = DocumentRepository(db)
    chat_repo = ChatRepository(db)
    evaluation_repository = EvaluationRepository(db)

    model_registry = ModelRegistry(
        embedding_model_name=cfg.embedding_model_name,
        reranker_model_name=cfg.reranker_model_name,
        device=cfg.model_device,
    )
    embedding_service = EmbeddingService(
        doc_repo=doc_repo,
        model_registry=model_registry,
        batch_size=cfg.embedding_batch_size,
        normalize=cfg.embedding_normalize,
    )
    vector_store = FaissVectorStore(cfg.faiss_index_path, dimension=model_registry.embedding_dimension)
    bm25_store = BM25Store(cfg.bm25_index_path)

    ingestion_pipeline = IngestionPipeline(
        settings=cfg,
        doc_repo=doc_repo,
        embedding_service=embedding_service,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    semantic_retriever = SemanticRetriever(
        doc_repo=doc_repo,
        model_registry=model_registry,
        vector_store=vector_store,
    )
    hybrid_retriever = HybridRetriever(
        doc_repo=doc_repo,
        model_registry=model_registry,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    reranker = CrossEncoderReranker(
        model_registry=model_registry,
        batch_size=cfg.reranker_batch_size,
    )
    ollama_client = OllamaClient(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        timeout_seconds=cfg.ollama_timeout_seconds,
    )
    rag_service = RAGService(
        settings=cfg,
        chat_repo=chat_repo,
        retriever=hybrid_retriever,
        reranker=reranker,
        ollama_client=ollama_client,
    )
    evaluation_service = EvaluationService(
        settings=cfg,
        eval_repo=evaluation_repository,
        doc_repo=doc_repo,
        semantic_retriever=semantic_retriever,
        bm25_store=bm25_store,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        model_registry=model_registry,
        ollama_client=ollama_client,
    )

    return AppContainer(
        settings=cfg,
        db=db,
        doc_repo=doc_repo,
        chat_repo=chat_repo,
        evaluation_repository=evaluation_repository,
        model_registry=model_registry,
        embedding_service=embedding_service,
        vector_store=vector_store,
        bm25_store=bm25_store,
        ingestion_pipeline=ingestion_pipeline,
        semantic_retriever=semantic_retriever,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        ollama_client=ollama_client,
        rag_service=rag_service,
        evaluation_service=evaluation_service,
    )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning initialized AppContainer from app.state."""
    return request.app.state.container
