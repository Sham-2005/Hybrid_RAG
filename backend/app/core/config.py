"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for Retrievo AI backend services."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Retrievo AI"
    app_env: str = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    api_key: str = ""
    api_rate_limit_per_minute: int = Field(default=120, ge=1, le=10000)

    # Storage
    data_dir: Path = Field(default=Path("../data"))
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)

    # Chunking (Phase 2 defaults: 500 tokens, 100 token overlap)
    chunk_size: int = Field(default=500, ge=50, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)

    # Local ML models (SentenceTransformers)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    embedding_normalize: bool = True
    reranker_model_name: str = "BAAI/bge-reranker-base"
    model_device: str = "auto"

    # Retrieval & Reranking parameters
    vector_top_k: int = Field(default=20, ge=1, le=200)
    bm25_top_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_top_k: int = Field(default=15, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    reranker_batch_size: int = Field(default=16, ge=1, le=128)
    reranker_candidate_limit: int = Field(default=100, ge=1, le=500)
    rerank_min_score: float = Field(default=-100.0, ge=-100.0, le=10.0)

    # Local LLM via Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    llm_repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 700)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value

    @property
    def cors_origin_list(self) -> List[str]:
        """Return parsed CORS allowed origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_data_dir(self) -> Path:
        """Return resolved absolute data directory."""
        return self.data_dir.resolve()

    @property
    def sqlite_dir(self) -> Path:
        return self.resolved_data_dir / "sqlite"

    @property
    def sqlite_path(self) -> Path:
        return self.sqlite_dir / "retrievo.db"

    @property
    def uploads_dir(self) -> Path:
        return self.resolved_data_dir / "uploads"

    @property
    def indexes_dir(self) -> Path:
        return self.resolved_data_dir / "indexes"

    @property
    def faiss_index_path(self) -> Path:
        return self.indexes_dir / "faiss.index"

    @property
    def bm25_index_path(self) -> Path:
        return self.indexes_dir / "bm25.pkl"

    @property
    def logs_dir(self) -> Path:
        return self.resolved_data_dir / "logs"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required local storage directories if absent."""
        for directory in (
            self.resolved_data_dir,
            self.sqlite_dir,
            self.uploads_dir,
            self.indexes_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
