"""Pytest fixtures for Phase 1 Retrievo AI ingestion tests."""

from pathlib import Path
import pytest

from app.core.config import Settings


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        data_dir=tmp_path / "data",
        max_upload_size_mb=1,
    )
    cfg.ensure_directories()
    return cfg
