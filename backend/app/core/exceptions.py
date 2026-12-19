"""Domain exception hierarchy and FastAPI exception handler registration."""

import logging
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import request_id_ctx

logger = logging.getLogger(__name__)


class RetrievoError(Exception):
    """Base domain exception for Retrievo AI."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class ValidationError(RetrievoError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "VALIDATION_ERROR"


class UnsupportedFileError(RetrievoError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    error_code = "UNSUPPORTED_FILE_TYPE"


class FileTooLargeError(RetrievoError):
    status_code = 413
    error_code = "FILE_TOO_LARGE"


class DuplicateDocumentError(RetrievoError):
    status_code = status.HTTP_409_CONFLICT
    error_code = "DUPLICATE_DOCUMENT"


class DocumentNotFoundError(RetrievoError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "DOCUMENT_NOT_FOUND"


class SessionNotFoundError(RetrievoError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "SESSION_NOT_FOUND"


class IngestionError(RetrievoError):
    status_code = 422
    error_code = "INGESTION_FAILED"


class EmbeddingError(RetrievoError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "EMBEDDING_GENERATION_FAILED"


class IndexSyncError(RetrievoError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "INDEX_SYNC_ERROR"


class RerankerError(RetrievoError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "RERANKER_UNAVAILABLE"


class LLMServiceError(RetrievoError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "LLM_SERVICE_UNAVAILABLE"


def _error_payload(code: str, message: str) -> dict:
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id_ctx.get("-"),
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured JSON exception handlers to the FastAPI app."""

    @app.exception_handler(RetrievoError)
    async def handle_domain_error(_: Request, exc: RetrievoError) -> JSONResponse:
        logger.warning("Domain error [%s]: %s", exc.error_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg')}"
            for err in exc.errors()
        )
        logger.warning("Request validation error: %s", details)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=_error_payload("REQUEST_VALIDATION_ERROR", details or "Invalid request payload"),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload("INTERNAL_SERVER_ERROR", "An unexpected internal error occurred."),
        )
