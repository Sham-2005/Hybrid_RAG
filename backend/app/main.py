"""FastAPI application entry point for Retrievo AI (Phases 1–7)."""

from contextlib import asynccontextmanager
import hmac
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import AppContainer, build_container
from app.api.routes import chat, documents, evaluation, health, qa, search
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx
from app.core.security import SlidingWindowRateLimiter

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, *, preload_models: bool = False) -> FastAPI:
    """Create and configure the Retrievo AI FastAPI application."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    configure_logging(cfg.log_level, cfg.logs_dir)

    rate_limiter = SlidingWindowRateLimiter(limit=cfg.api_rate_limit_per_minute, window_seconds=60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container: AppContainer = build_container(cfg)
        app.state.container = container
        if preload_models:
            container.model_registry.load_all()
        logger.info("%s backend initialized (env=%s).", cfg.app_name, cfg.app_env)
        yield
        logger.info("%s backend shutting down.", cfg.app_name)

    app = FastAPI(
        title=cfg.app_name,
        description="Intelligent Document Retrieval & QA System using Hybrid RAG + Cross-Encoder Reranking",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            # Optional API key enforcement when API_KEY is configured
            if cfg.api_key and request.url.path.startswith(cfg.api_prefix):
                provided = request.headers.get("X-API-Key", "")
                if not hmac.compare_digest(provided, cfg.api_key):
                    return JSONResponse(
                        status_code=401,
                        content={
                            "error": {
                                "code": "UNAUTHORIZED",
                                "message": "Invalid or missing X-API-Key.",
                                "request_id": req_id,
                            }
                        },
                    )

            client_ip = request.client.host if request.client else "local"
            if request.url.path.startswith(cfg.api_prefix) and not rate_limiter.allow(client_ip):
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "code": "RATE_LIMIT_EXCEEDED",
                            "message": "Too many requests. Please slow down.",
                            "request_id": req_id,
                        }
                    },
                )

            response = await call_next(request)
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "%s %s -> %d (%dms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(app)

    prefix = cfg.api_prefix.rstrip("/")
    app.include_router(health.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)
    app.include_router(search.router, prefix=prefix)
    app.include_router(qa.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(evaluation.router, prefix=prefix)

    return app


app = create_app()
