"""
FastAPI entry point for ai-processor-linux.

Hosts the Linux/native-heavy multimodal capabilities (barcode, STT, TTS,
document parsing, face recognition). Processors lazy-load their models on first
use; when PREWARM_PROCESSORS is on, installed ones are warmed at startup so the
first request doesn't pay the cold load/download.
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.router import router
from app.core.config import get_settings
from app.core.exceptions import ImageProcessorError
from app.core.logger import get_logger

logger = get_logger(__name__)
_settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting up", extra={"service": _settings.app_name, "env": _settings.app_env})

    if _settings.prewarm_processors:
        from app.processors.registry import get_registry

        for cap, proc in get_registry().items():
            installed, missing = proc.available()
            if not installed:
                logger.info("Processor skipped (deps not installed)",
                            extra={"capability": cap, "missing": missing})
                continue
            try:
                proc.ensure_loaded()
                logger.info("Processor pre-warmed", extra={"capability": cap})
            except Exception as exc:  # noqa: BLE001 — never block startup
                logger.error("Processor pre-warm failed",
                             extra={"capability": cap, "error": str(exc)})

    yield

    logger.info("Shutting down", extra={"service": _settings.app_name})


def create_app() -> FastAPI:
    app = FastAPI(
        title=_settings.app_name,
        version="1.0.0",
        description="Linux/native multimodal processors (barcode, STT, TTS, document, face recognition).",
        docs_url="/docs" if _settings.app_debug else None,
        redoc_url="/redoc" if _settings.app_debug else None,
        lifespan=lifespan,
    )

    @app.exception_handler(ImageProcessorError)
    async def domain_exception_handler(request: Request, exc: ImageProcessorError) -> JSONResponse:
        logger.warning("Domain exception surfaced to HTTP",
                       extra={"error_code": exc.error_code, "detail": exc.message})
        return JSONResponse(status_code=422,
                            content={"error_code": exc.error_code, "error_message": exc.message})

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception", extra={"error": str(exc)})
        return JSONResponse(status_code=500,
                            content={"error_code": "INTERNAL_ERROR",
                                     "error_message": "An unexpected error occurred."})

    app.include_router(router)

    @app.get("/health", tags=["Health"], summary="Health check")
    async def health() -> dict:
        return {"status": "ok", "service": _settings.app_name}

    return app


app = create_app()
