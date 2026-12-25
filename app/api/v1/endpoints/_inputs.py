"""
Shared input-resolution helpers for the processor endpoints.

Every processor accepts its payload either as a URL or as an inline base64
blob. These helpers centralise fetching/decoding so each endpoint stays thin.
"""

import io
from typing import Awaitable, Callable, TypeVar

from PIL import Image

from app.core.exceptions import DownloadError, ImageProcessorError
from app.core.logger import get_logger
from app.models.processor_schemas import AssetInput, ImageInput, ProcessorResponse
from app.repositories.asset_repository import AssetRepository
from app.repositories.image_repository import ImageRepository

logger = get_logger(__name__)

_image_repo = ImageRepository()
_asset_repo = AssetRepository()

R = TypeVar("R", bound=ProcessorResponse)


async def guarded(response_cls: type[R], fn: Callable[[], Awaitable[R]]) -> R:
    """
    Run a processor coroutine and never propagate domain errors as HTTP 5xx.

    On any ImageProcessorError (missing engine, download failure, inference
    error) return an instance of *response_cls* with error_code/error_message
    populated and HTTP 200 — mirroring the DetectionResponse contract.
    """
    try:
        return await fn()
    except ImageProcessorError as exc:
        logger.warning(
            "Processor error surfaced in body",
            extra={"error_code": exc.error_code, "detail": exc.message},
        )
        return response_cls(error_code=exc.error_code, error_message=exc.message)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected processor error", extra={"error": str(exc)})
        return response_cls(
            error_code="INTERNAL_ERROR", error_message="An unexpected error occurred."
        )


async def resolve_image(payload: ImageInput) -> Image.Image:
    """Return a PIL RGB image from either image_url or image_base64."""
    if payload.image_url:
        return await _image_repo.fetch(str(payload.image_url))
    if payload.image_base64:
        data = AssetRepository.decode_base64(payload.image_base64)
        try:
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise DownloadError("<base64>", f"cannot decode image: {exc}") from exc
    raise DownloadError("<input>", "provide either image_url or image_base64")


async def resolve_asset(payload: AssetInput) -> bytes:
    """Return raw bytes from either url or base64 (audio / document)."""
    if payload.url:
        return await _asset_repo.fetch_bytes(str(payload.url))
    if payload.base64:
        return AssetRepository.decode_base64(payload.base64)
    raise DownloadError("<input>", "provide either url or base64")
