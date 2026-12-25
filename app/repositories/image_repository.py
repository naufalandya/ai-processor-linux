"""
Image repository — responsible only for fetching raw image bytes
from a remote URL and converting them to a PIL Image.

Keeping I/O here (not inside the AI services) makes both sides
independently testable.
"""

import io

import httpx
from PIL import Image

from app.core.config import get_settings
from app.core.exceptions import ImageDownloadError, ImageTooLargeError
from app.core.logger import get_logger

logger = get_logger(__name__)
_settings = get_settings()


class ImageRepository:
    """Async repository that downloads and validates images from URLs."""

    async def fetch(self, url: str) -> Image.Image:
        """
        Download the image at *url* and return it as a PIL Image.

        Raises
        ------
        ImageDownloadError : Network or HTTP failure.
        ImageTooLargeError : Content exceeds `image_max_size_mb`.
        """
        logger.info("Fetching image", extra={"url": url})

        timeout = _settings.image_download_timeout_seconds
        max_bytes = _settings.image_max_size_mb * 1024 * 1024

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url, follow_redirects=True)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ImageDownloadError(url, f"HTTP {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            raise ImageDownloadError(url, str(exc)) from exc

        content = response.content
        size_mb = len(content) / (1024 * 1024)

        if len(content) > max_bytes:
            raise ImageTooLargeError(size_mb, _settings.image_max_size_mb)

        logger.debug(
            "Image downloaded",
            extra={"url": url, "size_mb": round(size_mb, 2)},
        )

        try:
            image = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception as exc:
            raise ImageDownloadError(url, f"Cannot decode image: {exc}") from exc

        return image
