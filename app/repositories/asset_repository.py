"""
Asset repository — fetches arbitrary remote binary assets (audio clips,
documents, images) as raw bytes.

Distinct from ImageRepository, which decodes into a PIL Image. Audio and
document processors need the raw bytes (or a temp file path), so this
repository stays modality-agnostic.
"""

import base64

import httpx

from app.core.config import get_settings
from app.core.exceptions import DownloadError
from app.core.logger import get_logger

logger = get_logger(__name__)
_settings = get_settings()


class AssetRepository:
    """Async repository that downloads remote binary assets from URLs."""

    async def fetch_bytes(self, url: str, *, max_mb: int | None = None) -> bytes:
        """
        Download the asset at *url* and return its raw bytes.

        Parameters
        ----------
        url    : Publicly accessible URL.
        max_mb : Optional size cap; defaults to `asset_max_size_mb` in settings.

        Raises
        ------
        DownloadError : Network, HTTP, or size-limit failure.
        """
        logger.info("Fetching asset", extra={"url": url})

        timeout = _settings.image_download_timeout_seconds
        cap_mb = max_mb if max_mb is not None else _settings.asset_max_size_mb
        max_bytes = cap_mb * 1024 * 1024

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url, follow_redirects=True)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise DownloadError(url, f"HTTP {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            raise DownloadError(url, str(exc)) from exc

        content = response.content
        size_mb = len(content) / (1024 * 1024)
        if len(content) > max_bytes:
            raise DownloadError(url, f"asset {size_mb:.1f} MB exceeds {cap_mb} MB limit")

        logger.debug("Asset downloaded", extra={"url": url, "size_mb": round(size_mb, 2)})
        return content

    @staticmethod
    def decode_base64(data: str) -> bytes:
        """Decode a base64 payload (optionally a data: URI) into raw bytes."""
        if data.startswith("data:") and "," in data:
            data = data.split(",", 1)[1]
        try:
            return base64.b64decode(data, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise DownloadError("<base64>", f"invalid base64 payload: {exc}") from exc
