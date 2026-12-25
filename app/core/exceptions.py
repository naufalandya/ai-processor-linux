"""
Domain-level custom exceptions for the image processor service.
These are intentionally framework-agnostic — HTTP translation happens
in the API layer (exception handlers in main.py).
"""


class ImageProcessorError(Exception):
    """Base exception for all domain errors."""

    def __init__(self, message: str, error_code: str = "INTERNAL_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class ImageDownloadError(ImageProcessorError):
    """Raised when the image cannot be fetched from the provided URL."""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(
            message=f"Failed to download image from '{url}': {reason}",
            error_code="IMAGE_DOWNLOAD_ERROR",
        )


class ImageTooLargeError(ImageProcessorError):
    """Raised when the downloaded image exceeds the allowed size."""

    def __init__(self, size_mb: float, max_mb: int) -> None:
        super().__init__(
            message=f"Image size {size_mb:.1f} MB exceeds limit of {max_mb} MB.",
            error_code="IMAGE_TOO_LARGE",
        )


class ModelNotLoadedError(ImageProcessorError):
    """Raised when the AI model has not been initialised."""

    def __init__(self, detector: str) -> None:
        super().__init__(
            message=f"AI model for detector '{detector}' is not loaded.",
            error_code="MODEL_NOT_LOADED",
        )


class UnsupportedDetectorError(ImageProcessorError):
    """Raised when a requested detector type is not supported."""

    def __init__(self, detector: str) -> None:
        super().__init__(
            message=f"Detector '{detector}' is not supported by this service.",
            error_code="UNSUPPORTED_DETECTOR",
        )


class DetectionError(ImageProcessorError):
    """Raised when inference fails unexpectedly."""

    def __init__(self, reason: str) -> None:
        super().__init__(
            message=f"Detection failed: {reason}",
            error_code="DETECTION_ERROR",
        )


# ── Multimodal processor errors ────────────────────────────────────────────────


class UnsupportedCapabilityError(ImageProcessorError):
    """Raised when a requested capability/engine is not registered."""

    def __init__(self, capability: str) -> None:
        super().__init__(
            message=f"Capability '{capability}' is not supported by this service.",
            error_code="UNSUPPORTED_CAPABILITY",
        )


class EngineNotInstalledError(ImageProcessorError):
    """Raised when a processor's optional dependencies are missing.

    The service still boots without a capability's extras installed; the
    error only surfaces when that capability is actually invoked.
    """

    def __init__(self, capability: str, engine: str, missing: list[str]) -> None:
        packages = ", ".join(missing) if missing else "(unknown)"
        super().__init__(
            message=(
                f"Engine '{engine}' for capability '{capability}' is not installed. "
                f"Missing package(s): {packages}. "
                f"Install with: pip install -r requirements/{capability}.txt"
            ),
            error_code="ENGINE_NOT_INSTALLED",
        )


class ProcessingError(ImageProcessorError):
    """Raised when a processor fails during inference."""

    def __init__(self, capability: str, reason: str) -> None:
        super().__init__(
            message=f"Processing failed for '{capability}': {reason}",
            error_code="PROCESSING_ERROR",
        )


class DownloadError(ImageProcessorError):
    """Raised when a remote asset (audio / document) cannot be fetched."""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(
            message=f"Failed to download asset from '{url}': {reason}",
            error_code="DOWNLOAD_ERROR",
        )
