"""
Processor registry for ai-processor-linux.

Single source of truth mapping capability keys → processor singletons. Only the
Linux/native-heavy capabilities live here; the Windows-friendly ones (OCR, NSFW,
face detection, language, profanity, rerank) stay in image-processor-service.
"""

from functools import lru_cache

from app.core.exceptions import UnsupportedCapabilityError
from app.processors.base import BaseProcessor

from app.processors.vision.barcode_processor import BarcodeProcessor
from app.processors.vision.face_recognition_processor import FaceRecognitionProcessor
from app.processors.document.docling_processor import DoclingProcessor
from app.processors.audio.stt_processor import SpeechToTextProcessor
from app.processors.audio.tts_processor import TextToSpeechProcessor


def _build_registry() -> dict[str, BaseProcessor]:
    processors: list[BaseProcessor] = [
        BarcodeProcessor(),
        FaceRecognitionProcessor(),
        DoclingProcessor(),
        SpeechToTextProcessor(),
        TextToSpeechProcessor(),
    ]
    return {p.capability: p for p in processors}


@lru_cache
def get_registry() -> dict[str, BaseProcessor]:
    """Return the cached capability → processor registry."""
    return _build_registry()


def get_processor(capability: str) -> BaseProcessor:
    """Look up a processor by capability key or raise UnsupportedCapabilityError."""
    processor = get_registry().get(capability)
    if processor is None:
        raise UnsupportedCapabilityError(capability)
    return processor


def capability_status() -> list[dict]:
    """Snapshot of every capability's install/load status (for /v1/capabilities)."""
    rows = []
    for cap, proc in get_registry().items():
        installed, missing = proc.available()
        rows.append(
            {
                "capability": cap,
                "engine": proc.engine,
                "summary": proc.summary,
                "installed": installed,
                "loaded": proc.is_loaded,
                "missing_packages": missing,
            }
        )
    return rows
