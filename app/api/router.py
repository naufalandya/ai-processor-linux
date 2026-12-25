"""
Top-level API router for ai-processor-linux.

Mounts the capability endpoints hosted by this service: barcode + face
recognition (vision), document parsing, and audio (STT/TTS).
"""

from fastapi import APIRouter

from app.api.v1.endpoints import audio, capabilities, document, vision

router = APIRouter()

router.include_router(capabilities.router, prefix="/v1", tags=["Capabilities"])
router.include_router(vision.router, prefix="/v1", tags=["Vision"])
router.include_router(document.router, prefix="/v1", tags=["Document"])
router.include_router(audio.router, prefix="/v1", tags=["Audio"])
