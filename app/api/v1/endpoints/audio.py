"""
Audio endpoints (v1).

  POST /v1/audio/transcribe  — speech-to-text (faster-whisper)
  POST /v1/audio/speak       — text-to-speech (Piper) → audio/wav bytes
"""

from fastapi import APIRouter, Response, status
from fastapi.responses import JSONResponse

from app.api.v1.endpoints._inputs import guarded, resolve_asset
from app.core.exceptions import ImageProcessorError
from app.core.logger import get_logger
from app.models.processor_schemas import (
    SpeakRequest,
    TranscribeRequest,
    TranscribeResponse,
)
from app.processors.registry import get_processor

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/audio/transcribe",
    response_model=TranscribeResponse,
    status_code=status.HTTP_200_OK,
    summary="Transcribe speech to text",
    description=(
        "Accepts an audio clip (URL or base64) and returns the transcript with "
        "timestamped segments and detected language. Always HTTP 200; errors in "
        "`error_code` / `error_message`."
    ),
)
async def transcribe(body: TranscribeRequest) -> TranscribeResponse:
    async def _do() -> TranscribeResponse:
        audio = await resolve_asset(body)
        return await get_processor("stt").run(audio, language=body.language)

    return await guarded(TranscribeResponse, _do)


@router.post(
    "/audio/speak",
    status_code=status.HTTP_200_OK,
    summary="Synthesize speech from text",
    description=(
        "Synthesizes speech with Piper and returns audio/wav bytes. On error, "
        "returns HTTP 200 with a JSON body containing `error_code`."
    ),
    responses={200: {"content": {"audio/wav": {}}}},
)
async def speak(body: SpeakRequest):
    try:
        wav_bytes = await get_processor("tts").run(body.text, voice=body.voice)
        return Response(content=wav_bytes, media_type="audio/wav")
    except ImageProcessorError as exc:
        logger.warning("TTS error", extra={"error_code": exc.error_code})
        return JSONResponse(
            status_code=200,
            content={"error_code": exc.error_code, "error_message": exc.message},
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected TTS error", extra={"error": str(exc)})
        return JSONResponse(
            status_code=200,
            content={"error_code": "INTERNAL_ERROR", "error_message": "An unexpected error occurred."},
        )
