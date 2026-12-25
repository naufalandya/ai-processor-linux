"""
Speech-to-text processor backed by faster-whisper (CTranslate2).

CTranslate2 int8 quantisation makes Whisper practical on CPU. The model
downloads from Hugging Face on first load and caches locally.
"""

import tempfile
import time
from pathlib import Path
from typing import ClassVar

from app.core.config import get_settings
from app.core.logger import get_logger
from app.models.processor_schemas import TranscribeResponse, TranscriptSegment
from app.processors.base import BaseProcessor

logger = get_logger(__name__)
_settings = get_settings()


class SpeechToTextProcessor(BaseProcessor):
    capability: ClassVar[str] = "stt"
    engine: ClassVar[str] = "faster-whisper"
    requires: ClassVar[list[str]] = ["faster_whisper"]
    summary: ClassVar[str] = "Speech-to-text transcription (faster-whisper / Whisper)."

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            _settings.stt_model_size,
            device=_settings.stt_device,
            compute_type=_settings.stt_compute_type,
        )

    async def run(self, audio: bytes, *, language: str = "") -> TranscribeResponse:
        start = time.monotonic_ns() // 1_000_000
        result = await self._run_blocking(self._infer, audio, language)
        text, lang, segments = result
        return TranscribeResponse(
            engine=self.engine,
            text=text,
            language=lang,
            segments=segments,
            processing_ms=(time.monotonic_ns() // 1_000_000) - start,
        )

    def _infer(self, audio: bytes, language: str) -> tuple[str, str, list[TranscriptSegment]]:
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
            tmp.write(audio)
            tmp_path = tmp.name
        try:
            segments_iter, info = self._model.transcribe(
                tmp_path,
                language=language or None,
                vad_filter=True,
            )
            segments: list[TranscriptSegment] = []
            parts: list[str] = []
            for seg in segments_iter:
                segments.append(
                    TranscriptSegment(
                        start=round(seg.start, 3),
                        end=round(seg.end, 3),
                        text=seg.text.strip(),
                    )
                )
                parts.append(seg.text.strip())
            return " ".join(parts).strip(), info.language, segments
        finally:
            Path(tmp_path).unlink(missing_ok=True)
