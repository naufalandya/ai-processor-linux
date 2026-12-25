"""
Text-to-speech processor backed by Piper (ONNX).

Piper is fast, fully offline, and CPU-friendly. The configured voice model
(and its .json config) is auto-downloaded from the rhasspy/piper-voices
Hugging Face repo on first load if not already present.

Returns WAV bytes (the endpoint streams them with audio/wav).
"""

import io
import time
import urllib.request
import wave
from pathlib import Path
from typing import ClassVar

from app.core.config import get_settings
from app.core.exceptions import ProcessingError
from app.core.logger import get_logger
from app.processors.base import BaseProcessor

logger = get_logger(__name__)
_settings = get_settings()

# Default voice served from the official piper-voices repo.
_VOICE_BASE = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
)


class TextToSpeechProcessor(BaseProcessor):
    capability: ClassVar[str] = "tts"
    engine: ClassVar[str] = "piper"
    requires: ClassVar[list[str]] = ["piper"]
    summary: ClassVar[str] = "Text-to-speech synthesis (Piper/ONNX, offline)."

    def _voice_path(self, override: str = "") -> Path:
        return Path(override or _settings.tts_voice_model)

    def _ensure_voice(self, path: Path) -> None:
        """Download the default voice + config if the configured model is missing."""
        if path.exists():
            return
        # Only auto-download the known default voice; custom paths must exist.
        if path.name != "en_US-lessac-medium.onnx":
            raise ProcessingError(self.capability, f"voice model not found: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading Piper voice", extra={"voice": path.name})
        urllib.request.urlretrieve(_VOICE_BASE, path)  # noqa: S310 — trusted source
        urllib.request.urlretrieve(_VOICE_BASE + ".json", str(path) + ".json")  # noqa: S310

    def _load(self) -> None:
        from piper import PiperVoice

        voice_path = self._voice_path()
        self._ensure_voice(voice_path)
        self._model = PiperVoice.load(str(voice_path))

    async def run(self, text: str, *, voice: str = "") -> bytes:
        return await self._run_blocking(self._infer, text)

    def _infer(self, text: str) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            self._model.synthesize(text, wav_file)
        return buffer.getvalue()
