"""
Core configuration for ai-processor-linux (Pydantic Settings, env-driven).

This service hosts the multimodal capabilities that need Linux / native builds
(barcode, STT, TTS, document parsing, face recognition) — split out of
image-processor-service so they run cleanly under WSL/Linux.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Application ────────────────────────────────────────────────────────────
    app_name: str = "ai-processor-linux"
    app_env: str = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8001

    # ── Logging ────────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: str = "json"  # "json" | "text"

    # ── Assets (audio / documents / images) ────────────────────────────────────
    image_download_timeout_seconds: int = 30
    image_max_size_mb: int = 10
    asset_max_size_mb: int = 50

    # Directory where processor model weights / caches are stored.
    processor_model_dir: str = "models"

    # Pre-load installed processors at startup so the first request doesn't pay
    # the cold model load/download. Set false for lazy per-request loading.
    prewarm_processors: bool = True

    # ── Face recognition (InsightFace buffalo_l) ───────────────────────────────
    face_model_pack: str = "buffalo_l"
    face_match_threshold: float = 0.35  # cosine similarity for "same person"

    # ── Speech-to-text (faster-whisper) ────────────────────────────────────────
    stt_model_size: str = "base"     # tiny | base | small | medium | large-v3
    stt_compute_type: str = "int8"   # int8 is fastest on CPU
    stt_device: str = "cpu"

    # ── Text-to-speech (Piper) ─────────────────────────────────────────────────
    tts_voice_model: str = "models/piper/en_US-lessac-medium.onnx"

    # Document parsing (Docling) and barcode (pyzbar) need no extra config.


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
