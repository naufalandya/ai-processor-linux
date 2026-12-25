"""
Face recognition processor backed by InsightFace (buffalo_l / ArcGraph).

Produces 512-d face embeddings and cosine-similarity verification. The
buffalo_l model pack auto-downloads to ~/.insightface on first load. Runs on
CPU via onnxruntime.
"""

import time
from typing import ClassVar

import numpy as np
from PIL import Image

from app.core.config import get_settings
from app.core.logger import get_logger
from app.models.processor_schemas import FaceEmbedResponse, FaceVerifyResponse
from app.processors.base import BaseProcessor

logger = get_logger(__name__)
_settings = get_settings()


class FaceRecognitionProcessor(BaseProcessor):
    capability: ClassVar[str] = "face_recognition"
    engine: ClassVar[str] = "insightface"
    requires: ClassVar[list[str]] = ["insightface", "onnxruntime"]
    summary: ClassVar[str] = "Face embeddings + verification (InsightFace buffalo_l)."

    def _load(self) -> None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name=_settings.face_model_pack,
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        self._model = app

    # ── Embeddings ──────────────────────────────────────────────────────────

    async def embed(self, image: Image.Image) -> FaceEmbedResponse:
        start = time.monotonic_ns() // 1_000_000
        embeddings: list[list[float]] = await self._run_blocking(self._infer_embeddings, image)
        return FaceEmbedResponse(
            engine=self.engine,
            count=len(embeddings),
            embeddings=embeddings,
            processing_ms=(time.monotonic_ns() // 1_000_000) - start,
        )

    # ── Verification ────────────────────────────────────────────────────────

    async def verify(self, image_a: Image.Image, image_b: Image.Image) -> FaceVerifyResponse:
        start = time.monotonic_ns() // 1_000_000
        similarity: float = await self._run_blocking(self._infer_similarity, image_a, image_b)
        return FaceVerifyResponse(
            engine=self.engine,
            same_person=similarity >= _settings.face_match_threshold,
            similarity=round(similarity, 4),
            processing_ms=(time.monotonic_ns() // 1_000_000) - start,
        )

    # ── Inference ───────────────────────────────────────────────────────────

    def _detect(self, image: Image.Image):
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        return self._model.get(bgr)

    def _infer_embeddings(self, image: Image.Image) -> list[list[float]]:
        faces = self._detect(image)
        return [f.normed_embedding.astype(float).tolist() for f in faces]

    def _infer_similarity(self, image_a: Image.Image, image_b: Image.Image) -> float:
        faces_a = self._detect(image_a)
        faces_b = self._detect(image_b)
        if not faces_a or not faces_b:
            return 0.0
        # Compare the most prominent face from each image.
        ea = faces_a[0].normed_embedding
        eb = faces_b[0].normed_embedding
        return float(np.dot(ea, eb))  # both are L2-normalised → cosine similarity
