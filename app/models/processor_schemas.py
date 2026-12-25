"""
Request / response schemas for the multimodal processor endpoints.

Kept separate from `schemas.py` (which mirrors the Go detection contract)
so the commodity-detection API stays untouched.

Convention: every response carries `error_code` / `error_message` (empty on
success) so callers never have to branch on HTTP status — mirroring the
existing DetectionResponse contract.
"""

from typing import Any

from pydantic import BaseModel, Field, HttpUrl


# ── Shared base ─────────────────────────────────────────────────────────────────


class ProcessorResponse(BaseModel):
    """Common envelope fields for every processor response."""

    engine: str = ""
    processing_ms: int = 0
    error_code: str = ""
    error_message: str = ""


class ImageInput(BaseModel):
    """One of image_url or image_base64 must be provided."""

    image_url: HttpUrl | None = Field(default=None, description="URL of the image")
    image_base64: str | None = Field(default=None, description="Base64 (or data URI) image")


class AssetInput(BaseModel):
    """One of url or base64 must be provided (audio clip or document)."""

    url: HttpUrl | None = Field(default=None, description="URL of the asset")
    base64: str | None = Field(default=None, description="Base64 (or data URI) asset")


# ── OCR ─────────────────────────────────────────────────────────────────────────


class OCRRequest(ImageInput):
    language: str = Field(default="", description="Optional language hint (e.g. 'en', 'id')")


class OCRLine(BaseModel):
    text: str
    confidence: float
    bbox: list[float] = Field(default_factory=list, description="[x1,y1,x2,y2]")


class OCRResponse(ProcessorResponse):
    text: str = ""
    lines: list[OCRLine] = Field(default_factory=list)


# ── Document parsing ────────────────────────────────────────────────────────────


class DocumentParseRequest(AssetInput):
    filename: str = Field(default="", description="Original filename (helps format detection)")


class DocumentParseResponse(ProcessorResponse):
    markdown: str = ""
    num_pages: int = 0


# ── NSFW ────────────────────────────────────────────────────────────────────────


class NSFWRequest(ImageInput):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class NSFWResponse(ProcessorResponse):
    is_nsfw: bool = False
    nsfw_score: float = 0.0
    scores: dict[str, float] = Field(default_factory=dict)


# ── Face detection ──────────────────────────────────────────────────────────────


class FaceDetectRequest(ImageInput):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class DetectedFace(BaseModel):
    bbox: list[float] = Field(default_factory=list, description="[x1,y1,x2,y2]")
    confidence: float = 0.0
    landmarks: list[list[float]] = Field(default_factory=list)


class FaceDetectResponse(ProcessorResponse):
    count: int = 0
    faces: list[DetectedFace] = Field(default_factory=list)


# ── Face recognition (embedding / verification) ─────────────────────────────────


class FaceEmbedRequest(ImageInput):
    pass


class FaceEmbedResponse(ProcessorResponse):
    count: int = 0
    embeddings: list[list[float]] = Field(default_factory=list)


class FaceVerifyRequest(BaseModel):
    image_a_url: HttpUrl | None = None
    image_a_base64: str | None = None
    image_b_url: HttpUrl | None = None
    image_b_base64: str | None = None


class FaceVerifyResponse(ProcessorResponse):
    same_person: bool = False
    similarity: float = 0.0


# ── Barcode / QR ────────────────────────────────────────────────────────────────


class BarcodeRequest(ImageInput):
    symbologies: list[str] = Field(
        default_factory=list,
        description="Optional filter, e.g. ['QRCODE','EAN13']. Empty = decode all.",
    )


class BarcodeResult(BaseModel):
    type: str = ""          # symbology, e.g. "QRCODE", "EAN13", "CODE128"
    data: str = ""          # decoded payload
    bbox: list[float] = Field(default_factory=list, description="[x1,y1,x2,y2]")
    quality: int = 0        # ZBar confidence heuristic (higher = better)


class BarcodeResponse(ProcessorResponse):
    found: bool = False
    count: int = 0
    barcodes: list[BarcodeResult] = Field(default_factory=list)


# ── Speech-to-text ──────────────────────────────────────────────────────────────


class TranscribeRequest(AssetInput):
    language: str = Field(default="", description="Force language, or '' to auto-detect")


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscribeResponse(ProcessorResponse):
    text: str = ""
    language: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)


# ── Text-to-speech ──────────────────────────────────────────────────────────────


class SpeakRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice: str = Field(default="", description="Optional voice model override")


# (TTS returns audio bytes directly, not JSON — see endpoint.)


# ── Language detection ──────────────────────────────────────────────────────────


class LanguageRequest(BaseModel):
    text: str = Field(..., description="Text to identify")


class LanguageResponse(ProcessorResponse):
    language: str = ""          # ISO 639-1 code
    language_name: str = ""
    confidence: float = 0.0


# ── Profanity ───────────────────────────────────────────────────────────────────


class ProfanityRequest(BaseModel):
    text: str = Field(..., description="Text to scan")
    censor: bool = Field(default=False, description="Return a censored copy of the text")


class ProfanityMatch(BaseModel):
    word: str
    start: int
    end: int


class ProfanityResponse(ProcessorResponse):
    has_profanity: bool = False
    matches: list[ProfanityMatch] = Field(default_factory=list)
    censored_text: str = ""


# ── Reranking ───────────────────────────────────────────────────────────────────


class RerankRequest(BaseModel):
    query: str = Field(..., description="Search query")
    documents: list[str] = Field(..., description="Candidate documents to rank")
    top_k: int = Field(default=0, ge=0, description="Return only top-k (0 = all)")


class RankedDocument(BaseModel):
    index: int
    score: float
    document: str


class RerankResponse(ProcessorResponse):
    results: list[RankedDocument] = Field(default_factory=list)


# ── Capabilities ────────────────────────────────────────────────────────────────


class CapabilityInfo(BaseModel):
    capability: str
    engine: str
    summary: str
    installed: bool
    loaded: bool
    missing_packages: list[str] = Field(default_factory=list)


class CapabilitiesResponse(BaseModel):
    service: str = ""
    capabilities: list[CapabilityInfo] = Field(default_factory=list)
