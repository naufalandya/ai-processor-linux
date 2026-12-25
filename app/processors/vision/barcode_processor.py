"""
Barcode / QR-code decoding processor backed by pyzbar (ZBar).

Decodes 1D barcodes (EAN/UPC/Code128/Code39/ITF/…) and 2D codes (QR, but not
DataMatrix — ZBar's QR + 1D coverage is the practical sweet spot) in a single
pass. pyzbar ships the ZBar shared library in its Windows wheels; on Linux the
`libzbar0` system package is required (added to the Dockerfile).

Why pyzbar over cv2.QRCodeDetector: cv2 (headless) only decodes QR, and the 1D
`cv2.barcode` module lives in opencv-contrib which we don't ship. pyzbar covers
both QR and the full 1D symbology set with one dependency.
"""

import time
from typing import ClassVar

import numpy as np
from PIL import Image

from app.core.logger import get_logger
from app.models.processor_schemas import BarcodeResult, BarcodeResponse
from app.processors.base import BaseProcessor

logger = get_logger(__name__)


class BarcodeProcessor(BaseProcessor):
    capability: ClassVar[str] = "barcode"
    engine: ClassVar[str] = "pyzbar"
    requires: ClassVar[list[str]] = ["pyzbar"]
    summary: ClassVar[str] = "Barcode & QR-code decoding (1D + QR, pyzbar/ZBar)."

    def _load(self) -> None:
        # pyzbar has no model to load; import here to surface a missing
        # native libzbar0 as EngineNotInstalledError rather than at boot.
        from pyzbar import pyzbar  # noqa: F401

        self._model = True

    async def run(self, image: Image.Image, *, symbologies: list[str] | None = None) -> BarcodeResponse:
        start = time.monotonic_ns() // 1_000_000
        results: list[BarcodeResult] = await self._run_blocking(self._infer, image, symbologies or [])
        return BarcodeResponse(
            engine=self.engine,
            found=bool(results),
            count=len(results),
            barcodes=results,
            processing_ms=(time.monotonic_ns() // 1_000_000) - start,
        )

    def _infer(self, image: Image.Image, symbologies: list[str]) -> list[BarcodeResult]:
        from pyzbar import pyzbar

        # ZBar wants grayscale; PIL "L" is the fastest reliable input.
        gray = np.asarray(image.convert("L"))

        wanted: set[str] | None = None
        if symbologies:
            wanted = {s.strip().upper() for s in symbologies if s.strip()}

        results: list[BarcodeResult] = []
        for d in pyzbar.decode(gray):
            sym = d.type  # e.g. "QRCODE", "EAN13", "CODE128"
            if wanted is not None and sym.upper() not in wanted:
                continue
            try:
                data = d.data.decode("utf-8")
            except UnicodeDecodeError:
                data = d.data.decode("latin-1", errors="replace")
            r = d.rect  # Rect(left, top, width, height)
            results.append(
                BarcodeResult(
                    type=sym,
                    data=data,
                    bbox=[float(r.left), float(r.top), float(r.left + r.width), float(r.top + r.height)],
                    quality=int(getattr(d, "quality", 0) or 0),
                )
            )
        return results
