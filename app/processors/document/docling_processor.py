"""
Document parsing processor backed by Docling.

Converts PDFs / DOCX / PPTX / images into clean Markdown with layout and
table structure preserved. Docling installs cleanly on 3.13 and runs on CPU.
"""

import tempfile
import time
from pathlib import Path
from typing import ClassVar

from app.core.logger import get_logger
from app.models.processor_schemas import DocumentParseResponse
from app.processors.base import BaseProcessor

logger = get_logger(__name__)


class DoclingProcessor(BaseProcessor):
    capability: ClassVar[str] = "document"
    engine: ClassVar[str] = "docling"
    requires: ClassVar[list[str]] = ["docling"]
    summary: ClassVar[str] = "Parse PDF/DOCX/PPTX/images into structured Markdown (Docling)."

    def _load(self) -> None:
        from docling.document_converter import DocumentConverter

        self._model = DocumentConverter()

    async def run(self, data: bytes, *, filename: str = "") -> DocumentParseResponse:
        start = time.monotonic_ns() // 1_000_000
        markdown, num_pages = await self._run_blocking(self._infer, data, filename)
        return DocumentParseResponse(
            engine=self.engine,
            markdown=markdown,
            num_pages=num_pages,
            processing_ms=(time.monotonic_ns() // 1_000_000) - start,
        )

    def _infer(self, data: bytes, filename: str) -> tuple[str, int]:
        suffix = Path(filename).suffix or ".pdf"
        # Docling works from a path; write to a temp file scoped to this call.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            result = self._model.convert(tmp_path)
            doc = result.document
            markdown = doc.export_to_markdown()
            num_pages = getattr(doc, "num_pages", lambda: 0)
            num_pages = num_pages() if callable(num_pages) else int(num_pages or 0)
            return markdown, int(num_pages)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
