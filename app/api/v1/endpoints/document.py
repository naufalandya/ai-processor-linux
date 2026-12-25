"""Document parsing endpoint (v1) — PDF/DOCX/etc → Markdown via Docling."""

from fastapi import APIRouter, status

from app.api.v1.endpoints._inputs import guarded, resolve_asset
from app.models.processor_schemas import DocumentParseRequest, DocumentParseResponse
from app.processors.registry import get_processor

router = APIRouter()


@router.post(
    "/document/parse",
    response_model=DocumentParseResponse,
    status_code=status.HTTP_200_OK,
    summary="Parse a document into Markdown",
    description=(
        "Converts a PDF / DOCX / PPTX / image document (URL or base64) into clean "
        "Markdown with tables and layout preserved. Pass `filename` to help format "
        "detection. Always HTTP 200; errors are in `error_code` / `error_message`."
    ),
)
async def parse_document(body: DocumentParseRequest) -> DocumentParseResponse:
    async def _do() -> DocumentParseResponse:
        data = await resolve_asset(body)
        return await get_processor("document").run(data, filename=body.filename)

    return await guarded(DocumentParseResponse, _do)
