"""Capabilities endpoint (v1) — introspect installed/loaded processors."""

from fastapi import APIRouter, status

from app.core.config import get_settings
from app.models.processor_schemas import CapabilitiesResponse, CapabilityInfo
from app.processors.registry import capability_status

router = APIRouter()
_settings = get_settings()


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="List multimodal capabilities and their install/load status",
    description=(
        "Reports every registered processor: its engine, whether its optional "
        "dependencies are installed, whether the model is currently loaded, and "
        "any missing packages. Use this to discover which extras still need installing."
    ),
)
async def capabilities() -> CapabilitiesResponse:
    rows = [CapabilityInfo(**row) for row in capability_status()]
    return CapabilitiesResponse(service=_settings.app_name, capabilities=rows)
