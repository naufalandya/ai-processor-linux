"""
Vision endpoints hosted by ai-processor-linux.

  POST /v1/vision/barcode           — barcode / QR decoding (pyzbar)
  POST /v1/vision/face-embeddings   — face embeddings (InsightFace)
  POST /v1/vision/face-verify       — 1:1 face verification (InsightFace)
"""

from fastapi import APIRouter, status

from app.api.v1.endpoints._inputs import guarded, resolve_image
from app.models.processor_schemas import (
    BarcodeRequest,
    BarcodeResponse,
    FaceEmbedRequest,
    FaceEmbedResponse,
    FaceVerifyRequest,
    FaceVerifyResponse,
    ImageInput,
)
from app.processors.registry import get_processor

router = APIRouter()


@router.post(
    "/vision/barcode",
    response_model=BarcodeResponse,
    status_code=status.HTTP_200_OK,
    summary="Decode barcodes / QR codes",
)
async def barcode(body: BarcodeRequest) -> BarcodeResponse:
    async def _do() -> BarcodeResponse:
        image = await resolve_image(body)
        return await get_processor("barcode").run(image, symbologies=body.symbologies)

    return await guarded(BarcodeResponse, _do)


@router.post(
    "/vision/face-embeddings",
    response_model=FaceEmbedResponse,
    status_code=status.HTTP_200_OK,
    summary="Compute face embeddings",
)
async def face_embeddings(body: FaceEmbedRequest) -> FaceEmbedResponse:
    async def _do() -> FaceEmbedResponse:
        image = await resolve_image(body)
        return await get_processor("face_recognition").embed(image)

    return await guarded(FaceEmbedResponse, _do)


@router.post(
    "/vision/face-verify",
    response_model=FaceVerifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify whether two images show the same person",
)
async def face_verify(body: FaceVerifyRequest) -> FaceVerifyResponse:
    async def _do() -> FaceVerifyResponse:
        image_a = await resolve_image(
            ImageInput(image_url=body.image_a_url, image_base64=body.image_a_base64)
        )
        image_b = await resolve_image(
            ImageInput(image_url=body.image_b_url, image_base64=body.image_b_base64)
        )
        return await get_processor("face_recognition").verify(image_a, image_b)

    return await guarded(FaceVerifyResponse, _do)
