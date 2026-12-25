"""
Real-data smoke tests for ai-processor-linux (barcode / STT / TTS / document /
face recognition). Capabilities whose native deps aren't installed skip cleanly.

Run (on Linux/WSL after `make setup`):
    python -m pytest tests/test_real_data.py -v
"""

import asyncio
import urllib.request

import numpy as np
import pytest
from PIL import Image

from app.processors.registry import get_processor, get_registry


def _run(coro):
    return asyncio.run(coro)


def _skip_if_missing(cap: str) -> None:
    installed, missing = get_registry()[cap].available()
    if not installed:
        pytest.skip(f"{cap}: deps not installed {missing}")


def _qr_image(payload: str):
    try:
        import qrcode
    except Exception:
        return None
    return qrcode.make(payload).convert("RGB")


def _zbar_loadable() -> bool:
    try:
        from pyzbar.pyzbar import decode
        decode(np.zeros((8, 8), dtype=np.uint8))
        return True
    except Exception:
        return False


def _download(url: str, name: str):
    from pathlib import Path
    d = Path(__file__).parent / "fixtures"
    d.mkdir(exist_ok=True)
    dest = d / name
    try:
        if not dest.exists() or dest.stat().st_size < 1000:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                dest.write_bytes(r.read())
        return dest
    except Exception:
        return None


# ─── Barcode / QR ────────────────────────────────────────────────────────────

def test_barcode_qr_roundtrip():
    _skip_if_missing("barcode")
    if not _zbar_loadable():
        pytest.skip("pyzbar native libzbar not loadable")
    qr = _qr_image("https://sirkal.id/test-123")
    if qr is None:
        pytest.skip("qrcode generator not installed")
    resp = _run(get_processor("barcode").run(qr))
    assert resp.found is True and resp.count >= 1
    assert any(b.data == "https://sirkal.id/test-123" for b in resp.barcodes)


# ─── TTS ─────────────────────────────────────────────────────────────────────

def test_tts_synthesizes_audio():
    _skip_if_missing("tts")
    wav = _run(get_processor("tts").run("Hello from Sirkal", voice=""))
    assert isinstance(wav, (bytes, bytearray)) and len(wav) > 1000


# ─── STT ─────────────────────────────────────────────────────────────────────

def test_stt_transcribes_speech():
    _skip_if_missing("stt")
    audio = None
    for i, url in enumerate((
        "https://upload.wikimedia.org/wikipedia/commons/c/c8/Example.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/9/9e/En-us-hello.ogg",
    )):
        p = _download(url, f"speech{i}.ogg")
        if p is not None:
            audio = p.read_bytes()
            break
    if not audio:
        pytest.skip("could not fetch a speech clip")
    resp = _run(get_processor("stt").run(audio, language=""))
    assert resp.error_code == ""
    assert isinstance(resp.text, str)


# ─── Document ────────────────────────────────────────────────────────────────

def test_document_parses_pdf():
    _skip_if_missing("document")
    pdf = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]"
        b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        b"4 0 obj<</Length 44>>stream\nBT /F1 24 Tf 40 100 Td (Sirkal) Tj ET\nendstream endobj\n"
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"trailer<</Root 1 0 R>>\n%%EOF"
    )
    resp = _run(get_processor("document").run(pdf, filename="test.pdf"))
    assert resp.error_code == ""
    assert isinstance(resp.markdown, str)


# ─── Face recognition ────────────────────────────────────────────────────────

def test_face_recognition_embeds():
    _skip_if_missing("face_recognition")
    p = _download("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg", "face.jpg")
    if p is None:
        pytest.skip("could not download a face photo")
    img = Image.open(p).convert("RGB")
    resp = _run(get_processor("face_recognition").embed(img))
    assert resp.error_code == ""
    if resp.count:
        assert len(resp.embeddings[0]) == 512
