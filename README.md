# ai-processor-linux

Sibling of `image-processor-service` for the multimodal capabilities that need
**Linux / native builds** and don't install cleanly on Windows. Split out so
they can run under WSL/Linux while the Windows-friendly capabilities stay in
`image-processor-service`.

Same architecture and API contract (FastAPI, `BaseProcessor`, always-HTTP-200
with `error_code`/`error_message`). Default port **8001**.

## Capabilities

| Capability | Endpoint | Engine | System dep |
|---|---|---|---|
| `barcode` | `POST /v1/vision/barcode` | pyzbar (ZBar) | `libzbar0` |
| `face_recognition` | `POST /v1/vision/face-embeddings`, `POST /v1/vision/face-verify` | InsightFace | `libgl1` |
| `document` | `POST /v1/document/parse` | Docling | — |
| `stt` | `POST /v1/audio/transcribe` | faster-whisper | `ffmpeg` |
| `tts` | `POST /v1/audio/speak` | Piper | — |

`GET /v1/capabilities` reports install/load status. `GET /health` for liveness.

## Run (WSL / Linux)

```bash
sudo apt-get install -y libzbar0 ffmpeg libgl1 libglib2.0-0 build-essential cmake
make setup      # venv + install requirements.txt
make run        # uvicorn on :8001
# or: docker build -t ai-processor-linux . && docker run -p 8001:8001 ai-processor-linux
```

## Called by

`main-gateway-service` via `LINUX_PROCESSOR_URL`. The workflow nodes
`scan_barcode`, `parse_document`, `text_to_speech`, `face_verify`, and the STT
step of `transcribe_audio` route here; if `LINUX_PROCESSOR_URL` is unset the
gateway falls back to `IMAGE_PROCESSOR_URL`.
