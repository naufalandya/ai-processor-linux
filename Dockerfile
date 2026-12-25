FROM python:3.11-slim

WORKDIR /app

# System deps: libzbar0 (pyzbar/barcode), ffmpeg (faster-whisper audio decode),
# libgl1/libglib2.0-0 (opencv/insightface), build tools (insightface build).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libzbar0 ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev \
    build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p models

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
