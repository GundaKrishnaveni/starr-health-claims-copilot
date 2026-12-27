FROM python:3.11-slim

# System deps: Tesseract OCR (English + Hindi bonus pack) + OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY static/ ./static/
COPY evals/ ./evals/
COPY tests/ ./tests/
COPY CHANGELOG.md README.md ARCHITECTURE.md ./

ENV PORT=8000 \
    DATA_DIR=/app/runtime_data \
    TESSERACT_CMD=tesseract \
    OCR_LANG=eng+hin \
    ENABLE_EVAL_HOOK=true \
    LOCAL_ONLY_PROCESSING=true \
    DATA_REGION="ap-south-1 (India)"

RUN mkdir -p /app/runtime_data/uploads

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
