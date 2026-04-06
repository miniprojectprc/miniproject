# ── VERIDEX Docker Image ─────────────────────────────────────────
# Multi-Agent Fake News Detection System
# Build: docker build -t veridex .
# Run:   docker run -p 5000:5000 --env-file .env veridex

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# System dependencies for EasyOCR fallback (libgl for cv2, libglib for processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer caching — rebuild only if deps change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn easyocr

# Copy application code
COPY . .

# Create uploads directory
RUN mkdir -p uploads

# Expose Flask port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/')" || exit 1

# Run with gunicorn (production WSGI server)
# - 2 workers (each loads FAISS index ~200MB, so keep low)
# - 120s timeout (LLM calls can take time)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "app:app"]
