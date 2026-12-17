# ============================================================================
# Stage 1: Build the React Frontend (Vite -> static assets in /app/frontend/dist)
# ============================================================================
FROM node:22-alpine AS frontend-builder
WORKDIR /build
COPY frontend/package*.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ============================================================================
# Stage 2: Lightweight Production Runtime (Python + FastAPI + Model + Static UI)
# ============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/artifacts \
    PORT=8000

WORKDIR /app

# Install minimal production dependencies
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy API source, trained model artifacts, and compiled React SPA
COPY api/ ./api/
COPY artifacts/ ./artifacts/
COPY --from=frontend-builder /build/dist ./frontend/dist

# Ensure unsupervised bundle compatibility across scikit-learn minor releases if needed during build
COPY data/ ./data/
COPY scripts/ ./scripts/
RUN python -c "import joblib; b=joblib.load('artifacts/model.joblib'); assert 'cluster_pipeline' in b and 'anomaly_pipeline' in b" || python scripts/train_and_evaluate.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; p=os.getenv('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health')" || exit 1

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
