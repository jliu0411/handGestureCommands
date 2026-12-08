FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/requirements.txt
COPY ml/requirements.txt ml/requirements.txt
RUN python -m pip install --no-cache-dir -r backend/requirements.txt

COPY backend/app/ backend/app/
COPY ml/ ml/
COPY gesture_config.json ./
COPY artifacts/models/random_forest.joblib artifacts/models/random_forest.joblib
COPY artifacts/metrics/validation/model_metrics.json artifacts/metrics/validation/model_metrics.json
COPY artifacts/metrics/test/model_metrics.json artifacts/metrics/test/model_metrics.json

EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
