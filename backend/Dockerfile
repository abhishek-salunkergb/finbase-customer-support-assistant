FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ENVIRONMENT=production \
    QDRANT_MODE=local \
    PERSISTENT_STORAGE_DIR=/tmp/finbase_data \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/backend/requirements.txt

COPY backend/app /app/backend/app
COPY scripts/run_indexing.py /app/scripts/run_indexing.py
COPY data/processed/extracted_documents.json /app/data/processed/extracted_documents.json
COPY data/structured/policy_records.json /app/data/structured/policy_records.json
COPY data/structured/data_quality_issues.json /app/data/structured/data_quality_issues.json
COPY deploy/entrypoint.sh /app/entrypoint.sh

RUN chmod +x /app/entrypoint.sh \
    && mkdir -p /tmp/finbase_data /var/data /app/storage/qdrant

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=5 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
