# Stage 1: Install lightweight runtime dependencies (no torch/CUDA/mlflow/pytest)
FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --user --no-cache-dir -r requirements-runtime.txt

# Stage 2: DVC artifact stage (BuildKit secrets recommended for S3 credentials)
FROM python:3.12-slim AS dvc

WORKDIR /app
ARG ENABLE_DVC_PULL=false
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "dvc[s3]>=3.40"

COPY . .
RUN if [ "$ENABLE_DVC_PULL" = "true" ] && [ -s ".dvc/config" ]; then \
        dvc pull -R; \
    else \
        echo "DVC pull skipped (using local versioned artifacts)"; \
    fi

# Stage 3: Minimal non-root runtime image
FROM python:3.12-slim AS final

RUN groupadd --gid 1001 appuser && useradd --uid 1001 --gid 1001 --create-home appuser
WORKDIR /app

COPY --from=builder /root/.local /home/appuser/.local
COPY --from=dvc --chown=appuser:appuser /app/models ./models
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser monitoring/reports/ ./monitoring/reports/

ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    AB_V2_TRAFFIC_WEIGHT=0.2

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
