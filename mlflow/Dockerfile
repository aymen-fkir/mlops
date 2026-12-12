# syntax=docker/dockerfile:1

# --- Stage 1: Builder ---
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

RUN uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python "mlflow>=3.18.0"


# --- Stage 2: Runtime ---
FROM python:3.13-slim AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /mlflow

RUN groupadd --system mlflowgroup && \
    useradd --system --gid mlflowgroup --create-home mlflowuser && \
    mkdir -p /mlflow/artifacts && \
    chown -R mlflowuser:mlflowgroup /mlflow

COPY --from=builder --chown=mlflowuser:mlflowgroup /app/.venv /app/.venv

USER mlflowuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health').read()"

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts", "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:*,mlflow"]
