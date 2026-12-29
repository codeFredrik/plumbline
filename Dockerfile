# Stage 1: Build lean serving Python environment with uv (zero Torch/Evidently/Prefect/MLflow)
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.0 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

RUN uv venv /app/.venv \
    && uv export --frozen --only-group serving --no-hashes --no-emit-project > /tmp/requirements-serving.txt \
    && uv pip install --python /app/.venv/bin/python --no-cache-dir -r /tmp/requirements-serving.txt \
    && uv pip install --python /app/.venv/bin/python --no-cache-dir --no-deps .

# Stage 2: Minimal runtime image for Render Free ($0/mo, 512 MB RAM) & Hugging Face Spaces
FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user

WORKDIR /app

COPY --from=builder --chown=user:user /app/.venv /app/.venv
COPY --chown=user:user src/ /app/src/
COPY --chown=user:user configs/ /app/configs/
COPY --chown=user:user reports/ /app/reports/
COPY --chown=user:user artifacts/serving/ /app/artifacts/serving/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860

USER user

EXPOSE 7860

CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn aquifer_ops.serving.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
