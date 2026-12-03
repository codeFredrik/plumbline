# Stage 1: Build CPU-only Python environment with uv
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.0 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache-dir \
       --index-url https://download.pytorch.org/whl/cpu torch \
    && uv export --frozen --no-dev --no-hashes --no-emit-project \
       | grep -v -E '^(torch|nvidia-|triton)' > /tmp/requirements.txt \
    && uv pip install --python /app/.venv/bin/python --no-cache-dir -r /tmp/requirements.txt \
    && uv pip install --python /app/.venv/bin/python --no-cache-dir --no-deps .

# Stage 2: Minimal runtime image for Hugging Face Spaces (non-root user 1000, port 7860)
FROM python:3.12-slim AS runtime

RUN useradd -m -u 1000 user

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --chown=user:user src/ /app/src/
COPY --chown=user:user configs/ /app/configs/
COPY --chown=user:user reports/ /app/reports/
COPY --chown=user:user artifacts/serving/ /app/artifacts/serving/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

USER user

EXPOSE 7860

CMD ["uvicorn", "aquifer_ops.serving.api:app", "--host", "0.0.0.0", "--port", "7860"]
