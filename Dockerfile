# Multi-stage production Dockerfile for End-to-End Advanced RAG with LLMOps
FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv from the official Astral image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Environment settings (Default to HF Spaces port 7860, overrideable via $PORT)
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=7860

# Install Python dependencies first for optimal Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Pre-download and cache FastEmbed model weights into the container image
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5')"

# Copy application source code and web assets
COPY multi_doc_chat ./multi_doc_chat
COPY static ./static
COPY templates ./templates
COPY main.py ./
COPY data/agentic_ai.txt data/NIPS-2017-attention-is-all-you-need-Paper.pdf ./data/

# Ensure runtime directories exist with full write permissions for non-root users (including HF UID 1000)
RUN mkdir -p /app/data /app/logs && chmod -R 777 /app/data /app/logs /tmp

# Expose service ports (7860 for Hugging Face Spaces, 8000 for local docker)
EXPOSE 7860
EXPOSE 8000

# Container healthcheck using dynamic $PORT
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:${PORT:-7860}/healthz || exit 1

# Start Uvicorn application server honoring $PORT
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
