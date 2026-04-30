FROM python:3.11-slim

WORKDIR /app

# Install system deps for sentence-transformers / chromadb
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy only dependency files first (for layer caching)
COPY uv.lock pyproject.toml ./
RUN pip install uv && uv pip install --system -e .

# Pre-download embedding model into a cache dir
ENV HF_HOME=/app/.hf_cache
ENV SENTENCE_TRANSFORMERS_HOME=/app/.hf_cache
RUN python -c " \
    from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('BAAI/bge-large-zh-v1.5'); \
    SentenceTransformer('BAAI/bge-reranker-base')"

COPY . .

# Chroma persistence dir
RUN mkdir -p /app/data/chroma_db

EXPOSE 8000

# Default: run API server
CMD ["uvicorn", "edurag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
