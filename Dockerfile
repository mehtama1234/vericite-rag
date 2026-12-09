FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VERICITE_DB_PATH=/app/data/vericite.sqlite \
    VERICITE_CORPUS_DIR=/app/corpus

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY corpus ./corpus

RUN uv pip install --system --no-cache . \
    && mkdir -p /app/data \
    && vericite-rag index --corpus /app/corpus --db /app/data/vericite.sqlite

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["vericite-rag", "serve", "--corpus", "/app/corpus", "--db", "/app/data/vericite.sqlite", "--host", "0.0.0.0", "--port", "8000"]
