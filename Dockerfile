FROM python:3.12-slim

# Run as an unprivileged user.
RUN useradd -m -u 1000 user
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/models \
    PATH=/app/.venv/bin:$PATH

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app ./app
COPY scripts ./scripts
COPY data/corpus.toml ./data/corpus.toml
COPY data/staff ./data/staff

# Build the index at image build time: fetch the public LHDN PDFs, chunk, embed.
# The embedding model is cached into the image, so start-up needs no downloads.
RUN python -m scripts.download && python -m scripts.ingest

RUN chown -R user:user /app
USER user

# Hosts like Render pass the port in $PORT; default to 7860 locally.
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port $PORT"]
