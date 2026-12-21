.PHONY: setup download ingest eval eval-answers serve test lint

setup:
	uv sync

download:
	uv run python -m scripts.download

ingest: download
	uv run python -m scripts.ingest

eval:
	uv run python -m scripts.eval --split dev --retriever bm25
	uv run python -m scripts.eval --split dev --retriever dense
	uv run python -m scripts.eval --split dev --retriever hybrid

# Needs an LLM endpoint (Ollama running locally by default).
eval-answers:
	uv run python -m scripts.eval_answers --split dev

serve:
	uv run uvicorn app.main:app --reload --port 8000

test:
	uv run pytest -q

lint:
	uv run ruff check .
