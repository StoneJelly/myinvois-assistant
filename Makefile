.PHONY: setup download ingest eval test lint

setup:
	uv sync

download:
	uv run python -m scripts.download

ingest: download
	uv run python -m scripts.ingest

eval:
	uv run python -m scripts.eval --split dev

test:
	uv run pytest -q

lint:
	uv run ruff check .
