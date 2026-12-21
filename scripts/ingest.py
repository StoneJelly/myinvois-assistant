"""Parse + chunk the corpus into data/processed/. One command, reproducible."""

import json
import time
from collections import Counter

from app.config import settings
from app.corpus import build_chunks, load_manifest, save_chunks
from app.retrieval import build_vector_index


def main() -> None:
    start = time.perf_counter()
    docs = load_manifest(settings.corpus_manifest)
    missing = [d.file for d in docs if not d.file.exists()]
    if missing:
        raise SystemExit(f"Missing files (run `make download`): {missing}")

    chunks = build_chunks(docs, settings.chunk_words, settings.chunk_overlap)
    save_chunks(chunks, settings.chunks_path)
    parse_seconds = time.perf_counter() - start

    embed_start = time.perf_counter()
    build_vector_index(chunks, settings.chroma_dir, settings.embed_model)
    embed_seconds = time.perf_counter() - embed_start

    manifest = {
        "corpus_version": chunks[0].corpus_version,
        "chunk_words": settings.chunk_words,
        "chunk_overlap": settings.chunk_overlap,
        "documents": {d.id: {"title": d.title, "access": d.access} for d in docs},
        "chunks_per_doc": dict(Counter(c.doc_id for c in chunks)),
        "total_chunks": len(chunks),
        "embed_model": settings.embed_model,
        "parse_seconds": round(parse_seconds, 2),
        "embed_seconds": round(embed_seconds, 2),
    }
    settings.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
