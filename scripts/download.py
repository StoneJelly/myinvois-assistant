"""Fetch the public corpus PDFs listed in data/corpus.toml."""

import urllib.request

from app.config import settings
from app.corpus import load_manifest


def main() -> None:
    for doc in load_manifest(settings.corpus_manifest):
        if not doc.url:
            continue
        if doc.file.exists():
            print(f"skip  {doc.id} (already downloaded)")
            continue
        doc.file.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(doc.url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            doc.file.write_bytes(resp.read())
        print(f"fetch {doc.id} -> {doc.file.name}")


if __name__ == "__main__":
    main()
