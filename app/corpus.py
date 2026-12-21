"""Parse the corpus into versioned, page-anchored chunks."""

import hashlib
import json
import re
import tomllib
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

from app.config import ROOT

ACCESS_LEVELS = ("client", "staff")
# Bump when parsing/cleaning logic changes, so the corpus version changes with it.
PARSER_VERSION = "2"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    file: Path
    access: str
    url: str | None = None


@dataclass(frozen=True)
class Page:
    doc_id: str
    page: int  # 1-based page number (PDF) or section number (Markdown)
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    page: int
    access: str
    text: str
    corpus_version: str

    @property
    def evidence_id(self) -> str:
        """Page-level ID used in eval labels; stable across re-chunking."""
        return f"{self.doc_id}:{self.page}"


def load_manifest(path: Path) -> list[Document]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    docs = []
    for d in raw["documents"]:
        if d["access"] not in ACCESS_LEVELS:
            raise ValueError(f"{d['id']}: access must be one of {ACCESS_LEVELS}")
        docs.append(
            Document(
                id=d["id"],
                title=d["title"],
                file=ROOT / d["file"],
                access=d["access"],
                url=d.get("url"),
            )
        )
    return docs


# Running headers like "E-INVOICE GUIDELINE (VERSION 4.8)" followed by a page number.
_HEADER_RE = re.compile(r"^E-INVOICE[A-Z ]*GUIDELINE \(VERSION [\d.]+\)\s*\d*\s*$", re.I)
_PAGE_NUM_RE = re.compile(r"^\s*\d{1,3}\s*$")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    # NFKC turns U+2011 into U+2010, so map both hyphen variants after normalising.
    text = text.translate(str.maketrans({"‐": "-", "‑": "-", "–": "-",
                                         "‘": "'", "’": "'",
                                         "“": '"', "”": '"'}))
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not _HEADER_RE.match(ln) and not _PAGE_NUM_RE.match(ln)]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def parse_pdf(doc: Document) -> list[Page]:
    with pymupdf.open(doc.file) as pdf:
        return [Page(doc.id, i + 1, clean_text(p.get_text())) for i, p in enumerate(pdf)]


def parse_markdown(doc: Document) -> list[Page]:
    """Each '## ' section becomes one citable 'page'."""
    text = re.sub(r"<!--.*?-->", "", doc.file.read_text(encoding="utf-8"), flags=re.S)
    sections = re.split(r"^## ", text, flags=re.M)[1:]
    return [Page(doc.id, i + 1, clean_text(s)) for i, s in enumerate(sections)]


def parse_document(doc: Document) -> list[Page]:
    if doc.file.suffix.lower() == ".pdf":
        return parse_pdf(doc)
    if doc.file.suffix.lower() == ".md":
        return parse_markdown(doc)
    raise ValueError(f"Unsupported file type: {doc.file}")


def chunk_page(page: Page, chunk_words: int, overlap: int) -> list[str]:
    words = page.text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def corpus_version(docs: list[Document], chunk_words: int, overlap: int) -> str:
    """Hash of parser version, files and chunk params; a re-index can't silently shift results."""
    h = hashlib.sha256(f"{PARSER_VERSION}:{chunk_words}:{overlap}".encode())
    for doc in sorted(docs, key=lambda d: d.id):
        h.update(doc.id.encode())
        h.update(doc.access.encode())
        h.update(doc.file.read_bytes())
    return h.hexdigest()[:12]


def build_chunks(docs: list[Document], chunk_words: int, overlap: int) -> list[Chunk]:
    version = corpus_version(docs, chunk_words, overlap)
    chunks = []
    for doc in docs:
        for page in parse_document(doc):
            for n, text in enumerate(chunk_page(page, chunk_words, overlap)):
                chunks.append(
                    Chunk(
                        id=f"{doc.id}:{page.page}:{n}",
                        doc_id=doc.id,
                        title=doc.title,
                        page=page.page,
                        access=doc.access,
                        text=text,
                        corpus_version=version,
                    )
                )
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
