from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    corpus_manifest: Path = ROOT / "data" / "corpus.toml"
    processed_dir: Path = ROOT / "data" / "processed"

    # Chunking: word windows inside a single page, so every chunk maps to one citable page.
    chunk_words: int = 220
    chunk_overlap: int = 40

    top_k: int = 5

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def manifest_path(self) -> Path:
        return self.processed_dir / "manifest.json"


settings = Settings()
