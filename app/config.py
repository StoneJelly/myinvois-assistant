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

    # Retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    retriever: str = "hybrid"
    top_k: int = 8
    rrf_k: int = 60
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_pool: int = 20

    # LLM: any OpenAI-compatible endpoint (Ollama locally, Gemini/Groq for the hosted demo).
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    # Correctness grader; empty = llm_model. qwen3:4b was tried and rejected as a judge:
    # it ran out of tokens while reasoning or failed correct answers (see README).
    judge_model: str = "qwen2.5:7b"
    # Judge endpoint; empty = same as the LLM's. Lets a hosted answer model be graded locally.
    judge_base_url: str = ""
    judge_api_key: str = ""
    # Retries with backoff on 429/5xx (free tiers rate-limit by requests per minute).
    llm_max_retries: int = 6
    # Includes hidden reasoning tokens for thinking models such as qwen3.
    llm_max_tokens: int = 1500
    # USD per 1M tokens, for cost reporting. Local models are 0; set these for paid/free-tier APIs.
    llm_input_price: float = 0.0
    llm_output_price: float = 0.0

    # API keys decide the caller's role server-side; the client never sends its own role.
    # Defaults are for local dev only; override in .env / host secrets.
    client_api_key: str = "dev-client-key"
    staff_api_key: str = "dev-staff-key"

    # Public demo page: lets visitors pick a role (clearly labelled), rate-limited per IP
    # and globally so a free LLM quota can't be drained. Off unless DEMO_MODE=true.
    demo_mode: bool = False
    demo_per_minute: int = 6
    demo_per_day: int = 40
    demo_global_per_day: int = 400

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def manifest_path(self) -> Path:
        return self.processed_dir / "manifest.json"

    @property
    def chroma_dir(self) -> Path:
        return self.processed_dir / "chroma"


settings = Settings()
