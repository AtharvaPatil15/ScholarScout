"""Settings, read from the environment or a local .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # optional: without it only real environment variables are read
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    csv_path: Path
    ollama_url: str
    chat_model: str
    embed_model: str
    gguf_path: str
    vector_store: str
    min_score: float
    top_k: int


def load() -> Settings:
    if load_dotenv:
        load_dotenv(ROOT / ".env")

    def env(name: str, default: str = "") -> str:
        return os.environ.get(name, "").strip() or default

    data_dir = Path(env("DATA_DIR", str(ROOT / "data")))
    return Settings(
        data_dir=data_dir,
        csv_path=Path(env("PAPERS_CSV", str(ROOT / "scraped_data" / "arxiv_papers.csv"))),
        ollama_url=env("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
        chat_model=env("OLLAMA_MODEL", "qwen3:8b"),
        embed_model=env("EMBED_MODEL", "nomic-embed-text"),
        gguf_path=env("LLM_MODEL_PATH"),
        vector_store=env("VECTOR_STORE", "local"),
        min_score=float(env("MIN_SCORE", "0.63")),
        top_k=int(env("TOP_K", "6")),
    )
