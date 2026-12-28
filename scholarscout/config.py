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
    chat_gpu_layers: int | None
    embed_gpu_layers: int | None
    gguf_path: str
    vector_store: str
    min_score: float
    top_k: int


def load() -> Settings:
    if load_dotenv:
        load_dotenv(ROOT / ".env")

    def env(name: str, default: str = "") -> str:
        return os.environ.get(name, "").strip() or default

    def optional_int(name: str) -> int | None:
        return int(env(name)) if env(name) else None

    data_dir = Path(env("DATA_DIR", str(ROOT / "data")))
    return Settings(
        data_dir=data_dir,
        csv_path=Path(env("PAPERS_CSV", str(ROOT / "scraped_data" / "arxiv_papers.csv"))),
        ollama_url=env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        chat_model=env("OLLAMA_MODEL", "qwen3.5:9b"),
        embed_model=env("EMBED_MODEL", "qwen3-embedding:0.6b"),
        chat_gpu_layers=optional_int("CHAT_GPU_LAYERS"),
        embed_gpu_layers=optional_int("EMBED_GPU_LAYERS"),
        gguf_path=env("LLM_MODEL_PATH"),
        vector_store=env("VECTOR_STORE", "local"),
        min_score=float(env("MIN_SCORE", "0.65")),
        top_k=int(env("TOP_K", "6")),
    )
