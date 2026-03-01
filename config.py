import os
from typing import List

# --- arXiv scraper ---
OUTPUT_FOLDER = os.environ.get("OUTPUT_FOLDER", "scraped_data")
OUTPUT_CSV_FILE = os.environ.get("OUTPUT_CSV_FILE", "arxiv_papers.csv")
MAX_PAPERS = int(os.environ.get("MAX_PAPERS", "20000"))
PAGE_SIZE = int(os.environ.get("PAGE_SIZE", "25"))
SEARCH_QUERY = os.environ.get("SEARCH_QUERY", "cat:cs.LG+OR+cat:cs.CR+OR+blockchain+OR+deep+learning")
RETRY_LIMIT = int(os.environ.get("RETRY_LIMIT", "3"))
DELAY_SECONDS = int(os.environ.get("DELAY_SECONDS", "2"))

# --- embedding / Pinecone ---
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "384"))
DEFAULT_BATCH = int(os.environ.get("DEFAULT_BATCH", "50"))
DEFAULT_CHUNK_SIZE = int(os.environ.get("DEFAULT_CHUNK_SIZE", "1500"))
DEFAULT_OVERLAP = int(os.environ.get("DEFAULT_OVERLAP", "300"))
ID_OUTFILE = os.environ.get("ID_OUTFILE", "vector_ids.json")

# --- local RAG / LLM ---
OPTIONAL_HARDCODED_KEY = os.environ.get("OPTIONAL_HARDCODED_KEY")  # local testing only
PINECONE_INDEX = os.environ.get("PINECONE_INDEX", "your pinecone index")
# EMBEDDING_MODEL can default to EMBED_MODEL above
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", EMBED_MODEL)
LOCAL_MODEL_PATH = os.environ.get("LOCAL_MODEL_PATH", "your llm path")

N_CTX = int(os.environ.get("LOCAL_LLM_CTX", "4096"))
N_THREADS = int(os.environ.get("LOCAL_LLM_THREADS", "6"))
N_GPU_LAYERS = int(os.environ.get("LOCAL_LLM_GPU_LAYERS", "0"))
MAX_TOKENS = int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "512"))
TEMPERATURE = float(os.environ.get("LOCAL_LLM_TEMPERATURE", "0.7"))
STOP_TOKENS: List[str] = ["User:", "Question:", "\n\nQuestion:"]
