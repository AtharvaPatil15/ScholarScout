"""
Chunk the cleaned CSV, embed it locally and upsert the vectors to Pinecone.

    python embed_chunks_to_pinecone.py --csv scraped_data/arxiv_papers_cleaned.csv
"""

import argparse
import json
import os
from typing import List

import pandas as pd
from tqdm import tqdm

import config

DEFAULT_BATCH = 50           # vectors per upsert request
DEFAULT_CHUNK_SIZE = 1500    # characters per chunk
DEFAULT_OVERLAP = 300        # characters shared by neighbouring chunks
MAX_META_TEXT = 3000         # cap on the text stored with each vector
ID_OUTFILE = "vector_ids.json"

def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Split text into overlapping chunks (character-based)."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")
    if not text:
        return []
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks

def get_text_from_row(row: pd.Series) -> str:
    """Prefer 'text' column (cleaned text). If not present use title + abstract."""
    if "text" in row and pd.notna(row["text"]) and str(row["text"]).strip():
        return str(row["text"])
    title = str(row.get("title", "") or "")
    abstract = str(row.get("abstract", "") or "")
    combined = (title + "\n\n" + abstract).strip()
    return combined

def open_index(api_key: str, index_name: str):
    """Return the Pinecone index, creating it first if it does not exist."""
    from pinecone import Pinecone, ServerlessSpec

    client = Pinecone(api_key=api_key)
    if not client.has_index(index_name):
        client.create_index(
            name=index_name,
            dimension=config.EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.environ.get("PINECONE_CLOUD", "aws"),
                region=os.environ.get("PINECONE_REGION", "us-east-1"),
            ),
        )
    return client.Index(index_name)


def row_vectors(row: pd.Series, fallback_id: int, embed_model, chunk_size: int, overlap: int):
    """One paper as a list of Pinecone vectors, one per chunk."""
    chunks = chunk_text(get_text_from_row(row), chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []
    paper_id = int(row.get("original_row_index", fallback_id))
    embeddings = embed_model.encode(chunks, batch_size=64, show_progress_bar=False)
    return [
        {
            "id": f"{paper_id}_chunk_{number}",
            "values": [float(value) for value in embedding],
            "metadata": {
                "title": str(row.get("title", "") or ""),
                "url": str(row.get("url", "") or ""),
                "original_row_index": paper_id,
                "chunk_index": number,
                "text": chunk[:MAX_META_TEXT],
            },
        }
        for number, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
    ]


def main(args):
    from sentence_transformers import SentenceTransformer

    api_key = args.pinecone_key or config.required("PINECONE_API_KEY")
    index_name = args.index or config.required("PINECONE_INDEX")

    df = pd.read_csv(args.csv, on_bad_lines="skip")
    print(f"Loaded {len(df)} rows from {args.csv}")

    embed_model = SentenceTransformer(config.EMBEDDING_MODEL)
    index = open_index(api_key, index_name)

    pending, ids = [], []
    for position, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Papers")):
        vectors = row_vectors(row, position, embed_model, args.chunk_size, args.overlap)
        pending.extend(vectors)
        ids.extend(vector["id"] for vector in vectors)
        while len(pending) >= args.batch:
            index.upsert(vectors=pending[: args.batch])
            pending = pending[args.batch :]
    if pending:
        index.upsert(vectors=pending)

    with open(ID_OUTFILE, "w", encoding="utf-8") as handle:
        json.dump(ids, handle)
    print(f"Done: {len(ids)} vectors written to '{index_name}'. Ids saved to {ID_OUTFILE}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Chunk, embed locally, and upsert to Pinecone")
    p.add_argument("--csv", "-c", default="scraped_data/arxiv_papers_cleaned.csv", help="cleaned CSV")
    p.add_argument("--index", "-i", default=None, help="Pinecone index (default: PINECONE_INDEX)")
    p.add_argument("--pinecone-key", "-k", default=None, help="default: PINECONE_API_KEY")
    p.add_argument("--batch", "-b", type=int, default=DEFAULT_BATCH, help="vectors per request")
    p.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE, help="characters per chunk")
    p.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="characters of overlap")
    main(p.parse_args())
