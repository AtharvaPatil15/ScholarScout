#embed_chunks_to_pinecone.py
"""


Usage:
  # set your Pinecone API key in env (recommended)
  $env:PINECONE_API_KEY="your api key"

  python embed_chunks_to_pinecone.py \
      --csv scraped_data/arxiv_papers_cleaned.csv \
      --index your pinecone embedding index \
      --batch 50 \
      --chunk_size 1500 \
      --overlap 300


Notes:
- Uses local embeddings (sentence-transformers all-MiniLM-L6-v2) => no OpenAI/Gemini required.
- Make sure `pip install sentence-transformers pinecone tqdm pandas` is run in your venv.
"""

import os
import json
import math
import argparse
from typing import List, Dict, Any, Tuple
import pandas as pd
from tqdm import tqdm
import logging

from config import (
    EMBED_MODEL,
    EMBED_DIM,
    DEFAULT_BATCH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    ID_OUTFILE,
)

# embedding
from sentence_transformers import SentenceTransformer

# attempt robust pinecone imports (support multiple client versions)
PC_CLIENT_MODE = None
try:
    # try modern import first
    from pinecone import Pinecone, ServerlessSpec  # modern
    PC_CLIENT_MODE = "modern"
except Exception:
    try:
        import pinecone  # legacy style or v7 with different API
        PC_CLIENT_MODE = "legacy"
    except Exception:
        raise SystemExit("pinecone client not installed. Install with: pip install pinecone-client OR pip install pinecone")

# basic logger for script hygiene
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Split text into overlapping chunks (character-based)."""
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

# ---------------- Pinecone abstraction ----------------
class PineconeAdapter:
    def __init__(self, api_key: str, index_name: str, dimension: int) -> None:
        self.api_key = api_key
        self.index_name = index_name
        self.dimension = dimension
        self._pc = None
        self._index = None
        self._init_client()

    def _init_client(self):
        # type: () -> None
        if PC_CLIENT_MODE == "modern":
            # modern usage (Pinecone class)
            from pinecone import Pinecone, ServerlessSpec
            self._pc = Pinecone(api_key=self.api_key)
            # check list
            try:
                idx_list = self._pc.list_indexes()
                # modern list_indexes might return list of dicts or object. try to normalize
                names = []
                for x in idx_list:
                    if isinstance(x, dict) and "name" in x:
                        names.append(x["name"])
                    elif isinstance(x, str):
                        names.append(x)
                exists = self.index_name in names
            except Exception:
                # fallback: try call and assume exists = False
                exists = False

            if not exists:
                try:
                    self._pc.create_index(
                        name=self.index_name,
                        dimension=self.dimension,
                        metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="your pinecone environment/region") #your pinecone environment/region
                    )
                    logging.info("✅ Created index '%s' (modern client).", self.index_name)
                except Exception as e:
                    logging.warning("Warning: Could not create index automatically (modern): %s", e)

            self._index = self._pc.Index(self.index_name)

        else:
            # legacy pinecone import
            import pinecone
            # legacy expects pinecone.init(...) or similar
            try:
                pinecone.init(api_key=self.api_key)
            except Exception:
                # some versions don't require init, try continue
                pass
            # create index if not exists
            try:
                existing = pinecone.list_indexes()
                if self.index_name not in existing:
                    pinecone.create_index(name=self.index_name, dimension=self.dimension, metric="cosine")
                    logging.info("✅ Created index '%s' (legacy client).", self.index_name)
            except Exception as e:
                logging.warning("Warning: could not ensure index existence (legacy): %s", e)
            self._index = pinecone.Index(self.index_name)

    def upsert(self, vectors: List[Dict[str, Any]]) -> None:
        """
        Accepts list of dicts of form {"id": id, "values": [floats], "metadata": {...}}
        Adapts to client version.
        """
        if PC_CLIENT_MODE == "modern":
            # modern expects index.upsert(vectors=list_of_dicts)
            try:
                self._index.upsert(vectors=vectors)
            except Exception as e:
                # fallback: convert to tuples
                tuples = [(v["id"], v["values"], v.get("metadata")) for v in vectors]
                self._index.upsert(vectors=tuples)
        else:
            # legacy expects tuples list
            tuples = [(v["id"], v["values"], v.get("metadata")) for v in vectors]
            self._index.upsert(vectors=tuples)

# ---------------- main pipeline ----------------
def main(args: argparse.Namespace) -> None:
    csv_path = args.csv
    index_name = args.index
    batch_size = args.batch
    chunk_size = args.chunk_size
    overlap = args.overlap
    api_key = args.pinecone_key or os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise SystemExit("Provide Pinecone API key via --pinecone-key or PINECONE_API_KEY env var.")

    logging.info("Loading cleaned CSV: %s", csv_path)
    df = pd.read_csv(csv_path, on_bad_lines="skip")
    logging.info("Loaded %d rows.", len(df))

    # initialize embed model
    logging.info("Loading embedding model: %s", EMBED_MODEL)
    embed_model = SentenceTransformer(EMBED_MODEL)

    # prepare adapter
    logging.info("Initializing Pinecone client (mode: %s)", PC_CLIENT_MODE)
    pca = PineconeAdapter(api_key=api_key, index_name=index_name, dimension=EMBED_DIM)

    next_id_list = []
    total_chunks = 0

    # We'll collect vectors per batch
    batch_vectors = []

    # iterate rows
    for idx, row in tqdm(df.reset_index().iterrows(), total=len(df), desc="Rows"):
        orig_index = int(row.get("original_row_index", row["index"])) if "original_row_index" in row or "index" in row else int(idx)
        title = str(row.get("title", "") or "")
        url = str(row.get("url", "") or "")
        raw_text = get_text_from_row(row)
        if not raw_text or not raw_text.strip():
            continue

        # chunk
        chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
        total_chunks += len(chunks)

        # Embed chunks in small batches for memory
        # We'll process chunk-by-chunk but group for embedding to be efficient
        CHUNK_EMBED_BATCH = 64
        for i in range(0, len(chunks), CHUNK_EMBED_BATCH):
            sub = chunks[i:i+CHUNK_EMBED_BATCH]
            embeddings = embed_model.encode(sub, show_progress_bar=False)
            # ensure list of lists
            try:
                emb_list = [e.tolist() for e in embeddings]
            except Exception:
                # embeddings might already be list-like
                emb_list = [list(map(float, e)) for e in embeddings]

            for j, emb in enumerate(emb_list):
                chunk_index = i + j
                chunk_text_val = sub[j]
                # metadata: keep text but cap length (to avoid huge payloads). If you want full text, consider storing externally.
                MAX_META_TEXT = 3000
                meta_text = chunk_text_val if len(chunk_text_val) <= MAX_META_TEXT else chunk_text_val[:MAX_META_TEXT] + "..."
                metadata = {
                    "title": title,
                    "url": url,
                    "original_row_index": int(orig_index),
                    "chunk_index": int(chunk_index),
                    "text_word_count": len(chunk_text_val.split()),
                    "text_char_count": len(chunk_text_val),
                    "text": meta_text
                }
                vec_id = f"{orig_index}_chunk_{chunk_index}"
                # prepare vector dict
                vdict = {"id": vec_id, "values": emb, "metadata": metadata}
                batch_vectors.append(vdict)
                next_id_list.append(vec_id)

                # if batch full -> upsert
                if len(batch_vectors) >= batch_size:
                    logging.info("Uploading batch of %d vectors...", len(batch_vectors))
                    pca.upsert(batch_vectors)
                    batch_vectors = []

    # upload remaining
    if batch_vectors:
        logging.info("Uploading final batch of %d vectors...", len(batch_vectors))
        pca.upsert(batch_vectors)
        batch_vectors = []

    # save ids
    logging.info("Done. Total chunks created: %d. Saving %d vector ids to %s", total_chunks, len(next_id_list), ID_OUTFILE)
    with open(ID_OUTFILE, "w", encoding="utf-8") as f:
        json.dump(next_id_list, f, indent=2)
    logging.info("✅ All done. Verify in Pinecone console or run an inspect script.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Chunk, embed locally, and upsert to Pinecone")
    p.add_argument("--csv", "-c", default="scraped_data/arxiv_papers_cleaned.csv", help="Path to cleaned CSV")
    p.add_argument("--index", "-i", default="your pinecone embedding index", help="Pinecone index name to create/use")
    p.add_argument("--pinecone-key", "-k", default=None, help="Pinecone API key (or set env PINECONE_API_KEY)")
    p.add_argument("--batch", "-b", type=int, default=DEFAULT_BATCH, help="Upsert batch size (vectors per request)")
    p.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in characters")
    p.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="Chunk overlap in characters")
    args = p.parse_args()
    main(args)
