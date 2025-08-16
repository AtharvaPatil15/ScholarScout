
#rag_local_qa.py
"""
Local RAG with Pinecone + local LLM (llama.cpp) and STREAMING support.

Exposes:
    initialize_once() -> "OK" | "ERROR:..."
    answer_question(question, history=None) -> str
    stream_answer(question, history=None) -> generator[str]
"""
import os
import json
import traceback
from typing import List, Dict, Any, Optional, Generator
import threading

# ===== CONFIG =====
OPTIONAL_HARDCODED_KEY = None  # for local testing only
PINECONE_INDEX = "your pinecone index"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Path to your local model (Q4_K_M recommended for your specs)
LOCAL_MODEL_PATH = "your llm path"

# llama.cpp defaults (tune if needed)
N_CTX = int(os.environ.get("LOCAL_LLM_CTX", "4096"))
N_THREADS = int(os.environ.get("LOCAL_LLM_THREADS", "6"))
N_GPU_LAYERS = int(os.environ.get("LOCAL_LLM_GPU_LAYERS", "0"))  # set 0 if no GPU offload
MAX_TOKENS = int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "512"))
TEMPERATURE = float(os.environ.get("LOCAL_LLM_TEMPERATURE", "0.7"))
STOP_TOKENS = ["User:", "Question:", "\n\nQuestion:"]

# ===== Internal state =====
_models_initialized = False
_init_lock = threading.Lock()
_embed_model = None
_index = None
_pc = None
_local_llm = None


def _init_pinecone(api_key: str):
    """
    Initialize pinecone and return an Index object.
    Handles two common SDK styles:
      - modern: import pinecone; pinecone.init(...); pinecone.Index(name)
      - older: from pinecone import Pinecone; Pinecone(api_key=...).Index(name)
    """
    try:
        import pinecone
        pinecone.init(api_key=api_key)
        return pinecone.Index(PINECONE_INDEX)
    except Exception:
        try:
            # fallback to alternate API
            from pinecone import Pinecone
            pc = Pinecone(api_key=api_key)
            return pc.Index(PINECONE_INDEX)
        except Exception as e:
            raise RuntimeError(f"Pinecone initialization failed: {e}")


def init_models_and_index():
    """Lazy initialize embedding model, Pinecone index, and local LLM."""
    global _models_initialized, _embed_model, _index, _pc, _local_llm

    # double-checked locking to be thread-safe during cold start
    if _models_initialized:
        return
    with _init_lock:
        if _models_initialized:
            return

        try:
            from sentence_transformers import SentenceTransformer
            # llama_cpp import deferred
            from llama_cpp import Llama
        except Exception as e:
            raise RuntimeError(f"Required library import failed: {e}")

        # --- Pinecone ---
        pine_key = OPTIONAL_HARDCODED_KEY or os.environ.get("PINECONE_API_KEY")
        if not pine_key:
            raise RuntimeError("PINECONE_API_KEY not set (and no OPTIONAL_HARDCODED_KEY provided).")

        # Initialize and obtain Index
        _index = _init_pinecone(pine_key)

        # --- Embeddings ---
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)

        # --- Local LLM ---
        if not os.path.exists(LOCAL_MODEL_PATH):
            raise RuntimeError(f"Local model not found at: {LOCAL_MODEL_PATH}")

        _local_llm = Llama(
            model_path=LOCAL_MODEL_PATH,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=N_GPU_LAYERS
        )

        _models_initialized = True


def initialize_once() -> str:
    try:
        init_models_and_index()
        return "OK"
    except Exception as e:
        tb = traceback.format_exc()
        return f"ERROR: {e}\n{tb}"


def _retrieve_context(query: str, top_k=6) -> str:
    if not _models_initialized:
        init_models_and_index()
    # sentence-transformers returns numpy arrays -> convert to list
    qvec = _embed_model.encode(query)
    try:
        qvec = qvec.tolist()
    except Exception:
        # already list-like
        pass

    # Query index
    resp = _index.query(vector=qvec, top_k=top_k, include_metadata=True)
    matches = getattr(resp, "matches", None) or resp.get("matches", [])
    contexts = []
    for m in matches:
        meta = {}
        if hasattr(m, "metadata"):
            meta = m.metadata
        elif isinstance(m, dict):
            meta = m.get("metadata", {})
        else:
            try:
                meta = dict(m)
            except Exception:
                meta = {}

        if not meta:
            continue
        txt = meta.get("text") or (meta.get("title", "") + "\n\n" + meta.get("abstract", ""))
        if txt:
            contexts.append(txt)
    return "\n\n".join(contexts)


def _build_prompt(question: str, context: str) -> str:
    return (
        "You are a helpful AI assistant. Use ONLY the provided context to answer clearly and concisely.\n"
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )


def answer_question(question: str, history: Optional[List[Dict[str, Any]]] = None) -> str:
    """Non-streaming call (used as a fallback)"""
    try:
        if not _models_initialized:
            init_models_and_index()
    except Exception as e:
        return f"[ERROR] Initialization failed: {e}\n\nTraceback:\n{traceback.format_exc()}"

    qtext = question
    if history:
        history_text = "\n".join(f"{h['role']}: {h['content']}" for h in history[-5:])
        qtext = f"{history_text}\nuser: {question}"

    context = _retrieve_context(qtext, top_k=6)
    if not context.strip():
        return "I couldn't find relevant context for your question."

    prompt = _build_prompt(question, context)

    try:
        out = _local_llm(
            prompt,
            max_tokens=MAX_TOKENS,
            stop=STOP_TOKENS,
            temperature=TEMPERATURE
        )
        # llama_cpp returns a dict with choices
        text = out.get("choices", [{}])[0].get("text", "") if isinstance(out, dict) else str(out)
        return text.strip()
    except Exception as e:
        return f"[ERROR] Local model inference failed: {e}\n\nTraceback:\n{traceback.format_exc()}"


def stream_answer(question: str, history: Optional[List[Dict[str, Any]]] = None) -> Generator[str, None, None]:
    """
    Streaming generator: yields small text deltas as they arrive from the local LLM.
    Designed for Discord 'edit message as we go' updates.
    """
    try:
        if not _models_initialized:
            init_models_and_index()
    except Exception as e:
        yield f"[ERROR] Initialization failed: {e}\n\nTraceback:\n{traceback.format_exc()}"
        return

    qtext = question
    if history:
        history_text = "\n".join(f"{h['role']}: {h['content']}" for h in history[-5:])
        qtext = f"{history_text}\nuser: {question}"

    context = _retrieve_context(qtext, top_k=6)
    if not context.strip():
        yield "I couldn't find relevant context for your question."
        return

    prompt = _build_prompt(question, context)

    try:
        # llama-cpp returns an iterator of chunks when stream=True
        for chunk in _local_llm(
            prompt,
            max_tokens=MAX_TOKENS,
            stop=STOP_TOKENS,
            temperature=TEMPERATURE,
            stream=True
        ):
            # chunk like: {"choices":[{"text":"..."}], ...}
            text = ""
            try:
                # chunk may be dict or JSON-like; attempt to extract text
                if isinstance(chunk, dict):
                    choices = chunk.get("choices", [])
                    if choices and isinstance(choices, list):
                        text = choices[0].get("text", "") or ""
                else:
                    # fallback: convert to string
                    text = str(chunk)
            except Exception:
                text = ""
            if text:
                yield text
    except Exception as e:
        yield f"\n[ERROR] Streaming inference failed: {e}\n\nTraceback:\n{traceback.format_exc()}"


# CLI quick test
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--question", help="Question text")
    p.add_argument("--stream", action="store_true", help="Stream to stdout")
    args = p.parse_args()

    if not args.question:
        print(json.dumps({"answer": "No question provided."}, ensure_ascii=False))
    else:
        if args.stream:
            for delta in stream_answer(args.question):
                print(delta, end="", flush=True)
            print()
        else:
            print(json.dumps({"answer": answer_question(args.question)}, ensure_ascii=False))
