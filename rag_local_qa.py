"""
Retrieval-augmented answers: vector search over papers plus a local language model.

    python rag_local_qa.py --question "What is federated learning?" [--stream]
"""

import argparse
import logging
import os
import threading
from typing import Any, Iterator

import config

logger = logging.getLogger(__name__)

TOP_K = 6
STOP_TOKENS = ["User:", "Question:", "\n\nQuestion:"]
NO_CONTEXT = "I couldn't find anything about that in the indexed papers."

_lock = threading.Lock()
_models: tuple[Any, Any, Any] | None = None  # (embedder, index, llm)


def _open_index(embedder: Any) -> Any:
    """A local CSV of papers if LOCAL_PAPERS_CSV is set, otherwise the Pinecone index."""
    path = os.environ.get("LOCAL_PAPERS_CSV", "").strip()
    if path:
        from local_backend import LocalIndex

        return LocalIndex.from_csv(path, embedder)

    from pinecone import Pinecone

    client = Pinecone(api_key=config.required("PINECONE_API_KEY"))
    return client.Index(config.required("PINECONE_INDEX"))


def _open_llm() -> Any:
    """An Ollama model if OLLAMA_MODEL is set, otherwise the llama.cpp model file."""
    model = os.environ.get("OLLAMA_MODEL", "").strip()
    if model:
        from local_backend import OllamaLLM

        return OllamaLLM(model, os.environ.get("OLLAMA_URL", "http://localhost:11434"))

    from llama_cpp import Llama

    model_path = config.required("LLM_MODEL_PATH")
    if not os.path.exists(model_path):
        raise RuntimeError(f"No model file at LLM_MODEL_PATH: {model_path}")
    return Llama(
        model_path=model_path,
        n_ctx=int(os.environ.get("LOCAL_LLM_CTX", "4096")),
        n_threads=int(os.environ.get("LOCAL_LLM_THREADS", "6")),
        n_gpu_layers=int(os.environ.get("LOCAL_LLM_GPU_LAYERS", "0")),
        verbose=False,
    )


def load_models() -> tuple[Any, Any, Any]:
    """Load the embedder, the Pinecone index and the LLM once, on first use."""
    global _models
    with _lock:
        if _models is None:
            from sentence_transformers import SentenceTransformer

            embedder = SentenceTransformer(config.EMBEDDING_MODEL)
            _models = (embedder, _open_index(embedder), _open_llm())
    return _models


def retrieve(question: str, top_k: int = TOP_K) -> tuple[str, list[tuple[str, str]]]:
    """Return the context text and the (title, url) of each paper it came from."""
    embedder, index, _ = load_models()
    response = index.query(
        vector=embedder.encode(question).tolist(), top_k=top_k, include_metadata=True
    )
    texts: list[str] = []
    sources: dict[str, str] = {}
    for match in response.matches:
        meta = match.metadata or {}
        if not meta.get("text"):
            continue
        texts.append(meta["text"])
        if meta.get("url"):
            sources.setdefault(meta["url"], meta.get("title") or meta["url"])
    return "\n\n".join(texts), [(title, url) for url, title in sources.items()]


def build_prompt(question: str, context: str) -> str:
    return (
        "You are a helpful AI assistant. Use ONLY the provided context to answer "
        "clearly and concisely.\nIf the answer isn't in the context, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


def format_sources(sources: list[tuple[str, str]], limit: int = 3) -> str:
    if not sources:
        return ""
    # <url> stops Discord from unfurling every link into a preview card.
    lines = [f"- {title} <{url}>" for title, url in sources[:limit]]
    return "\n\nSources:\n" + "\n".join(lines)


def stream_answer(question: str) -> Iterator[str]:
    """Yield the answer piece by piece, followed by the papers it drew on."""
    context, sources = retrieve(question)
    if not context:
        yield NO_CONTEXT
        return
    _, _, llm = load_models()
    for chunk in llm(
        build_prompt(question, context),
        max_tokens=int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "512")),
        temperature=float(os.environ.get("LOCAL_LLM_TEMPERATURE", "0.7")),
        stop=STOP_TOKENS,
        stream=True,
    ):
        text = chunk["choices"][0].get("text", "")
        if text:
            yield text
    yield format_sources(sources)


def answer_question(question: str) -> str:
    return "".join(stream_answer(question)).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a question about the indexed papers.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--stream", action="store_true", help="print the answer as it is generated")
    args = parser.parse_args()
    if args.stream:
        for delta in stream_answer(args.question):
            print(delta, end="", flush=True)
        print()
    else:
        print(answer_question(args.question))
