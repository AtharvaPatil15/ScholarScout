"""Run without Pinecone or a GGUF file: an in-memory paper index and a model served by Ollama."""

import json
import urllib.request
from types import SimpleNamespace

import numpy as np
import pandas as pd

from embed_chunks_to_pinecone import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, row_vectors


class LocalIndex:
    """The part of a Pinecone index that retrieval uses, held in memory."""

    def __init__(self, vectors: list[dict]):
        if not vectors:
            raise RuntimeError("No text found in the papers CSV, so there is nothing to search.")
        matrix = np.array([vector["values"] for vector in vectors], dtype=float)
        self._matrix = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12, None)
        self._metadata = [vector["metadata"] for vector in vectors]

    @classmethod
    def from_csv(cls, path: str, embedder) -> "LocalIndex":
        frame = pd.read_csv(path, on_bad_lines="skip").fillna("")
        vectors = []
        for position, (_, row) in enumerate(frame.iterrows()):
            vectors.extend(row_vectors(row, position, embedder, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP))
        return cls(vectors)

    def query(self, vector, top_k: int, include_metadata: bool = True):
        wanted = np.array(vector, dtype=float)
        scores = self._matrix @ (wanted / max(np.linalg.norm(wanted), 1e-12))
        best = np.argsort(scores)[::-1][:top_k]
        return SimpleNamespace(
            matches=[SimpleNamespace(score=float(scores[i]), metadata=self._metadata[i]) for i in best]
        )


class OllamaLLM:
    """Called like a llama-cpp-python model with stream=True, but answered by Ollama."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        self.model = model
        self.url = f"{base_url.rstrip('/')}/api/generate"

    def __call__(self, prompt, max_tokens=512, temperature=0.7, stop=None, stream=True):
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "think": False,
            "options": {"num_predict": max_tokens, "temperature": temperature, "stop": stop or []},
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                if line.strip():
                    yield {"choices": [{"text": json.loads(line).get("response", "")}]}
