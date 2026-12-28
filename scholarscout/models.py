"""The language and embedding models. Ollama by default; llama.cpp for a GGUF file."""

import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterator

Messages = list[dict]


# Room for six abstracts, the recent conversation and the answer. A larger window takes more GPU
# memory, and on an 8 GB card that pushes the embedding model out between questions.
NUM_CTX = 5120


class ModelError(RuntimeError):
    """The model server cannot be reached or refused the request."""


class Ollama:
    def __init__(self, url: str, chat_model: str, embed_model: str):
        # On Windows "localhost" is tried as IPv6 first, and Ollama does not listen there:
        # every request would wait two seconds before falling back.
        self.url = re.sub(r"(//(?:[^/@]*@)?)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url)
        self.chat_model = chat_model
        self.embed_model = embed_model

    def _open(self, path: str, body: dict | None = None, timeout: int = 300):
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            raise ModelError(f"Ollama refused the request: {error.read().decode()[:300]}") from error
        except OSError as error:
            where = re.sub(r"//[^/@]*@", "//", self.url)  # never repeat a password back
            raise ModelError(f"Cannot reach Ollama at {where}. Is it running?") from error

    def installed(self) -> set[str]:
        with self._open("/api/tags", timeout=10) as response:
            names = {model["name"] for model in json.load(response)["models"]}
        return names | {name.removesuffix(":latest") for name in names}

    def chat(self, messages: Messages, max_tokens: int = 700) -> Iterator[str]:
        """Stream the reply piece by piece."""
        body = {
            "model": self.chat_model,
            "messages": messages,
            "stream": True,
            "think": False,  # reasoning models answer directly instead of thinking for minutes
            "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_ctx": NUM_CTX, "num_predict": max_tokens},
        }
        with self._open("/api/chat", body) as response:
            for line in response:
                if line.strip():
                    part = json.loads(line)
                    if part.get("error"):
                        raise ModelError(part["error"])
                    text = part.get("message", {}).get("content", "")
                    if text:
                        yield text

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        """`kind` is "document" or "query"; nomic models want to be told which."""
        if self.embed_model.startswith("nomic"):
            texts = [f"search_{kind}: {text}" for text in texts]
        with self._open("/api/embed", {"model": self.embed_model, "input": texts, "keep_alive": "30m"}) as response:
            return json.load(response)["embeddings"]


class LlamaCpp:
    """A GGUF file run in this process. Embeddings still come from Ollama."""

    def __init__(self, path: str, embeddings: Ollama):
        from llama_cpp import Llama

        self.llm = Llama(model_path=path, n_ctx=8192, n_gpu_layers=-1, verbose=False)
        self.chat_model = path
        self.embed = embeddings.embed

    def chat(self, messages: Messages, max_tokens: int = 700) -> Iterator[str]:
        for chunk in self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.2, stream=True
        ):
            text = chunk["choices"][0]["delta"].get("content", "")
            if text:
                yield text
