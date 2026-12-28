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

# qwen3-embedding wants questions (not papers) introduced by what they are for, and its vectors
# can be cut to 512 numbers with almost no loss: half the disk and memory of the full 1024.
QUERY_TASK = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
QWEN_DIMENSIONS = 512


class ModelError(RuntimeError):
    """The model server cannot be reached or refused the request."""


class Ollama:
    def __init__(
        self,
        url: str,
        chat_model: str,
        embed_model: str,
        chat_gpu_layers: int | None = None,
        embed_gpu_layers: int | None = None,
    ):
        """The GPU layer counts override Ollama's own guess; 0 keeps a model on the processor."""
        # On Windows "localhost" is tried as IPv6 first, and Ollama does not listen there:
        # every request would wait two seconds before falling back.
        self.url = re.sub(r"(//(?:[^/@]*@)?)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url)
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.chat_gpu_layers = chat_gpu_layers
        self.embed_gpu_layers = embed_gpu_layers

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
        options = {"temperature": 0.2, "num_ctx": NUM_CTX, "num_predict": max_tokens}
        if self.chat_gpu_layers is not None:
            options["num_gpu"] = self.chat_gpu_layers
        body = {
            "model": self.chat_model,
            "messages": messages,
            "stream": True,
            "think": False,  # reasoning models answer directly instead of thinking for minutes
            "keep_alive": "30m",
            "options": options,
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
        """`kind` is "document" or "query"; these models want to be told which."""
        options = {}
        body = {"model": self.embed_model, "keep_alive": "30m"}
        if self.embed_model.startswith("nomic"):
            texts = [f"search_{kind}: {text}" for text in texts]
        elif self.embed_model.startswith("qwen3-embedding"):
            if kind == "query":
                texts = [QUERY_TASK + text for text in texts]
            body["dimensions"] = QWEN_DIMENSIONS
            options["num_ctx"] = 1024  # a title and abstract are a few hundred tokens
        if self.embed_gpu_layers is not None:
            options["num_gpu"] = self.embed_gpu_layers
        if options:
            body["options"] = options
        with self._open("/api/embed", {**body, "input": texts}) as response:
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
