import io
import json

import pytest

import local_backend
from local_backend import LocalIndex, OllamaLLM


class FakeEmbedder:
    """Points a text mentioning 'federated' one way and everything else another."""

    def encode(self, texts, **_):
        return [[1.0, 0.0] if "federated" in text.lower() else [0.0, 1.0] for text in texts]


def test_the_closest_paper_comes_first(tmp_path):
    csv = tmp_path / "papers.csv"
    csv.write_text(
        "title,url,abstract\n"
        "Protein folding,https://example.org/a,Structures of proteins.\n"
        "Federated learning,https://example.org/b,Training without sharing data.\n",
        encoding="utf-8",
    )
    index = LocalIndex.from_csv(str(csv), FakeEmbedder())

    matches = index.query([1.0, 0.0], top_k=2).matches

    assert [m.metadata["title"] for m in matches] == ["Federated learning", "Protein folding"]


def test_an_empty_csv_is_reported(tmp_path):
    csv = tmp_path / "empty.csv"
    csv.write_text("title,url,abstract\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="nothing to search"):
        LocalIndex.from_csv(str(csv), FakeEmbedder())


def test_ollama_replies_look_like_llama_cpp_chunks(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return io.BytesIO(b'{"response": "Fed"}\n{"response": "erated"}\n')

    monkeypatch.setattr(local_backend.urllib.request, "urlopen", fake_urlopen)
    chunks = list(OllamaLLM("qwen3:8b")("question", max_tokens=7, stop=["User:"]))

    assert "".join(c["choices"][0]["text"] for c in chunks) == "Federated"
    assert sent["options"] == {"num_predict": 7, "temperature": 0.7, "stop": ["User:"]}
