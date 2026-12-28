import io
import json

import pytest

from scholarscout import models
from scholarscout.evaluate import score


def fake_server(monkeypatch, reply: bytes):
    """Stand in for Ollama and record what was sent."""
    sent = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data) if request.data else None)
        return io.BytesIO(reply)

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    return sent


def test_chat_streams_the_reply_without_thinking(monkeypatch):
    lines = [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}}, {"done": True}]
    sent = fake_server(monkeypatch, "\n".join(map(json.dumps, lines)).encode())
    model = models.Ollama("http://localhost:11434", "chat", "nomic-embed-text")
    assert "".join(model.chat([{"role": "user", "content": "hi"}])) == "Hello"
    assert sent[0]["think"] is False


def test_nomic_models_are_told_queries_from_documents(monkeypatch):
    sent = fake_server(monkeypatch, b'{"embeddings": [[1.0]]}')
    model = models.Ollama("http://localhost:11434", "chat", "nomic-embed-text")
    model.embed(["x"], kind="query")
    assert sent[0]["input"] == ["search_query: x"]


def test_qwen_embeddings_are_told_the_task_only_for_questions_and_cut_short(monkeypatch):
    sent = fake_server(monkeypatch, b'{"embeddings": [[1.0]]}')
    model = models.Ollama("http://localhost:11434", "chat", "qwen3-embedding:0.6b")
    model.embed(["graphs"], kind="query")
    model.embed(["A title"])
    assert sent[0]["input"][0].endswith("Query: graphs")
    assert sent[1]["input"] == ["A title"]
    assert sent[0]["dimensions"] == sent[1]["dimensions"] == 512
    assert "num_gpu" not in sent[0]["options"]


def test_the_gpu_layers_can_be_chosen_for_each_model(monkeypatch):
    sent = fake_server(monkeypatch, b'{"embeddings": [[1.0]], "done": true}')
    model = models.Ollama("http://localhost:11434", "chat", "qwen3-embedding", chat_gpu_layers=99, embed_gpu_layers=0)
    list(model.chat([]))
    model.embed(["x"])
    assert sent[0]["options"]["num_gpu"] == 99
    assert sent[1]["options"]["num_gpu"] == 0


def test_an_error_from_the_model_is_raised(monkeypatch):
    fake_server(monkeypatch, b'{"error": "out of memory"}')
    with pytest.raises(models.ModelError, match="out of memory"):
        list(models.Ollama("http://localhost:11434", "chat", "e").chat([]))


def test_a_stopped_server_is_explained(monkeypatch):
    def refuse(request, timeout):
        raise OSError("refused")

    monkeypatch.setattr(models.urllib.request, "urlopen", refuse)
    with pytest.raises(models.ModelError, match="Is it running"):
        models.Ollama("http://localhost:1", "chat", "e").installed()


def test_scores_count_the_rank_of_the_wanted_paper():
    got = score([["a", "b"], ["b", "a"], ["c"]], ["a", "a", "a"])
    assert got["top 1"] == pytest.approx(1 / 3)
    assert got["top 5"] == pytest.approx(2 / 3)
    assert got["mrr"] == pytest.approx(0.5)


def test_a_password_in_the_address_is_not_repeated(monkeypatch):
    def refuse(request, timeout):
        raise OSError("refused")

    monkeypatch.setattr(models.urllib.request, "urlopen", refuse)
    with pytest.raises(models.ModelError) as caught:
        models.Ollama("http://me:hunter2@host:11434", "chat", "e").installed()
    assert "hunter2" not in str(caught.value) and "http://host:11434" in str(caught.value)


def test_localhost_is_not_left_to_be_tried_over_ipv6_first():
    def url(address):
        return models.Ollama(address, "chat", "embed").url

    assert url("http://localhost:11434") == "http://127.0.0.1:11434"
    assert url("http://me:secret@localhost:11434") == "http://me:secret@127.0.0.1:11434"
    assert url("http://localhost.example.com") == "http://localhost.example.com"
