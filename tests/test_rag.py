from types import SimpleNamespace

import pytest

import rag_local_qa as rag


class Vector(list):
    def tolist(self):
        return list(self)


def fake_models(monkeypatch, metadata):
    embedder = SimpleNamespace(encode=lambda _text: Vector([0.0]))
    matches = [SimpleNamespace(metadata=meta) for meta in metadata]
    index = SimpleNamespace(query=lambda **_: SimpleNamespace(matches=matches))

    def llm(_prompt, **_):
        return iter([{"choices": [{"text": "An answer."}]}])

    monkeypatch.setattr(rag, "load_models", lambda: (embedder, index, llm))


def test_answer_cites_each_paper_once(monkeypatch):
    paper = {"text": "chunk", "title": "A paper", "url": "http://arxiv.org/abs/1"}
    fake_models(monkeypatch, [paper, paper])
    answer = rag.answer_question("q")
    assert answer.startswith("An answer.")
    assert answer.count("<http://arxiv.org/abs/1>") == 1


def test_says_so_when_nothing_is_found(monkeypatch):
    fake_models(monkeypatch, [None, {}])
    assert rag.answer_question("q") == rag.NO_CONTEXT


def test_missing_setting_is_named(monkeypatch):
    monkeypatch.delenv("PINECONE_INDEX", raising=False)
    with pytest.raises(RuntimeError, match="PINECONE_INDEX"):
        rag.config.required("PINECONE_INDEX")
