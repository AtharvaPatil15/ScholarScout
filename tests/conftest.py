import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scholarscout.assistant import Assistant  # noqa: E402
from scholarscout.library import Library, build  # noqa: E402

TOPICS = ["federated", "protein", "vision"]
PAPERS = [
    ("2401.00001", "Federated learning on phones", "Training models across devices without sharing data."),
    ("2401.00002", "Protein folding with graphs", "Predicting protein structure from sequences."),
    ("2401.00003", "Vision transformers", "Attention for image classification and vision tasks."),
]


def fake_embed(texts, kind="document"):
    """One axis per topic word, plus one for "none of them"."""
    vectors = []
    for text in texts:
        row = [float(topic in text.lower()) for topic in TOPICS]
        vectors.append(row + [0.0 if any(row) else 1.0])
    return vectors


class FakeModel:
    chat_model = "fake"

    def __init__(self):
        self.calls = []
        self.replies = []

    embed = staticmethod(fake_embed)

    def chat(self, messages, max_tokens=700):
        self.calls.append(messages)
        yield from (self.replies.pop(0) if self.replies else ["An answer ", "[1]."])


def write_csv(path, rows):
    lines = ["url,title,abstract,authors,published,category"]
    lines += [f'http://arxiv.org/abs/{i}v1,{t},"{a}",A Author,2024-01-01,cs.LG' for i, t, a in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def library(tmp_path):
    write_csv(tmp_path / "papers.csv", PAPERS)
    build(tmp_path / "papers.csv", tmp_path / "data", fake_embed, "fake-embed")
    return Library(tmp_path / "data")


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def assistant(library, model):
    return Assistant(library, model, min_score=0.6, top_k=2)
