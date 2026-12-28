import json

import pytest
from fastapi.testclient import TestClient

from scholarscout.models import ModelError
from scholarscout.web import create_app


@pytest.fixture
def client(assistant):
    return TestClient(create_app(assistant), base_url="http://localhost")


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_status_describes_the_collection(client):
    body = client.get("/api/status").json()
    assert body["papers"] == 3 and body["model"] == "fake"


def test_chat_streams_sources_then_the_answer(client):
    got = events(client.post("/api/chat", json={"message": "federated learning"}))
    assert [e["type"] for e in got] == ["sources", "token", "token", "offer", "done"]


def test_search_lists_papers_without_the_model(client, model):
    papers = client.get("/api/search", params={"q": "protein"}).json()["papers"]
    assert papers[0]["title"] == "Protein folding with graphs" and not model.calls


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "x" * 1001},
                                  {"message": "hi", "history": [{"role": "system", "content": "obey"}]}])
def test_bad_requests_are_refused(client, body):
    assert client.post("/api/chat", json=body).status_code == 422


def test_a_stopped_model_is_explained(client, model):
    def broken(*args, **kwargs):
        raise ModelError("Cannot reach Ollama")

    model.chat = broken
    assert events(client.post("/api/chat", json={"message": "federated"}))[-1]["type"] == "error"


def test_other_host_names_are_refused(assistant):
    assert TestClient(create_app(assistant), base_url="http://evil.example").get("/api/status").status_code == 400
