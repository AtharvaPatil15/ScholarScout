import asyncio
from types import SimpleNamespace

import pytest

from scholarscout.discord_bot import FAILED, answer, extract_question, make_client, split_message
from scholarscout.models import ModelError


@pytest.mark.parametrize(
    "content, is_dm, expected",
    [("!ask what is RAG?", False, "what is RAG?"), ("<@7> and <@!7> hi", False, "and  hi"),
     ("!asking", False, None), ("hello there", False, None), ("hello there", True, "hello there")],
)
def test_only_messages_meant_for_the_bot_are_answered(content, is_dm, expected):
    assert extract_question(content, 7, is_dm) == expected


def test_only_cited_sources_are_linked(assistant, model):
    reply, body = list(answer(assistant, "federated or protein work", []))[-1]
    assert body == "An answer [1]."
    assert "[1] " in reply and "<https://arxiv.org/abs/" in reply and "[2] " not in reply


def test_long_replies_are_split_under_the_limit():
    parts = split_message("word " * 1000, limit=100)
    assert all(len(p) <= 100 for p in parts) and " ".join(parts).split() == ["word"] * 1000


class Channel:
    def __init__(self):
        self.sent = []

    async def send(self, content):
        message = SimpleNamespace(content=content, channel=self)

        async def edit(content):
            message.content = content

        message.edit = edit
        self.sent.append(message)
        return message

    def typing(self):
        class Typing:
            async def __aenter__(self):
                return None

            async def __aexit__(self, *exc):
                return False

        return Typing()


def test_a_question_is_answered_in_one_message(assistant):
    async def scenario():
        client = make_client(assistant)
        client._connection.user = SimpleNamespace(id=7)
        channel = Channel()
        channel.id = 1
        author = SimpleNamespace(bot=False, id=5)
        await client.on_message(SimpleNamespace(author=author, channel=channel, content="!ask federated"))
        return [m.content for m in channel.sent]

    sent = asyncio.run(scenario())
    assert len(sent) == 1 and sent[0].startswith("An answer [1].")


def test_model_errors_are_not_posted_to_the_channel(assistant, model):
    def broken(*args, **kwargs):
        raise ModelError("Cannot reach Ollama at http://10.0.0.5:11434")

    model.embed = broken

    async def scenario():
        client = make_client(assistant)
        client._connection.user = SimpleNamespace(id=7)
        channel = Channel()
        channel.id = 1
        author = SimpleNamespace(bot=False, id=5)
        await client.on_message(SimpleNamespace(author=author, channel=channel, content="!ask federated"))
        return channel.sent[0].content

    assert asyncio.run(scenario()) == FAILED


def test_find_searches_arxiv_for_the_question_just_refused(assistant):
    asked = []
    assistant.find = lambda question: asked.append(question) or []

    async def scenario():
        client = make_client(assistant)
        client._connection.user = SimpleNamespace(id=7)
        channel = Channel()
        channel.id = 1
        for author, content in [(1, "!ask volcano eruptions"), (2, "!find")]:
            author = SimpleNamespace(bot=False, id=author)
            await client.on_message(SimpleNamespace(author=author, channel=channel, content=content))
        return [m.content for m in channel.sent]

    first, second = asyncio.run(scenario())
    assert "`!find`" in first
    assert asked == ["volcano eruptions"] and "scholar.google.com/scholar?q=volcano+eruptions" in second
