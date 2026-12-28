import asyncio

import discord_bot as bot


class Channel:
    def __init__(self):
        self.sent = []

    async def send(self, content=None, file=None):
        self.sent.append(content if file is None else file)


class Message:
    def __init__(self):
        self.channel, self.edits = Channel(), []

    async def edit(self, content):
        self.edits.append(content)


def relay(monkeypatch, pieces):
    def fake(_question):
        for piece in pieces:
            if isinstance(piece, Exception):
                raise piece
            yield piece

    monkeypatch.setattr(bot, "stream_answer", fake)
    message = Message()
    asyncio.run(bot.relay("q", message))
    return message


def test_streamed_pieces_keep_repeated_letters(monkeypatch):
    assert relay(monkeypatch, ["hel", "lo", " o", "of"]).edits[-1] == "hello oof"


def test_errors_are_not_shown_to_users(monkeypatch):
    message = relay(monkeypatch, [RuntimeError("C:/secret/path/model.gguf")])
    assert message.edits == [bot.FAILED]


def test_long_answers_are_also_attached_as_a_file(monkeypatch):
    message = relay(monkeypatch, ["x" * 5000])
    assert len(message.edits[-1]) < 2000
    assert message.channel.sent[0].filename == "answer.txt"


def test_model_output_cannot_ping_anyone():
    assert bot.bot.allowed_mentions.to_dict() == {"parse": []}


def test_which_messages_are_questions():
    assert bot.extract_question("!ask what is RAG?", 7, False) == "what is RAG?"
    assert bot.extract_question("<@7> what is RAG?", 7, False) == "what is RAG?"
    assert bot.extract_question("what is RAG?", 7, True) == "what is RAG?"
    assert bot.extract_question("what is RAG?", 7, False) is None
    assert bot.extract_question("!ask", 7, False) == ""
