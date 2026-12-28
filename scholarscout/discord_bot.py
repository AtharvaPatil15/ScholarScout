"""The same assistant in Discord: `!ask <question>`, a mention, or a direct message.

The answer is streamed into a single message. `!find <topic>` searches arXiv itself.
"""

import asyncio
import logging
import os
import re
import time
import urllib.parse
from collections import defaultdict, deque
from collections.abc import Iterator

import discord

from .assistant import Assistant

logger = logging.getLogger(__name__)
LIMIT = 2000  # Discord's message length
EDIT_EVERY_SECONDS = 1.5
COOLDOWN_SECONDS = 3
CITED = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
FAILED = "Sorry, I couldn't answer that. The bot's owner can find the reason in its log."


def extract_question(content: str, bot_id: int, is_dm: bool) -> str | None:
    """The question in a message, or None if the message is not meant for the bot."""
    text = content.strip()
    if text.lower() == "!ask" or text.lower().startswith("!ask "):
        return text[len("!ask") :].strip()
    mention = re.compile(rf"<@!?{bot_id}>")
    if mention.search(text):
        return mention.sub("", text).strip()
    return text if is_dm else None


def extract_find(content: str) -> str | None:
    """The topic of a `!find` message ("" for "the last question"), or None if it is not one."""
    text = content.strip()
    if text.lower() == "!find" or text.lower().startswith("!find "):
        return text[len("!find") :].strip()
    return None


def reference(number: int, paper: dict) -> str:
    authors = [a.strip() for a in paper.get("authors", "").split(",") if a.strip()]
    who = f"{authors[0]} et al." if len(authors) > 2 else " and ".join(authors)
    by = ", ".join(part for part in (who, paper.get("published", "")[:4]) if part)
    return f"[{number}] {paper['title']}" + (f" ({by})" if by else "") + f" <{paper['url']}>"


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Cut a long reply at line or word breaks."""
    parts = []
    while len(text) > limit:
        cut = max(text.rfind("\n", 0, limit), text.rfind(" ", 0, limit))
        cut = cut if cut > limit // 2 else limit
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return parts + [text] if text else parts


def answer(
    assistant: Assistant, message: str, history: list[dict], live: bool = False, offer: dict | None = None
) -> Iterator[tuple[str, str]]:
    """Yield (text to show, answer to remember) as it grows; the last one lists the papers cited."""
    body, sources, offered = "", [], {}
    for event in assistant.reply(message, history, live=live):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "offer":
            offered = event
        else:
            body += event["text"]
            yield body, body
    body = body.strip()
    cited = {int(n) for group in CITED.findall(body) for n in group.split(",")}
    listed = [(n, s) for n, s in enumerate(sources, 1) if n in cited]
    heading = "**Sources**" if listed else "**Papers consulted**"
    listed = listed or list(enumerate(sources, 1))
    shown = body
    if listed:
        shown += "\n\n" + "\n".join([heading, *(reference(n, s) for n, s in listed)])
    if offered.get("refused") and offered.get("searched"):
        query = urllib.parse.quote_plus(offered["query"])
        shown += f"\n\nTry <https://scholar.google.com/scholar?q={query}>"
    elif offered.get("refused"):
        shown += "\n\nReply `!find` and I'll search arXiv itself for it."
    if offer is not None:
        offer.update(offered)
    yield shown, body


def make_client(assistant: Assistant) -> discord.Client:
    intents = discord.Intents.default()
    intents.message_content = True
    # Answers are model output: never let them ping @everyone, roles or users.
    client = discord.Client(intents=intents, allowed_mentions=discord.AllowedMentions.none())
    histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=6))
    last_asked: dict[int, float] = {}
    one_at_a_time = asyncio.Semaphore(1)  # one local model, one generation at a time

    offered: dict[int, str] = {}  # per channel: the question `!find` would search for

    async def relay(question: str, history: deque, placeholder: discord.Message, live: bool) -> None:
        offer: dict = {}
        stream = answer(assistant, question, [] if live else list(history), live, offer)
        shown, body, edited = "", "", time.monotonic()
        while (item := await asyncio.to_thread(next, stream, None)) is not None:
            shown, body = item
            if shown.strip() and time.monotonic() - edited >= EDIT_EVERY_SECONDS:
                await placeholder.edit(content=shown[:LIMIT])
                edited = time.monotonic()
        first, *rest = split_message(shown) or ["I have no answer to that."]
        await placeholder.edit(content=first)
        for part in rest:
            await placeholder.channel.send(part)
        history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": body}])
        if offer:
            offered[placeholder.channel.id] = offer["query"]

    @client.event
    async def on_message(message: discord.Message) -> None:
        if message.author.bot:
            return
        is_dm = isinstance(message.channel, discord.DMChannel)
        topic = extract_find(message.content)
        live = topic is not None
        question = topic if live else extract_question(message.content, client.user.id, is_dm)
        if question is None:
            return

        now = time.monotonic()
        if now - last_asked.get(message.author.id, float("-inf")) < COOLDOWN_SECONDS:
            return
        last_asked[message.author.id] = now

        if live and not question:
            question = offered.get(message.channel.id, "")
            if not question:
                await message.channel.send("Tell me what to look for: `!find <topic>`")
                return
        placeholder = await message.channel.send("Searching arXiv…" if live else "Looking for papers…")
        try:
            async with one_at_a_time, message.channel.typing():
                await relay(question[:1000] or "help", histories[message.channel.id], placeholder, live)
        except Exception:
            logger.exception("Could not answer")
            await placeholder.edit(content=FAILED)

    return client


def run(assistant: Assistant) -> None:
    token = os.environ.get("DISCORD_TOKEN", "").strip()
    if not token:
        raise SystemExit("DISCORD_TOKEN is not set. Put your bot token in .env.")
    make_client(assistant).run(token)
