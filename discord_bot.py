"""
Discord bot: ask with `!ask <question>`, by mentioning the bot, or in a DM.
The answer is streamed into a single message.
"""

import asyncio
import io
import logging
import os
import re
import time

import discord

import config
from rag_local_qa import load_models, stream_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("discord-bot")

MAX_MESSAGE = 1900
EDIT_EVERY_SECONDS = 1.5
USER_COOLDOWN = float(os.environ.get("USER_COOLDOWN", "2.0"))
FAILED = "Sorry, I couldn't answer that. The bot's owner can find the reason in its log."
HELP = "Ask me with `!ask <question>`, by mentioning me, or in a direct message."

intents = discord.Intents.default()
intents.message_content = True
# Answers are model output: never let them ping @everyone, roles or users.
bot = discord.Client(intents=intents, allowed_mentions=discord.AllowedMentions.none())

_one_at_a_time = asyncio.Semaphore(1)  # one local model, one generation at a time
_last_asked: dict[int, float] = {}
_background: set[asyncio.Task] = set()


def extract_question(content: str, bot_id: int, is_dm: bool) -> str | None:
    """The question in a message, or None if the message is not meant for the bot."""
    text = content.strip()
    if text.lower() == "!ask" or text.lower().startswith("!ask "):
        return text[len("!ask") :].strip()
    mention = re.compile(rf"<@!?{bot_id}>")
    if mention.search(text):
        return mention.sub("", text).strip()
    return text if is_dm else None


def preview(answer: str) -> str:
    """What fits in one Discord message."""
    if len(answer) <= MAX_MESSAGE:
        return answer
    return answer[:MAX_MESSAGE] + "\n\n[Too long for one message]"


async def relay(question: str, placeholder: discord.Message) -> None:
    """Generate in a worker thread and keep editing the placeholder as text arrives."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

    def produce() -> None:
        try:
            for delta in stream_answer(question):
                loop.call_soon_threadsafe(queue.put_nowait, delta)
            loop.call_soon_threadsafe(queue.put_nowait, None)
        except Exception as error:  # reported to the channel without details
            loop.call_soon_threadsafe(queue.put_nowait, error)

    worker = loop.run_in_executor(None, produce)
    answer, last_edit = "", loop.time()
    while (item := await queue.get()) is not None:
        if isinstance(item, Exception):
            logger.error("Could not answer", exc_info=item)
            await placeholder.edit(content=FAILED)
            return
        answer += item
        if answer.strip() and loop.time() - last_edit >= EDIT_EVERY_SECONDS:
            await placeholder.edit(content=preview(answer))
            last_edit = loop.time()
    await worker

    await placeholder.edit(content=preview(answer.strip() or "I have no answer to that."))
    if len(answer) > MAX_MESSAGE:
        attachment = discord.File(io.BytesIO(answer.encode("utf-8")), filename="answer.txt")
        await placeholder.channel.send(file=attachment)


@bot.event
async def on_ready() -> None:
    logger.info("Logged in as %s", bot.user)

    async def warm_up() -> None:
        try:
            await asyncio.to_thread(load_models)
            logger.info("Models ready")
        except Exception:
            logger.exception("Could not load the models")

    task = asyncio.create_task(warm_up())
    _background.add(task)
    task.add_done_callback(_background.discard)


@bot.event
async def on_message(message: discord.Message) -> None:
    if message.author.bot:
        return
    is_dm = isinstance(message.channel, discord.DMChannel)
    question = extract_question(message.content, bot.user.id, is_dm)
    if question is None:
        return
    if not question:
        await message.channel.send(HELP)
        return

    now = time.monotonic()
    if now - _last_asked.get(message.author.id, float("-inf")) < USER_COOLDOWN:
        return
    _last_asked[message.author.id] = now

    placeholder = await message.channel.send("Thinking...")
    async with _one_at_a_time, message.channel.typing():
        await relay(question, placeholder)


if __name__ == "__main__":
    bot.run(config.required("DISCORD_TOKEN"))
