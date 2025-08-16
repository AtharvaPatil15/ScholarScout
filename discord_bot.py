# discord_bot.py
"""
Discord bot entrypoint.

Loads configuration from environment variables (optionally via .env).
This file intentionally contains NO hardcoded tokens.
"""

import os
import asyncio
import json
import tempfile
import traceback
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import logging
import discord

# load .env if present
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("discord-bot")

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
if not DISCORD_TOKEN:
    raise SystemExit("DISCORD_TOKEN not set. Copy .env.example to .env and add DISCORD_TOKEN (do not commit .env).")

# Try to import RAG functions
IMPORTED = False
STREAMING = False
try:
    # If rag_local_qa.py is in project root, this import should work.
    from rag_local_qa import answer_question, initialize_once, stream_answer
    IMPORTED = True
    STREAMING = True
    logger.info("[bot] Imported answer_question, initialize_once AND stream_answer from rag_local_qa.py")
except Exception:
    try:
        from rag_local_qa import answer_question, initialize_once
        IMPORTED = True
        STREAMING = False
        logger.info("[bot] Imported answer_question and initialize_once from rag_local_qa.py (NO streaming)")
    except Exception:
        IMPORTED = False
        STREAMING = False
        logger.exception("[bot] Could not import rag_local_qa; will fallback to subprocess (if available).")

intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)

# Concurrency controls
MAX_INFERENCE_WORKERS = int(os.environ.get("INFERENCE_WORKERS", "1"))
executor = ThreadPoolExecutor(max_workers=MAX_INFERENCE_WORKERS)
inference_semaphore = asyncio.Semaphore(int(os.environ.get("INFERENCE_CONCURRENCY", "1")))

# per-user cooldown (seconds)
USER_COOLDOWN = float(os.environ.get("USER_COOLDOWN", "2.0"))
_last_used = {}

def _cooldown_ok(user_id: int) -> bool:
    now = time.time()
    last = _last_used.get(user_id, 0)
    if now - last >= USER_COOLDOWN:
        _last_used[user_id] = now
        return True
    return False

async def safe_edit_or_send(placeholder: discord.Message, content: str, final: bool = False):
    """
    Edit placeholder safely. If content > ~1900 chars:
     - during streaming (final=False): edit preview only (no file upload)
     - final=True: edit preview and upload full .txt once
    """
    MAX_EDIT = 1900
    try:
        if len(content) <= MAX_EDIT:
            await placeholder.edit(content=content)
            logger.info(f"Edited message (len={len(content)})")
        else:
            preview = content[:MAX_EDIT] + ("\n\n[Answer too long — full text will be uploaded]" if not final else "\n\n[Answer too long — uploading full text]")
            await placeholder.edit(content=preview)
            logger.info(f"Edited message with preview (len_preview={len(preview)}). final={final}")
            if final:
                with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
                    f.write(content)
                    temp_path = f.name
                await placeholder.channel.send(file=discord.File(temp_path, filename="answer.txt"))
                logger.info("Uploaded full answer as answer.txt (final)")
    except Exception as exc:
        logger.exception(f"[bot] Failed to edit/send content: {exc}")
        try:
            await placeholder.channel.send("⚠️ Failed to edit message; here's the output:\n" + (content[:1900] if content else "(no content)"))
        except Exception:
            logger.exception("[bot] Failed fallback send after failed edit")

def _append_non_overlapping(buffer: str, chunk: str) -> str:
    """
    Append chunk to buffer but avoid re-appending text that overlaps at the boundary.
    Finds the largest k such that buffer.endswith(chunk[:k]) and appends chunk[k:].
    """
    if not chunk:
        return buffer
    if not buffer:
        return chunk
    if buffer.endswith(chunk):
        return buffer
    max_ol = min(len(chunk), len(buffer))
    overlap = 0
    for k in range(max_ol, 0, -1):
        if buffer.endswith(chunk[:k]):
            overlap = k
            break
    if overlap:
        return buffer + chunk[overlap:]
    else:
        return buffer + chunk

@bot.event
async def on_ready():
    logger.info(f"[bot] Logged in as {bot.user} (id={bot.user.id})")
    if IMPORTED:
        logger.info("[bot] Scheduling background warmup of models (may take a while)...")
        async def _warmup():
            res = await asyncio.to_thread(initialize_once)
            logger.info("[bot] Warmup result: " + str(res))
        asyncio.create_task(_warmup())

@bot.event
async def on_message(message: discord.Message):
    try:
        logger.debug(f"[on_message] author={message.author} id={message.author.id} channel={message.channel} type={type(message.channel).__name__}")
        logger.debug(f"[on_message] content_preview={repr(message.content[:200])}")
    except Exception:
        logger.debug("[on_message] debug print failed")

    if message.author.bot:
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    content_stripped = message.content.strip()
    is_cmd = content_stripped.lower().startswith("!ask ")

    mention_detected = False
    mention_regex = None
    try:
        if bot.user.mentioned_in(message):
            mention_detected = True
        else:
            mention_regex = re.compile(rf"<@!?{bot.user.id}>")
            if mention_regex.search(message.content):
                mention_detected = True
    except Exception:
        mention_detected = False

    if not (is_dm or is_cmd or mention_detected):
        return

    if not _cooldown_ok(message.author.id):
        logger.info("[on_message] cooldown denied for " + str(message.author.id))
        return

    if is_dm:
        question = message.content.strip()
    elif is_cmd:
        question = content_stripped[len("!ask "):].strip()
    else:
        if mention_regex is None:
            mention_regex = re.compile(rf"<@!?{bot.user.id}>")
        question = mention_regex.sub("", message.content).strip()

    if not question:
        try:
            await message.channel.send(
                "Hi! You can ask me by mentioning me like `@Bot What are LLMs?` or using `!ask <question>` or DM me directly."
            )
        except Exception as e:
            logger.exception("[bot] failed to send empty-mention help: " + repr(e))
        return

    history = [{"role": "user", "content": question}]

    try:
        logger.info("Sending placeholder message to channel...")
        placeholder = await message.channel.send("🤖 thinking…")
        logger.info(f"Placeholder sent (id={placeholder.id})")
    except Exception as e:
        logger.exception("[bot] Failed to send placeholder: " + repr(e))
        return

    await inference_semaphore.acquire()
    logger.info("Acquired inference semaphore")

    async with message.channel.typing():
        logger.info("Discord typing indicator ACTIVE")
        inference_start_ts = time.time()
        try:
            if IMPORTED and STREAMING:
                queue = asyncio.Queue()
                loop = asyncio.get_event_loop()

                def _producer_stream(question_local, history_local, loop_local):
                    try:
                        for delta in stream_answer(question_local, history=history_local):
                            asyncio.run_coroutine_threadsafe(queue.put(delta), loop_local)
                        asyncio.run_coroutine_threadsafe(queue.put(None), loop_local)
                        logger.info("Producer finished pushing chunks (thread).")
                    except Exception as e:
                        asyncio.run_coroutine_threadsafe(queue.put(f"[ERROR] Producer exception: {e}"), loop_local)
                        asyncio.run_coroutine_threadsafe(queue.put(None), loop_local)
                        logger.exception("Producer exception: " + repr(e))

                executor.submit(_producer_stream, question, history, loop)
                logger.info("Started producer thread for streaming generator")

                buffer = ""
                chars_since_edit = 0
                EDIT_INTERVAL_CHARS = 80
                EDIT_INTERVAL_SECS = 1.5
                last_edit = loop.time()
                total_chunks = 0
                total_chars = 0

                async def maybe_edit(force=False, final=False):
                    nonlocal buffer, chars_since_edit, last_edit
                    now = loop.time()
                    if force or chars_since_edit >= EDIT_INTERVAL_CHARS or (now - last_edit) >= EDIT_INTERVAL_SECS:
                        await safe_edit_or_send(placeholder, buffer if buffer.strip() else "🤖 thinking…", final=final)
                        chars_since_edit = 0
                        last_edit = now

                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    if isinstance(chunk, str) and chunk.startswith("[ERROR]"):
                        buffer = _append_non_overlapping(buffer, "\n" + chunk + "\n")
                        await maybe_edit(force=True, final=True)
                        break

                    prev_len = len(buffer)
                    buffer = _append_non_overlapping(buffer, chunk)
                    added = len(buffer) - prev_len
                    total_chunks += 1
                    total_chars += added
                    chars_since_edit += added
                    logger.debug(f"Received chunk #{total_chunks} (added={added}) total_chars={total_chars}")
                    await maybe_edit()
                await maybe_edit(force=True, final=True)
                inference_duration = time.time() - inference_start_ts
                logger.info(f"Inference (streaming) DONE duration={inference_duration:.2f}s total_chars={total_chars} chunks={total_chunks}")

            elif IMPORTED:
                logger.info("Inference (non-streaming) START (running in executor)...")
                loop = asyncio.get_event_loop()
                t0 = time.time()
                answer = await loop.run_in_executor(executor, lambda: answer_question(question, history))
                duration = time.time() - t0
                if not isinstance(answer, str):
                    answer = str(answer)
                logger.info(f"Inference (non-streaming) DONE duration={duration:.2f}s answer_len={len(answer)}")
                await safe_edit_or_send(placeholder, answer if answer else "(no answer)", final=True)

            else:
                logger.info("Fallback subprocess path: running rag_local_qa.py")
                proc = await asyncio.create_subprocess_exec(
                    "python", "rag_local_qa.py", "--question", question,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await proc.communicate()
                if stdout:
                    try:
                        data = json.loads(stdout.decode("utf-8", errors="ignore"))
                        answer = data.get("answer", "(no answer)")
                        logger.info("Fallback subprocess returned stdout answer")
                        await safe_edit_or_send(placeholder, answer, final=True)
                    except Exception:
                        s = stdout.decode("utf-8", errors="ignore")
                        logger.info("Fallback subprocess stdout non-json, len=" + str(len(s)))
                        await safe_edit_or_send(placeholder, s[:1900], final=True)
                elif stderr:
                    s = stderr.decode("utf-8", errors="ignore")
                    logger.info("Fallback subprocess stderr (len=" + str(len(s)) + ")")
                    await safe_edit_or_send(placeholder, s[:1900], final=True)
                else:
                    logger.info("Fallback subprocess returned no output")
                    await safe_edit_or_send(placeholder, "(no output)", final=True)

        except Exception as e:
            logger.exception("[bot] on_message error during inference: " + repr(e))
            try:
                await placeholder.edit(content=f"⚠️ Error: {e}")
            except Exception:
                pass
        finally:
            inference_total_duration = time.time() - inference_start_ts
            logger.info(f"Inference block exiting; total duration={inference_total_duration:.2f}s")
            logger.info("Discord typing indicator will stop (exiting typing context)")

    try:
        inference_semaphore.release()
        logger.info("Released inference semaphore")
    except Exception:
        logger.exception("Failed to release inference semaphore")

if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)
