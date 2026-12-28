"""python -m scholarscout [serve | build | collect | harvest | ask | discord | eval]"""

import argparse
import logging
import sys
import threading
import time
import webbrowser
from collections import deque

from . import config
from .assistant import Assistant
from .collect import collect, unfinished
from .harvest import SETS, harvest
from .library import Library, build
from .models import LlamaCpp, ModelError, Ollama


def make_model(settings: config.Settings):
    ollama = Ollama(
        settings.ollama_url,
        settings.chat_model,
        settings.embed_model,
        chat_gpu_layers=settings.chat_gpu_layers,
        embed_gpu_layers=settings.embed_gpu_layers,
    )
    return LlamaCpp(settings.gguf_path, ollama) if settings.gguf_path else ollama


def check_ollama(settings: config.Settings) -> None:
    """Fail early, with the command that fixes it."""
    ollama = Ollama(settings.ollama_url, settings.chat_model, settings.embed_model)
    try:
        installed = ollama.installed()
    except ModelError as error:
        raise SystemExit(f"{error}\nInstall it from https://ollama.com and start it.") from error
    needed = [settings.embed_model] + ([] if settings.gguf_path else [settings.chat_model])
    missing = [name for name in needed if name not in installed]
    if missing:
        raise SystemExit("Download the models first:\n" + "\n".join(f"  ollama pull {m}" for m in missing))


def build_index(settings: config.Settings) -> None:
    recent: deque[tuple[float, int]] = deque()

    def progress(done: int, total: int) -> None:
        # Speed over the last minute only: papers copied from the old index go by in an instant
        # and would make the estimate far too hopeful.
        now = time.monotonic()
        recent.append((now, done))
        while len(recent) > 2 and now - recent[0][0] > 60:
            recent.popleft()
        rate = (done - recent[0][1]) / max(now - recent[0][0], 1e-9)
        left = f", about {(total - done) / rate / 60:.0f} minutes left" if rate else ""
        print(f"\r  embedding {done:,} of {total:,} papers{left}      ", end="", flush=True)

    print("  reading the papers...", flush=True)
    ollama = Ollama(settings.ollama_url, settings.chat_model, settings.embed_model)
    count = build(
        settings.csv_path, settings.data_dir, ollama.embed, settings.embed_model, progress=progress, workers=4
    )
    print(f"\nIndexed {count:,} papers in {settings.data_dir}")


def open_library(settings: config.Settings, count: int) -> Library:
    """The saved index, made first if this is a fresh clone."""
    if not (settings.data_dir / "meta.json").exists():
        if not settings.csv_path.exists() or unfinished(settings.csv_path).exists():
            print(f"First run: downloading {count:,} paper abstracts from arXiv. This takes a few minutes.")
            if not collect(settings.csv_path, count):
                raise SystemExit("Could not download any papers from arXiv. Check your connection and run this again.")
        print("First run: building the search index.")
        build_index(settings)
    if settings.vector_store == "pinecone":
        from .pinecone_store import PineconeLibrary

        library = PineconeLibrary(settings.data_dir)
    else:
        library = Library(settings.data_dir)
    if library.meta["embed_model"] != settings.embed_model:
        raise SystemExit(f"The index was built with {library.meta['embed_model']}. Run: python -m scholarscout build")
    return library


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m scholarscout", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="web chat (the default)")
    for target in (parser, serve):
        target.add_argument("--port", type=int, default=8321)
        target.add_argument("--no-browser", action="store_true")
        target.add_argument("--papers", type=int, default=20000, help="to download on first run")
    commands.add_parser("build", help="(re)build the index from the papers CSV")
    fetch = commands.add_parser("collect", help="download paper abstracts from arXiv")
    fetch.add_argument("--count", type=int, default=20000)
    bulk = commands.add_parser("harvest", help="download whole subject areas (hours), then run build")
    bulk.add_argument("--sets", nargs="+", default=SETS, help=f"arXiv set names (default: {' '.join(SETS)})")
    ask = commands.add_parser("ask", help="ask one question in the terminal")
    ask.add_argument("question")
    ask.add_argument("--find", action="store_true", help="search arXiv itself, not the local collection")
    commands.add_parser("discord", help="run the Discord bot")
    commands.add_parser("push-pinecone", help="copy the vectors to a Pinecone index")
    evaluate = commands.add_parser("eval", help="measure how well search finds the right paper")
    evaluate.add_argument("--generate", type=int, metavar="N", help="first write N new questions")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = config.load()

    if args.command == "collect":
        print(f"{collect(settings.csv_path, args.count):,} papers in {settings.csv_path}")
        return
    if args.command == "harvest":
        print(f"{harvest(settings.csv_path, args.sets):,} papers in {settings.csv_path}")
        print("Now run: python -m scholarscout build")
        return
    check_ollama(settings)
    if args.command == "build":
        build_index(settings)
        return

    library = open_library(settings, getattr(args, "papers", 20000))
    if args.command == "push-pinecone":
        from .pinecone_store import open_index, push

        print(f"Pushed {push(library, open_index(library.vectors.shape[1])):,} vectors")
        return
    model = make_model(settings)
    assistant = Assistant(library, model, settings.min_score, settings.top_k)

    if args.command == "ask":
        sources, refused = [], False
        for event in assistant.reply(args.question, live=args.find):
            if event["type"] == "sources":
                sources = event["sources"]
            elif event["type"] == "offer":
                refused = event["refused"] and not event["searched"]
            else:
                print(event["text"], end="", flush=True)
        print("\n")
        for number, paper in enumerate(sources, 1):
            print(f"[{number}] {paper['title']}\n    {paper['url']}")
        if refused:
            print("To search arXiv itself, add --find.")
    elif args.command == "discord":
        from .discord_bot import run

        run(assistant)
    elif args.command == "eval":
        from .evaluate import run

        run(library, model, settings, args.generate)
    else:
        import uvicorn

        from .web import create_app

        url = f"http://localhost:{args.port}"
        print(f"ScholarScout: {len(library):,} papers. Open {url}  (Ctrl+C stops it)")
        # Load both models now, so the first question in a demo is not the slow one.
        def warm_up() -> None:
            model.embed(["hello"], kind="query")
            list(model.chat([{"role": "user", "content": "hi"}], 1))

        threading.Thread(target=warm_up, daemon=True).start()
        if not args.no_browser:
            threading.Timer(1.5, webbrowser.open, [url]).start()
        uvicorn.run(create_app(assistant), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
