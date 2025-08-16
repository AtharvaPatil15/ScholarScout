# ArXiv RAG Discord Bot

**One-line:** A Discord assistant that answers research questions using a local RAG pipeline built from scraped arXiv papers.

---

## What this repo contains (high level)
- `discord_bot.py` — Discord bot entry point (reads `.env`).
- `rag_local_qa.py` — Retrieval + local LLM interface used by the bot.
- `scrape_arxiv_selenium.py` — Selenium-based scraper for arXiv results.
- `clean_arxiv_csv.py` — Cleaning pipeline for scraped CSVs.
- `embed_chunks_to_pinecone.py` — Chunking + local embeddings + upsert to Pinecone.
- `.env` — credentials file (DO NOT commit real tokens). See notes below.
- `requirements.txt` — Python dependencies.

---

## Quickstart (run your current project without code changes)

> These steps assume you already have the repo locally and a working Python environment.

1. Create and activate a virtual environment:
```bash
python -m venv .venv
# on Windows:
.venv/Scripts/activate
# on macOS / Linux:
source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Populate credentials:
- You already have a `.env` file in the repo. **Do not commit** your real `.env`. Ensure the following values are set in `.env`:
```
DISCORD_TOKEN=your_discord_token
PINECONE_API_KEY=your_pinecone_key_if_used
PINECONE_ENV=your_pinecone_env
PINECONE_INDEX=your_pinecone_index
```

4. Run the Discord bot (as you have it now):
```bash
python discord_bot.py
```
- The bot requires a valid `DISCORD_TOKEN`. If `rag_local_qa.py` can initialize, the bot will warm up models on startup.

---

## How to run each script (as-is)

- **Scrape arXiv (Selenium)**  
  `python scrape_arxiv_selenium.py`  
  ⚠️ This script uses Selenium + ChromeDriver. Make sure ChromeDriver is installed and compatible with your Chrome version. If you prefer not to use Selenium, the script can be left alone — it works on systems with ChromeDriver.

- **Clean CSV**  
  `python clean_arxiv_csv.py path/to/your/arxiv_papers.csv --output scraped_data/arxiv_papers_cleaned.csv`  
  See `--help` for more options.

- **Embed and upsert to Pinecone**  
  `python embed_chunks_to_pinecone.py --csv scraped_data/arxiv_papers_cleaned.csv --index your_index --pinecone-key $PINECONE_API_KEY`  
  If you do not use Pinecone, skip this step.

- **Local RAG CLI (quick test)**  
  `python rag_local_qa.py --question "What is federated learning?"`  
  (The script also supports streaming with `--stream`.)

---

## Minimal notes for reviewers / recruiters
- This repo intentionally does not include any hardcoded tokens. Keep `.env` out of VCS.
- For local testing you can use the small sample CSV in `examples/arxiv_sample.csv` to avoid heavy scraping.

---

## Troubleshooting (non-exhaustive)
- Selenium errors: ensure `chromedriver` is in PATH and matches Chrome version.
- `ModuleNotFoundError`: activate venv and reinstall `requirements.txt`.
- Pinecone auth: set `PINECONE_API_KEY` in `.env` or pass `--pinecone-key`.

---

## If you want polished extras later (optional)
- Add `examples/` with a small cleaned CSV (this repo contains one in `/examples`).
- Add CI or unit tests when you are ready — not necessary to show functionality today.

---

## License
MIT — see `LICENSE` in repo.