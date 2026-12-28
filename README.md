# ScholarScout

[![CI](https://github.com/AtharvaPatil15/ScholarScout/actions/workflows/ci.yml/badge.svg)](https://github.com/AtharvaPatil15/ScholarScout/actions/workflows/ci.yml)

A Discord bot that answers research questions from a collection of arXiv papers. It retrieves the
closest passages from Pinecone, has a local llama.cpp model answer from them, and links the papers
it used.

[![Watch the ScholarScout demo video](docs/media/demo-poster.jpg)](docs/media/demo.mp4?raw=true)

**[Watch the demo video](docs/media/demo.mp4?raw=true).** Recorded from the real command line with a ten-paper sample and a local model; the wait for the model is shortened. The voice is computer-generated.

![A short clip from the demo](docs/media/demo.gif)

## How it works

```mermaid
flowchart LR
  A[arXiv search pages] -->|scrape_arxiv_selenium.py| B[Raw CSV]
  B -->|clean_arxiv_csv.py| C[Cleaned CSV]
  C -->|embed_chunks_to_pinecone.py| P[(Pinecone)]
  U[Discord user] <--> D[discord_bot.py]
  D --> R[rag_local_qa.py]
  R -->|closest passages| P
  R -->|prompt with those passages| L[Local GGUF model, llama.cpp]
```

- **Embeddings** are computed locally with `all-MiniLM-L6-v2`; no paid model API is needed.
- **Generation** runs on your machine, one request at a time, streamed into a single message.
- Replies cannot ping anyone, and errors are logged, not shown in the channel.

## Set up

Needs Python 3.12, a [Pinecone](https://www.pinecone.io/) key, a Discord bot token with the
*message content* intent, and a GGUF model file.

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then fill it in
```

## Build the index

```bash
python scrape_arxiv_selenium.py                                  # needs Chrome; MAX_PAPERS sets the limit
python clean_arxiv_csv.py scraped_data/arxiv_papers.csv
python embed_chunks_to_pinecone.py                               # creates the index if it is missing
```

### Or run it all on your computer

No Pinecone account and no model file: the papers are indexed in memory and [Ollama](https://ollama.com) writes the answer.

```bash
ollama pull qwen3:8b
LOCAL_PAPERS_CSV=scraped_data/arxiv_papers_cleaned.csv OLLAMA_MODEL=qwen3:8b \
  python rag_local_qa.py --question "What is federated learning?" --stream
```

The same two settings in `.env` make the Discord bot use them too. The index is rebuilt on each start, so this suits a few thousand papers, not the whole archive.

## Ask

```bash
python rag_local_qa.py --question "What is federated learning?" --stream
python discord_bot.py
```

In Discord, use `!ask <question>`, mention the bot, or send it a direct message.

## Test

```bash
pip install -r requirements-test.txt
pytest
```

The tests replace the model, Pinecone and Discord with fakes, so they need no keys. They do not
measure answer quality.

## Limitations

- Only titles and abstracts are indexed, not full papers.
- Each question stands alone; the bot keeps no conversation history.
- The scraper depends on the layout of arXiv's search pages and can break when it changes.
- Answer quality has not been evaluated.

## License

[MIT](LICENSE)
