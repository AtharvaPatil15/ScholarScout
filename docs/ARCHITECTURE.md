# How ScholarScout works

```mermaid
flowchart TB
  subgraph Build once
    X[arXiv API] -->|collect| CSV[papers CSV]
    CSV -->|build| DB[(SQLite + full-text index)]
    CSV -->|build, nomic-embed-text| V[(vectors.npy)]
  end
  subgraph Each question
    W[Web chat] --> A[Assistant]
    D[Discord] --> A
    A -->|1. rewrite follow-up| M[Ollama chat model]
    A -->|2. search by meaning| V
    A -->|2. search by words| DB
    A -->|3. merge both rankings| A
    A -->|4. answer from the top papers| M
  end
```

## Parts

| File | Does |
| --- | --- |
| `scholarscout/collect.py` | Downloads titles and abstracts through arXiv's API, politely and resumably |
| `scholarscout/library.py` | Builds the index and searches it |
| `scholarscout/assistant.py` | Follow-ups, the decision to refuse, the prompt and the citations |
| `scholarscout/models.py` | Ollama, or llama.cpp for a GGUF file |
| `scholarscout/web.py`, `static/` | The web chat and its small API |
| `scholarscout/discord_bot.py` | The same assistant in Discord |
| `scholarscout/evaluate.py` | Measures search quality |
| `scholarscout/pinecone_store.py` | Optional: vectors in Pinecone instead of on disk |

## Decisions

**Two searches, one ranking.** Embeddings find a paper that says the same thing in other words.
Full-text search (BM25) finds exact names and acronyms that embeddings blur. Each gives its top 50,
and reciprocal rank fusion merges them: a paper scores `1 / (60 + rank)` in each list it appears in.

**No vector database needed.** 20,000 vectors are a small matrix; one NumPy dot product ranks all of
them. SQLite holds the text. Nothing to host, no key to manage.

**One model server.** Ollama serves both the chat model and the embedding model, so the app needs no
deep learning framework of its own.

**Refusing is a feature.** If no paper is close enough to the question (`MIN_SCORE`, cosine
similarity), the assistant says so instead of letting the model answer from memory. The prompt also
tells the model to say when the papers do not cover the question. Neither is a guarantee: on a spot
check of 18 research and 14 unrelated questions the scores overlapped (0.65 and up against 0.54 to
0.71), so the default of 0.63 lets every research question through and stops most, not all, others.

**Local only by default.** The server listens on `127.0.0.1` and refuses other host names. It has no
accounts or rate limits, so do not expose it to the internet as it is.

## API

| Route | Returns |
| --- | --- |
| `GET /api/status` | Size and dates of the collection, the chat model |
| `GET /api/search?q=` | The 20 closest papers |
| `POST /api/chat` | `{message, history, paper_id}` in, newline-delimited JSON out: `sources`, `token`..., `done` or `error` |
