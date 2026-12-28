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
| `scholarscout/find.py` | Searches arXiv live, only when asked, and ranks the results by meaning |
| `scholarscout/harvest.py` | Downloads whole subject areas through arXiv's bulk interface (OAI-PMH) |
| `scholarscout/library.py` | Builds the index and searches it |
| `scholarscout/assistant.py` | Follow-ups, the decision to refuse, the prompt and the citations |
| `scholarscout/models.py` | Ollama, or llama.cpp for a GGUF file |
| `scholarscout/web.py`, `static/` | The web chat and its small API |
| `scholarscout/discord_bot.py` | The same assistant in Discord |
| `scholarscout/evaluate.py` | Measures search quality |
| `scholarscout/pinecone_store.py` | Optional: vectors in Pinecone instead of on disk |

## Decisions

**Two searches, one ranking.** Embeddings find a paper that says the same thing in other words.
Full-text search (BM25) finds exact names and acronyms that embeddings blur. Each gives its top 100,
and reciprocal rank fusion merges them: a paper scores `weight / (5 + rank)` in each list it appears
in, with the embedding list weighted 1.5. These settings were chosen on one set of test questions and
confirmed on another of 200: on 150,000 papers they put the right paper first 77% of the time
(74% before) and in the six the model reads 94% of the time (91.5% before).

**No vector database needed.** SQLite holds the text and NumPy the vectors, so there is nothing to host
and no key to manage. Up to 100,000 papers, one dot product ranks them all. Beyond that, one bit per
dimension (96 bytes a paper, kept in memory) narrows the field to the closest 12,000, which are then
compared exactly from disk. On 20,000 papers, comparing 1% exactly this way found 99% of the true top
ten.

**Building is resumable.** A million abstracts take hours to embed, so progress is saved as it goes, and
each build writes new files, so the app can keep running on the old index meanwhile.

**One model server.** Ollama serves both the chat model and the embedding model, so the app needs no
deep learning framework of its own.

**Refusing is a feature.** If no paper is close enough to the question (`MIN_SCORE`, cosine
similarity), the assistant says so instead of letting the model answer from memory. The prompt also
tells the model to say when the papers do not cover the question. Neither is a guarantee: on a spot
check, short research questions scored from 0.68 up and unrelated ones from 0.57 to 0.72, so the
default of 0.65 lets research questions through and stops most, not all, others.

**GPU memory is the limit that matters for speed.** The chat model gets a 5,120-token window: enough for
six abstracts and the recent conversation, and small enough that the embedding model stays loaded beside
it on an 8 GB card. Both are loaded when the app starts.

**Local only by default.** The server listens on `127.0.0.1` and refuses other host names. It has no
accounts or rate limits, so do not expose it to the internet as it is. The page runs only its own
script (Content Security Policy) and loads nothing from elsewhere but its two fonts.

## API

| Route | Returns |
| --- | --- |
| `GET /api/status` | Size and dates of the collection, the chat model |
| `GET /api/search?q=` | The 20 closest papers |
| `POST /api/chat` | `{message, history, paper_id, live}` in, newline-delimited JSON out: `sources`, `token`..., `offer`, `done` or `error` |
