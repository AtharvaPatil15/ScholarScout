# How ScholarScout works

```mermaid
flowchart TB
  subgraph Build once
    X[arXiv API] -->|collect| CSV[papers CSV]
    CSV -->|build| DB[(SQLite + full-text index)]
    CSV -->|build, qwen3-embedding| V[(vectors.npy)]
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
in, with the embedding list weighted 1.5. These settings were chosen on one set of test questions. On
another 200, over all 1.17 million papers, they put the right paper first 78% of the time (embeddings
alone: 73.5%) and in the six the model reads 92.5% of the time (91%).

**No vector database needed.** SQLite holds the text and NumPy the vectors, so there is nothing to host
and no key to manage. Up to 100,000 papers, one dot product ranks them all. Beyond that, one bit per
dimension (64 bytes a paper, kept in memory) narrows the field to the closest 12,000, which are then
compared exactly from disk. On 1.17 million papers and 200 questions, this found the same closest ten as
comparing every paper.

**Building is resumable.** A million abstracts take hours to embed, so progress is saved as it goes, and
each build writes new files, so the app can keep running on the old index meanwhile.

**One model server.** Ollama serves both the chat model and the embedding model, so the app needs no
deep learning framework of its own.

**Refusing is a feature.** If no paper is close enough to the question (`MIN_SCORE`, cosine
similarity), the assistant says so instead of letting the model answer from memory. The prompt also
tells the model to say when the papers do not cover the question. Neither is a guarantee. Over 1.17
million papers, full research questions scored 0.63 or more, short ones such as "what is a transformer?"
0.53 or more, and unrelated ones from 0.32 to 0.58 (there is a paper about cooking biryani). The default
of 0.5 favours answering; for what gets through, the model says the papers do not answer it. A paper
scoring far below the best one (0.2 or more) is left out of the sources.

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
