# ScholarScout

[![CI](https://github.com/AtharvaPatil15/ScholarScout/actions/workflows/ci.yml/badge.svg)](https://github.com/AtharvaPatil15/ScholarScout/actions/workflows/ci.yml)

A research assistant you can talk to. Ask a question and it answers from 20,000 recent arXiv papers
(AI, machine learning, language, vision, retrieval), cites them, and shows each paper beside the
answer. It runs on your own computer, in the browser or in Discord.

[![ScholarScout answering a question, with its sources beside it](docs/media/demo-poster.jpg)](docs/media/demo.mp4?raw=true)

**[Watch the demo video](docs/media/demo.mp4?raw=true).** Recorded from the running app; waits for the model are shortened and the voice is computer-generated.

## What it does

- **Answers with citations.** Every number in an answer opens the paper it came from, and the sources are
  listed under the answer.
- **Finds papers elsewhere.** When the collection has nothing, one click searches arXiv itself and answers
  from what it finds, with links to Google Scholar and Semantic Scholar if arXiv has nothing either. This is
  the only time a question leaves your computer, and only when you ask for it.
- **Follow-up questions.** "How is it evaluated?" is understood from the conversation.
- **Ask about one paper.** Pick a source and question only that paper.
- **Browse.** Search the collection without a written answer.
- **Says when it does not know.** Questions far from every paper are not guessed at.

## Run it

Needs Python 3.10+, [Ollama](https://ollama.com), and about 8 GB of GPU memory for the default models
(a smaller chat model also works, more slowly on a CPU).

```bash
ollama pull qwen3.5:9b
ollama pull qwen3-embedding:0.6b
```

On an 8 GB card, Ollama leaves part of the chat model on the CPU unless told otherwise. Put these two
lines in a `.env` file to keep it all on the card (questions are then embedded on the CPU, which takes
well under a tenth of a second):

```
CHAT_GPU_LAYERS=99
EMBED_GPU_LAYERS=0
```

```powershell
.\start.ps1
```

```bash
./start.sh
```

The first run creates an environment, downloads 20,000 paper abstracts through arXiv's API, and builds
the search index. Allow about half an hour on a laptop GPU. After that it starts in seconds and opens
`http://localhost:8321`.

Settings (model, port, strictness) are in [.env.example](.env.example). Smaller first run:
`.\start.ps1 --papers 2000`.

The commands below use `.\start.ps1`; on Linux or macOS use `./start.sh` the same way.

Optional, set in `.env`: keep the vectors in Pinecone (`pip install pinecone` into `.venv`,
`VECTOR_STORE=pinecone`, then `.\start.ps1 push-pinecone`), or answer with a GGUF file through
llama.cpp (`pip install llama-cpp-python`, `LLM_MODEL_PATH`).

### The full collection

The quick start above is 20,000 recent AI papers. To cover all of computer science (AI, security,
blockchain and more), quantum physics, statistics, electrical engineering and quantitative finance:

```powershell
.\start.ps1 harvest
.\start.ps1 build
```

This is over a million papers: several hours to download and several more to index on a laptop GPU,
and roughly 10 GB of disk. Both steps can be stopped and run again. To keep the data on another drive,
set `PAPERS_CSV` and `DATA_DIR` in `.env`. `--sets` picks other arXiv subjects.

### Discord

Create a bot with the *message content* intent, put `DISCORD_TOKEN` in `.env`, then:

```powershell
.\.venv\Scripts\python -m pip install discord.py
.\start.ps1 discord
```

Ask with `!ask <question>`, by mentioning the bot, or in a direct message. `!find <topic>` searches arXiv
itself; `!find` alone does so for the last question.

## How it works

```mermaid
flowchart LR
  Q[Question] --> R[Rewrite follow-up]
  R --> E[Search by meaning]
  R --> B[Search by words]
  E --> F[Merge rankings]
  B --> F
  F -->|close enough?| L[Local model writes a cited answer]
  F -->|nothing close| N[Says it does not know]
```

Details and decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How good is the search?

100 questions, each written by the local model from one randomly chosen abstract. The test is whether
search returns that paper among 20,000:

| Search | Top 1 | Top 5 | Top 10 | MRR |
| --- | --- | --- | --- | --- |
| Words only (BM25) | **78%** | 87% | **93%** | 0.82 |
| Meaning only (embeddings) | 69% | 83% | 88% | 0.75 |
| Both, merged (used) | 76% | **90%** | 92% | 0.82 |

Merging helps most where it matters here, the top five, which is what the answer is written from.
Word search alone does as well or better elsewhere, partly because questions written from an abstract
tend to reuse its words; real questions are likely to be harder for it. This measures finding the
paper, not the quality of the written answer. Reproduce it with `.\start.ps1 eval`.

## Test

```bash
pip install -r requirements-test.txt
pytest
```

The tests use fake models, so they need no Ollama, keys or network. They check behaviour, not the
quality of answers.

## Limitations

- Only titles and abstracts are indexed, not full papers, so answers cannot go deeper than abstracts.
- The collection is a snapshot of recent papers listed in cs.CL, cs.LG, cs.AI, cs.CV and cs.IR. Run
  `.\start.ps1 collect --count 25000` and then `.\start.ps1 build` to add newer ones.
- A small local model can misread an abstract or cite the wrong number. Check the paper.
- The Pinecone and llama.cpp options are tested with stand-ins or not at all, not against the real
  services.
- One user at a time in practice, since one model writes the answers. No accounts; it listens only on
  your own machine.

## Thanks

Paper metadata comes from [arXiv](https://arxiv.org). Thank you to arXiv for use of its open access
interoperability. This project is not endorsed by arXiv.

## License

[MIT](LICENSE). The papers belong to their authors.
