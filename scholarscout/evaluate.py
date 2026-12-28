"""Retrieval quality: does search return the paper a question was written from?"""

import json
import random
from pathlib import Path

from .config import ROOT, Settings
from .library import Library

QUESTIONS = ROOT / "eval" / "questions.jsonl"
PROMPT = (
    "Write one short question a researcher might type into a search box that this paper answers. "
    "Use your own words: do not copy the title or name the paper's method or acronym. "
    "Reply with the question only."
)


def generate(library: Library, model, count: int, path: Path = QUESTIONS, seed: int = 7) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idents = random.Random(seed).sample(range(1, len(library) + 1), min(count, len(library)))
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for number, ident in enumerate(idents, 1):
            paper = library.get(ident)
            messages = [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": f"{paper.title}\n\n{paper.abstract}"},
            ]
            question = "".join(model.chat(messages, max_tokens=60)).strip().strip('"')
            handle.write(json.dumps({"arxiv_id": paper.arxiv_id, "question": question}) + "\n")
            print(f"\r  question {number} of {len(idents)}", end="", flush=True)
    print()


def score(rankings: list[list[str]], wanted: list[str]) -> dict:
    """Share of questions whose paper is in the top 1, 5 and 10, and the mean reciprocal rank."""
    total = len(wanted)
    hits = {f"top {k}": sum(w in r[:k] for r, w in zip(rankings, wanted, strict=True)) / total for k in (1, 5, 10)}
    hits["mrr"] = sum(1 / (r.index(w) + 1) if w in r[:10] else 0 for r, w in zip(rankings, wanted, strict=True)) / total
    return hits


def run(library: Library, model, settings: Settings, new: int | None = None) -> dict:
    if new:
        generate(library, model, new)
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    arxiv = lambda ids: [library.get(i).arxiv_id for i in ids]  # noqa: E731
    rankings: dict[str, list] = {"words only": [], "meaning only": [], "both (used)": []}
    best = []
    for row in rows:
        vector = model.embed([row["question"]], kind="query")[0]
        meaning = library.by_meaning(vector, 10)
        best.append(meaning[0][1])
        rankings["words only"].append(arxiv(library.by_words(row["question"], 10)))
        rankings["meaning only"].append(arxiv([i for i, _ in meaning]))
        rankings["both (used)"].append([p.arxiv_id for p in library.search(row["question"], vector, 10)])

    wanted = [row["arxiv_id"] for row in rows]
    print(f"{len(rows)} questions over {len(library):,} papers\n")
    print(f"{'search':<14}{'top 1':>8}{'top 5':>8}{'top 10':>8}{'mrr':>8}")
    results = {}
    for name, ranked in rankings.items():
        results[name] = score(ranked, wanted)
        r = results[name]
        print(f"{name:<14}{r['top 1']:>8.0%}{r['top 5']:>8.0%}{r['top 10']:>8.0%}{r['mrr']:>8.2f}")
    print(f"\nlowest best-match similarity on these questions: {min(best):.2f}")
    return results
