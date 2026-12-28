"""The paper collection on disk and the search over it.

Papers live in SQLite (with a full-text index); their embeddings in one NumPy file.
A search runs both, by meaning and by words, and merges the two rankings.
"""

import csv
import json
import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .collect import paper_id

CANDIDATES = 50  # taken from each ranking before merging
RRF_K = 60  # reciprocal rank fusion: score = sum of 1 / (RRF_K + rank)
MAX_CHARS = 6000  # of title and abstract sent to the embedding model
STOPWORDS = frozenset(
    "a an and any are as at be been by can could do does for from has have how i in into is it its"
    " me my of on or some than that the their there these this to use used using was we what when"
    " which who why with would about paper papers research recent latest show find tell".split()
)


@dataclass
class Paper:
    id: int
    arxiv_id: str
    url: str
    title: str
    abstract: str
    authors: str
    published: str
    category: str
    score: float = 0.0  # cosine similarity to the question

    def as_dict(self) -> dict:
        return asdict(self)


class Library:
    def __init__(self, folder: Path):
        database, vectors = folder / "papers.db", folder / "vectors.npy"
        if not database.exists() or not vectors.exists():
            raise FileNotFoundError(f"No index in {folder}. Run: python -m scholarscout build")
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.vectors = np.load(vectors)
        # Loaded into memory, so the file can be rebuilt while the app is running (Windows locks open files).
        source = sqlite3.connect(database)
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        source.backup(self._db)
        source.close()
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.vectors)

    def _rows(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def get(self, ident: int) -> Paper | None:
        rows = self._rows("SELECT * FROM papers WHERE id = ?", (ident,))
        return Paper(**dict(rows[0])) if rows else None

    def by_words(self, question: str, limit: int = CANDIDATES) -> list[int]:
        words = [w for w in re.findall(r"[A-Za-z0-9]+", question.lower()) if w not in STOPWORDS]
        if not words:
            return []
        query = " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
        rows = self._rows(
            "SELECT rowid FROM papers_fts WHERE papers_fts MATCH ? "
            "ORDER BY bm25(papers_fts, 4.0, 1.0) LIMIT ?",
            (query, limit),
        )
        return [row[0] for row in rows]

    def by_meaning(self, vector: list[float], limit: int = CANDIDATES) -> list[tuple[int, float]]:
        scores = self.vectors @ _unit(np.asarray(vector, dtype=np.float32))
        limit = min(limit, len(scores))
        best = np.argpartition(scores, -limit)[-limit:]
        best = best[np.argsort(scores[best])[::-1]]
        return [(int(i) + 1, float(scores[i])) for i in best]

    def search(self, question: str, vector: list[float], k: int = 6) -> list[Paper]:
        meaning = self.by_meaning(vector)
        fused: dict[int, float] = {}
        for ranking in ([i for i, _ in meaning], self.by_words(question)):
            for rank, ident in enumerate(ranking):
                fused[ident] = fused.get(ident, 0.0) + 1 / (RRF_K + rank + 1)
        papers = []
        query = _unit(np.asarray(vector, dtype=np.float32))
        for ident in sorted(fused, key=fused.get, reverse=True)[:k]:
            paper = self.get(ident)
            paper.score = float(self.vectors[ident - 1] @ query)
            papers.append(paper)
        return papers


def _unit(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.clip(norm, 1e-12, None)


def read_papers(csv_path: Path) -> list[dict]:
    """Rows with a title and abstract, one per arXiv paper."""
    papers: dict[str, dict] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            title = " ".join((row.get("title") or "").split())
            abstract = " ".join((row.get("abstract") or "").split())
            url = (row.get("url") or "").strip().replace("http://", "https://")
            if title and abstract and url:
                papers.setdefault(
                    paper_id(url),
                    {
                        "arxiv_id": paper_id(url),
                        "url": url,
                        "title": title,
                        "abstract": abstract,
                        "authors": (row.get("authors") or "").strip(),
                        "published": (row.get("published") or "")[:10],
                        "category": (row.get("category") or "").strip(),
                    },
                )
    return list(papers.values())


def build(
    csv_path: Path,
    folder: Path,
    embed: Callable[[list[str]], list[list[float]]],
    model: str,
    batch: int = 64,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> int:
    """Embed every paper and write the index. The old index stays until the new one is complete."""
    papers = read_papers(csv_path)
    if not papers:
        raise ValueError(f"No papers with a title and abstract in {csv_path}")
    folder.mkdir(parents=True, exist_ok=True)

    vectors = []
    for start in range(0, len(papers), batch):
        texts = [f"{p['title']}\n\n{p['abstract']}"[:MAX_CHARS] for p in papers[start : start + batch]]
        vectors.extend(embed(texts))
        progress(min(start + batch, len(papers)), len(papers))

    database = folder / "papers.db.new"
    database.unlink(missing_ok=True)
    db = sqlite3.connect(database)
    db.execute(
        "CREATE TABLE papers (id INTEGER PRIMARY KEY, arxiv_id TEXT UNIQUE, url TEXT, title TEXT,"
        " abstract TEXT, authors TEXT, published TEXT, category TEXT)"
    )
    db.executemany(
        "INSERT INTO papers VALUES (:id, :arxiv_id, :url, :title, :abstract, :authors, :published, :category)",
        [{"id": number, **paper} for number, paper in enumerate(papers, 1)],
    )
    db.execute(
        "CREATE VIRTUAL TABLE papers_fts USING fts5(title, abstract, content='papers',"
        " content_rowid='id', tokenize='porter unicode61')"
    )
    db.execute("INSERT INTO papers_fts (rowid, title, abstract) SELECT id, title, abstract FROM papers")
    db.commit()
    db.close()

    np.save(folder / "vectors.new.npy", _unit(np.asarray(vectors, dtype=np.float32)))
    database.replace(folder / "papers.db")
    (folder / "vectors.new.npy").replace(folder / "vectors.npy")
    meta = {
        "papers": len(papers),
        "embed_model": model,
        "newest": max(p["published"] for p in papers),
        "oldest": min(p["published"] for p in papers),
        "categories": sorted({p["category"] for p in papers if p["category"]}),
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return len(papers)
