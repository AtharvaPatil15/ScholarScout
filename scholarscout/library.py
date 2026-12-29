"""The paper collection on disk and the search over it.

Papers live in SQLite (with a full-text index); their embeddings in one NumPy file.
A search runs both, by meaning and by words, and merges the two rankings.

A small collection is compared with the question in full. A large one is narrowed
first with one bit per dimension (kept in memory), and only the closest few
thousand are then compared exactly (read from disk).
"""

import csv
import functools
import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .collect import paper_id
from .models import ModelError

CANDIDATES = 100  # taken from each ranking before merging
# Reciprocal rank fusion: score = sum of weight / (RRF_K + rank). These were chosen on the questions
# in eval/ and confirmed on 200 others: a small RRF_K lets first places count, and meaning leads.
RRF_K = 5
MEANING_WEIGHT = 1.5
MAX_CHARS = 6000  # of title and abstract sent to the embedding model
EXACT_LIMIT = 100_000  # up to this many papers, compare every vector
RESCORE = 12000  # candidates compared exactly in a large collection (about 1% of a million)
COMMON = 0.05  # in a large collection, skip words found in more than this share of papers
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
        if not (folder / "meta.json").exists():
            raise FileNotFoundError(f"No index in {folder}. Run: python -m scholarscout build")
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        files = self.meta.get("files") or {"db": "papers.db", "vectors": "vectors.npy"}
        database = (folder / files["db"]).resolve()
        # Every build writes new file names, so rebuilding works while the app holds these open.
        self._db = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.vectors = np.load(folder / files["vectors"], mmap_mode="r")
        self._codes = self._mean = None
        if len(self.vectors) <= EXACT_LIMIT or "codes" not in files:
            self.vectors = np.asarray(self.vectors, dtype=np.float32)
        else:
            with np.load(folder / files["codes"]) as saved:
                self._codes, self._mean = saved["codes"], saved["mean"]
        self._count_word = functools.lru_cache(maxsize=4096)(self._count_uncached)

    def __len__(self) -> int:
        return len(self.vectors)

    def _rows(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def get(self, ident: int) -> Paper | None:
        rows = self._rows("SELECT * FROM papers WHERE id = ?", (ident,))
        return Paper(**dict(rows[0])) if rows else None

    def _count_uncached(self, word: str) -> int:
        return self._rows("SELECT count(*) FROM papers_fts WHERE papers_fts MATCH ?", (f'"{word}"',))[0][0]

    def _telling(self, words: list[str]) -> list[str]:
        """In a large collection, ranking every paper that says "model" is slow and tells little."""
        if len(self) <= EXACT_LIMIT:
            return words
        rare = [w for w in words if self._count_word(w) <= COMMON * len(self)]
        return rare or sorted(words, key=self._count_word)[:2]

    def by_words(self, question: str, limit: int = CANDIDATES) -> list[int]:
        found = re.findall(r"[A-Za-z0-9]+", question.lower())
        words = list(dict.fromkeys(w for w in found if w not in STOPWORDS))
        if not words:
            return []
        query = " OR ".join(f'"{word}"' for word in self._telling(words))
        rows = self._rows(
            "SELECT rowid FROM papers_fts WHERE papers_fts MATCH ? "
            "ORDER BY bm25(papers_fts) LIMIT ?",
            (query, limit),
        )
        return [row[0] for row in rows]

    def by_meaning(self, vector: list[float], limit: int = CANDIDATES) -> list[tuple[int, float]]:
        query = _unit(np.asarray(vector, dtype=np.float32))
        if self._codes is None:
            rows = None
            scores = self.vectors @ query
        else:
            bits = _pack(query[None, :] - self._mean)[0]
            differing = np.bitwise_count(self._codes ^ bits).sum(axis=1, dtype=np.uint16)
            keep = min(max(RESCORE, limit), len(differing))
            rows = np.sort(np.argpartition(differing, keep - 1)[:keep])
            scores = self.vectors[rows].astype(np.float32) @ query
        limit = min(limit, len(scores))
        best = np.argpartition(scores, -limit)[-limit:]
        best = best[np.argsort(scores[best])[::-1]]
        return [(int(i if rows is None else rows[i]) + 1, float(scores[i])) for i in best]

    def search(self, question: str, vector: list[float], k: int = 6) -> list[Paper]:
        meaning = self.by_meaning(vector)
        fused: dict[int, float] = {}
        for weight, ranking in ((MEANING_WEIGHT, [i for i, _ in meaning]), (1.0, self.by_words(question))):
            for rank, ident in enumerate(ranking):
                fused[ident] = fused.get(ident, 0.0) + weight / (RRF_K + rank + 1)
        papers = []
        query = _unit(np.asarray(vector, dtype=np.float32))
        for ident in sorted(fused, key=fused.get, reverse=True)[:k]:
            paper = self.get(ident)
            paper.score = float(self.vectors[ident - 1].astype(np.float32) @ query)
            papers.append(paper)
        return papers


def _unit(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.clip(norm, 1e-12, None)


def _pack(centred: np.ndarray) -> np.ndarray:
    """One bit per dimension (which side of the average), in 64-bit words."""
    bits = np.packbits(centred > 0, axis=1)
    padding = -bits.shape[1] % 8
    if padding:
        bits = np.pad(bits, ((0, 0), (0, padding)))
    return np.ascontiguousarray(bits).view(np.uint64)


def read_papers(csv_path: Path) -> Iterator[dict]:
    """Rows that have a title and an abstract, one at a time."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            title = " ".join((row.get("title") or "").split())
            abstract = " ".join((row.get("abstract") or "").split())
            url = (row.get("url") or "").strip().replace("http://", "https://")
            if title and abstract and url:
                yield {
                    "arxiv_id": paper_id(url),
                    "url": url,
                    "title": title,
                    "abstract": abstract,
                    "authors": (row.get("authors") or "").strip(),
                    "published": (row.get("published") or "")[:10],
                    "category": (row.get("category") or "").strip(),
                }


def _write_database(csv_path: Path, database: Path) -> int:
    database.unlink(missing_ok=True)
    with closing(sqlite3.connect(database)) as db:
        return _fill_database(csv_path, db)


def _fill_database(csv_path: Path, db: sqlite3.Connection) -> int:
    db.execute(
        "CREATE TABLE papers (id INTEGER PRIMARY KEY, arxiv_id TEXT UNIQUE, url TEXT, title TEXT,"
        " abstract TEXT, authors TEXT, published TEXT, category TEXT)"
    )
    db.executemany(
        "INSERT OR IGNORE INTO papers (arxiv_id, url, title, abstract, authors, published, category)"
        " VALUES (:arxiv_id, :url, :title, :abstract, :authors, :published, :category)",
        read_papers(csv_path),
    )
    db.execute(
        "CREATE VIRTUAL TABLE papers_fts USING fts5(title, abstract, content='papers',"
        " content_rowid='id', tokenize='porter unicode61')"
    )
    db.execute("INSERT INTO papers_fts (papers_fts) VALUES ('rebuild')")
    count = db.execute("SELECT count(*) FROM papers").fetchone()[0]
    db.commit()
    return count


def _embed_patiently(embed, texts: list[str], pause=time.sleep, attempts: int = 6) -> list[list[float]]:
    """A long build should survive the model server restarting."""
    for attempt in range(1, attempts):
        try:
            return embed(texts)
        except ModelError:
            pause(5 * attempt)
    return embed(texts)


def build(
    csv_path: Path,
    folder: Path,
    embed: Callable[[list[str]], list[list[float]]],
    model: str,
    batch: int = 64,
    progress: Callable[[int, int], None] = lambda done, total: None,
    workers: int = 1,
) -> int:
    """Embed every paper and write the index. The old index stays until the new one is complete.

    If it is interrupted, running it again continues where it stopped. Papers that are
    already in the current index are not embedded again, so adding papers is quick.
    """
    folder.mkdir(parents=True, exist_ok=True)
    database, partial, state_path = folder / "building.db", folder / "building.npy", folder / "building.json"
    source = csv_path.stat()
    signature = [source.st_size, source.st_mtime_ns, model]
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("signature") != signature or not database.exists():
        partial.unlink(missing_ok=True)
        count = _write_database(csv_path, database)
        if not count:
            database.unlink()
            raise ValueError(f"No papers with a title and abstract in {csv_path}")
        state = {"signature": signature, "count": count, "done": 0}
        state_path.write_text(json.dumps(state), encoding="utf-8")
    count, done = state["count"], state["done"] if partial.exists() else 0

    vectors = np.lib.format.open_memmap(partial, mode="r+") if done else None

    old_database, old_vectors = _reusable(folder, model)

    def texts(db: sqlite3.Connection, start: int) -> tuple[list[str], list[int | None]]:
        """A batch of papers to embed, and for each its row in the current index, if it has one."""
        same = "old.arxiv_id = new.arxiv_id AND old.title = new.title AND old.abstract = new.abstract"
        found = f"(SELECT old.id FROM old.papers old WHERE {same})" if old_database else "NULL"
        rows = db.execute(
            f"SELECT new.title, new.abstract, {found} FROM papers new WHERE new.id > ? ORDER BY new.id LIMIT ?",
            (start, batch),
        ).fetchall()
        return [f"{title}\n\n{abstract}"[:MAX_CHARS] for title, abstract, _ in rows], [old for *_, old in rows]

    def vectors_for(chunk: tuple[list[str], list[int | None]]) -> list:
        wanted, known = chunk
        missing = [text for text, old in zip(wanted, known, strict=True) if old is None]
        fresh = iter(_embed_patiently(embed, missing) if missing else [])
        return [next(fresh) if old is None else old_vectors[old - 1] for old in known]

    with closing(sqlite3.connect(database)) as db, ThreadPoolExecutor(workers) as pool:
        if old_database:
            db.execute("ATTACH DATABASE ? AS old", (str(old_database),))
        while done < count:
            starts = range(done, min(done + batch * workers * 4, count), batch)
            chunks = [texts(db, start) for start in starts]
            for start, result in zip(starts, pool.map(vectors_for, chunks), strict=True):
                block = _unit(np.asarray(result, dtype=np.float32))
                if vectors is None:
                    vectors = np.lib.format.open_memmap(
                        partial, mode="w+", dtype=np.float16, shape=(count, block.shape[1])
                    )
                vectors[start : start + len(block)] = block
                done = start + len(block)
                progress(done, count)
            vectors.flush()
            state_path.write_text(json.dumps({**state, "done": done}), encoding="utf-8")

    stamp = time.time_ns()
    files = {"db": f"papers-{stamp}.db", "vectors": f"vectors-{stamp}.npy"}
    if vectors is None:  # everything was embedded by an earlier run that stopped just here
        vectors = np.lib.format.open_memmap(partial, mode="r+")
    if count > EXACT_LIMIT:
        files["codes"] = f"codes-{stamp}.npz"
        mean = vectors[:: max(1, count // EXACT_LIMIT)].astype(np.float32).mean(axis=0)
        codes = [_pack(vectors[i : i + 50_000].astype(np.float32) - mean) for i in range(0, count, 50_000)]
        np.savez(folder / files["codes"], codes=np.concatenate(codes), mean=mean)
    with closing(sqlite3.connect(database)) as db:
        meta = {
            "papers": count,
            "embed_model": model,
            "newest": db.execute("SELECT max(published) FROM papers").fetchone()[0],
            "oldest": db.execute("SELECT min(published) FROM papers WHERE published != ''").fetchone()[0],
            "categories": [r[0] for r in db.execute("SELECT DISTINCT category FROM papers ORDER BY 1") if r[0]],
            "files": files,
        }
    vectors = old_vectors = None  # Windows cannot rename or remove a file that is still mapped
    database.replace(folder / files["db"])
    partial.replace(folder / files["vectors"])
    (folder / "meta.json.new").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "meta.json.new").replace(folder / "meta.json")
    state_path.unlink()
    _remove_old(folder, set(files.values()))
    return count


def _reusable(folder: Path, model: str) -> tuple:
    """The current index's database and vectors, if its embeddings can be copied."""
    if not (folder / "meta.json").exists():
        return None, None
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    files = meta.get("files") or {"db": "papers.db", "vectors": "vectors.npy"}
    database, vectors = folder / files["db"], folder / files["vectors"]
    if meta.get("embed_model") != model or not database.exists() or not vectors.exists():
        return None, None
    return database, np.load(vectors, mmap_mode="r")


def _remove_old(folder: Path, keep: set[str]) -> None:
    for pattern in ("papers*.db", "vectors*.npy", "codes*.npz"):
        for path in folder.glob(pattern):
            if path.name not in keep:
                try:
                    path.unlink()
                except PermissionError:  # a running app still has it open; removed next time
                    pass
