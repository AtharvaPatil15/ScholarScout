"""One conversation turn: understand the question, find papers, answer with citations."""

import re
from collections.abc import Iterator

import numpy as np

from .collect import paper_id as arxiv_id_of
from .find import FindError, search_arxiv
from .library import Library, Paper

HISTORY_TURNS = 6
TURN_CHARS = 1500  # of each earlier turn, so a long chat cannot crowd out the papers
# The word search can put an unrelated paper in the list; one this far below the best is not cited.
RELATED = 0.2
# Live results are ranked on the start of each abstract: questions are embedded on the CPU, where
# twenty whole abstracts take many seconds. The model still reads the whole abstract.
RANK_CHARS = 700
CITATION = re.compile(r" ?\[\d+(?:\s*,\s*\d+)*\]")
GREETING = re.compile(r"^\s*(hi|hello|hey|namaste|good (morning|afternoon|evening))\b[\s!.,]*$", re.I)
THANKS = re.compile(r"^\s*(thanks|thank you|thx|great|cool|ok|okay)\b[\s!.,]*$", re.I)
HELP = re.compile(
    r"^\s*(help|what can you do|who are you|what are you|what do you (cover|know)( about)?"
    r"|how many (research )?papers( do you (have|cover)| are (there|in your collection))?)\b[\s!.,?]*$",
    re.I,
)

SYSTEM = (
    "You are ScholarScout, a research assistant. Answer the question using only the numbered "
    "arXiv papers you are given. Every sentence that takes something from a paper must end with "
    "that paper's number, like [1] or [2][3]; draw on several papers when several are relevant. "
    "That includes opening and summary sentences: write none without a number. For example: "
    "\"Pruning shrinks such models [1]. Quantisation helps as well [2][3].\" "
    "Do not add facts that are not in the papers. If the papers do not answer the question, say "
    "so plainly and mention what they do cover. Never invent papers, numbers or results. Be "
    "concise: at most 180 words, plain language, short paragraphs or a short list."
)
REWRITE = (
    "Rewrite the user's last message as one standalone search question about research papers, "
    "resolving words like 'it', 'that' or 'the second one' from the conversation. Reply with the "
    "question only."
)


class Assistant:
    def __init__(self, library: Library, model, min_score: float = 0.5, top_k: int = 6, find=search_arxiv):
        self.find = find
        self.library = library
        self.model = model
        self.min_score = min_score
        self.top_k = top_k

    def subjects(self) -> str:
        """What the collection covers: the quick download is AI only, the bulk one far wider."""
        meta = self.library.meta
        # The quick download has stray cross-listed quantum papers, so size matters too.
        if meta["papers"] > 500_000 and "quant-ph" in meta.get("categories", []):
            return "computer science including AI, security and blockchain, quantum physics, statistics and engineering"
        return "AI, machine learning, language, vision and retrieval"

    def intro(self) -> str:
        meta = self.library.meta
        return (
            f"I'm ScholarScout. I answer research questions from {meta['papers']:,} arXiv papers "
            f"({self.subjects()}) published up to "
            f"{meta['newest']}, and I cite the papers I used. Try: *How do researchers reduce "
            "hallucinations in language models?* Then ask follow-ups."
        )

    def reply(
        self,
        message: str,
        history: list[dict] | None = None,
        paper_id: int | None = None,
        live: bool = False,
    ) -> Iterator[dict]:
        """Yield events: {"type": "sources"} once if papers were used, then {"type": "token"}s.

        An {"type": "offer"} may follow: the question to search arXiv itself for. `live` does that.
        """
        # Old citation numbers point at old source lists, so the model must not see them again.
        history = [
            {"role": turn["role"], "content": CITATION.sub("", turn["content"])[:TURN_CHARS]}
            for turn in (history or [])[-HISTORY_TURNS:]
        ]
        if GREETING.match(message) or HELP.match(message):
            yield _token(self.intro())
            return
        if THANKS.match(message):
            yield _token("You're welcome. Ask another question whenever you like.")
            return

        if live:
            yield from self._answer_from_arxiv(self.standalone(message, history), history)
            return
        if paper_id is not None:
            paper = self.library.get(paper_id)
            papers, question = ([paper] if paper else []), message
        else:
            question = self.standalone(message, history)
            vector = self.model.embed([question], kind="query")[0]
            papers = self.library.search(question, vector, self.top_k)
            best = max((p.score for p in papers), default=0.0)
            papers = [p for p in papers if p.score >= best - RELATED] if best >= self.min_score else []

        if not papers:
            yield _token(
                "I couldn't find papers about that in my collection, so I won't guess. I cover "
                f"arXiv research on {self.subjects()}."
            )
        else:
            yield from self._answer_from(papers, question, history)
        if paper_id is None:
            yield _offer(question, refused=not papers)

    def _answer_from(self, papers: list[Paper], question: str, history: list[dict]) -> Iterator[dict]:
        yield {"type": "sources", "sources": [p.as_dict() for p in papers]}
        context = "\n\n".join(_entry(number, paper) for number, paper in enumerate(papers, 1))
        messages = [
            {"role": "system", "content": SYSTEM},
            *history,
            {"role": "user", "content": f"Papers:\n\n{context}\n\nQuestion: {question}"},
        ]
        for text in self.model.chat(messages):
            yield _token(text)

    def _answer_from_arxiv(self, question: str, history: list[dict]) -> Iterator[dict]:
        try:
            found = self.find(question)
        except FindError:
            yield _token("I couldn't reach arXiv just now. Check your connection and try again.")
            yield _offer(question, refused=True)
            return
        papers = self._closest(found, question)
        if not papers:
            yield _token(
                "arXiv has nothing close to that either. It covers mainly computer science, physics, "
                "mathematics and related fields; other subjects are better searched elsewhere."
            )
            yield _offer(question, refused=True, searched=True)
            return
        yield from self._answer_from(papers, question, history)

    def _closest(self, found: list[dict], question: str) -> list[Paper]:
        """arXiv matches words; keep the ones that are also about the question."""
        if not found:
            return []
        vectors = np.asarray(self.model.embed([f"{p['title']}\n\n{p['abstract']}"[:RANK_CHARS] for p in found]))
        query = np.asarray(self.model.embed([question], kind="query")[0])
        scores = vectors @ query / np.clip(np.linalg.norm(vectors, axis=1) * np.linalg.norm(query), 1e-12, None)
        best = [i for i in np.argsort(scores)[::-1] if scores[i] >= self.min_score][: self.top_k]
        # id 0: not in the local collection.
        return [
            Paper(id=0, arxiv_id=arxiv_id_of(found[i]["url"]), score=float(scores[i]), **found[i]) for i in best
        ]

    def standalone(self, message: str, history: list[dict]) -> str:
        """Turn a follow-up such as "how is it evaluated?" into a question that can be searched."""
        if not history:
            return message
        talk = "\n".join(f"{turn['role']}: {turn['content'][:600]}" for turn in history)
        prompt = [
            {"role": "system", "content": REWRITE},
            {"role": "user", "content": f"Conversation:\n{talk}\n\nLast message: {message}"},
        ]
        rewritten = "".join(self.model.chat(prompt, max_tokens=80)).strip().strip('"')
        return rewritten or message


def _token(text: str) -> dict:
    return {"type": "token", "text": text}


def _offer(question: str, refused: bool, searched: bool = False) -> dict:
    return {"type": "offer", "query": question, "refused": refused, "searched": searched}


def _entry(number: int, paper: Paper) -> str:
    return f"[{number}] {paper.title} ({paper.published})\n{paper.abstract}"
