"""Search arXiv itself, for questions the local collection cannot answer.

Only used when asked for: it sends the question's key words to arxiv.org.
"""

import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from .collect import API, parse_feed
from .library import STOPWORDS

RESULTS = 25  # fetched, then ranked here by meaning
MAX_WORDS = 6
ENOUGH = 5  # fewer matches for all the words together: ask again for any of them
PAUSE_SECONDS = 3  # arXiv asks for no more than one request every three seconds
EXTRA_STOPWORDS = frozenset("explain give please there does did will should work works much many".split())

_lock = threading.Lock()
_last_request = 0.0


class FindError(Exception):
    """arXiv could not be searched."""


def key_words(question: str) -> list[str]:
    found = re.findall(r"[A-Za-z0-9]+", question.lower())
    words = [w for w in found if len(w) > 1 and w not in STOPWORDS | EXTRA_STOPWORDS]
    return list(dict.fromkeys(words))[:MAX_WORDS]


def fetch(query: str) -> bytes:
    global _last_request
    with _lock:
        time.sleep(max(0.0, _last_request + PAUSE_SECONDS - time.monotonic()))
        _last_request = time.monotonic()
    params = urllib.parse.urlencode({"search_query": query, "max_results": RESULTS, "sortBy": "relevance"})
    request = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": "ScholarScout/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def search_arxiv(question: str, fetch=fetch) -> list[dict]:
    """Papers from arXiv whose text has the question's key words."""
    words = key_words(question)
    if not words:
        return []
    papers: dict[str, dict] = {}
    try:
        for joiner in (" AND ", " OR "):
            for paper in parse_feed(fetch(joiner.join(f'all:"{word}"' for word in words))):
                papers.setdefault(paper["url"], paper)
            if len(papers) >= ENOUGH or len(words) == 1:
                break
    except (OSError, ET.ParseError) as error:
        raise FindError(str(error)) from error
    return list(papers.values())
