"""Download paper titles and abstracts from arXiv's official API into a CSV."""

import csv
import logging
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)

API = "https://export.arxiv.org/api/query"
CATEGORIES = ["cs.CL", "cs.LG", "cs.AI", "cs.CV", "cs.IR"]
FIELDS = ["url", "title", "abstract", "authors", "published", "category"]
PAGE = 500
PAUSE_SECONDS = 3  # arXiv asks API users to wait 3 seconds between requests
_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"


def parse_feed(xml: bytes) -> list[dict]:
    """The papers in one API response."""
    papers = []
    for entry in ET.fromstring(xml).iter(f"{_ATOM}entry"):
        def text(tag, node=entry):
            return " ".join((node.findtext(_ATOM + tag) or "").split())

        category = entry.find(f"{_ARXIV}primary_category")
        papers.append(
            {
                "url": text("id").replace("http://", "https://"),
                "title": text("title"),
                "abstract": text("summary"),
                "authors": ", ".join(
                    " ".join((a.findtext(_ATOM + "name") or "").split())
                    for a in entry.findall(f"{_ATOM}author")
                ),
                "published": text("published")[:10],
                "category": category.get("term", "") if category is not None else "",
            }
        )
    return [paper for paper in papers if paper["title"] and paper["abstract"]]


def fetch_page(category: str, start: int) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "search_query": f"cat:{category}",
            "start": start,
            "max_results": PAGE,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "ScholarScout/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return parse_feed(response.read())


def paper_id(url: str) -> str:
    """The arXiv id without its version, so two versions count as one paper."""
    return re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1])


def unfinished(out: Path) -> Path:
    """Marker file: a download into `out` has not reached its target."""
    return out.with_name(out.name + ".partial")


def collect(out: Path, total: int, fetch=fetch_page, pause=time.sleep) -> int:
    """Append new papers to `out` until it holds `total`. Safe to stop and run again."""
    out.parent.mkdir(parents=True, exist_ok=True)
    unfinished(out).touch()  # stays behind if the download is interrupted
    seen: set[str] = set()
    columns = FIELDS
    if out.exists():
        with out.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            seen = {paper_id(row["url"]) for row in reader}
            columns = reader.fieldnames or FIELDS  # keep the file's own column order
    new_file = not out.exists() or out.stat().st_size == 0

    with out.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        per_category = total // len(CATEGORIES) + 1
        # First an equal share per category, then keep going until the total is reached.
        for limit in (per_category, total):
            for category in CATEGORIES:
                start = 0
                added = 0
                failures = 0
                while len(seen) < total and added < limit:
                    try:
                        papers = fetch(category, start)
                    except OSError as error:
                        logger.warning("arXiv request failed: %s", error)
                        papers = []
                    if not papers:  # the API sometimes returns an empty page; try again
                        failures += 1
                        if failures > 4:
                            break
                        pause(PAUSE_SECONDS * 2**failures)
                        continue
                    failures = 0
                    for paper in papers:
                        key = paper_id(paper["url"])
                        if key not in seen and len(seen) < total and added < limit:
                            seen.add(key)
                            writer.writerow(paper)
                            added += 1
                    handle.flush()
                    logger.info("%s: %d papers so far", category, len(seen))
                    start += PAGE
                    pause(PAUSE_SECONDS)
    if len(seen) >= total:
        unfinished(out).unlink(missing_ok=True)
    return len(seen)
