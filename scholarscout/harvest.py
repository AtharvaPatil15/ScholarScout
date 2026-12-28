"""Download whole subject areas through arXiv's bulk interface (OAI-PMH).

    python -m scholarscout harvest                  # computer science, quantum, statistics, ...

It writes the same CSV as `collect`, and can be stopped and run again.
"""

import csv
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .collect import FIELDS, paper_id

API = "https://oaipmh.arxiv.org/oai"
# arXiv set names: computer science (AI, security, blockchain, ...), quantum physics,
# signal processing and electrical engineering, statistics, quantitative finance.
SETS = ["cs", "physics:quant-ph", "eess", "stat", "q-fin"]
PAUSE_SECONDS = 3
_OAI = "{http://www.openarchives.org/OAI/2.0/}"
_META = "{http://arxiv.org/OAI/arXiv/}"
logger = logging.getLogger(__name__)


def parse_page(xml: bytes) -> tuple[list[dict], str]:
    """The papers on one page, and the token for the next ("" on the last page)."""
    root = ET.fromstring(xml)
    error = root.find(f"{_OAI}error")
    if error is not None and error.get("code") != "noRecordsMatch":
        raise ValueError(f"arXiv: {error.get('code')} {error.text or ''}".strip())
    papers = []
    for meta in root.iter(f"{_META}arXiv"):

        def text(tag, node=meta):
            return " ".join((node.findtext(_META + tag) or "").split())

        authors = [
            f"{a.findtext(_META + 'forenames') or ''} {a.findtext(_META + 'keyname') or ''}".strip()
            for a in meta.iter(f"{_META}author")
        ]
        if text("id") and text("title") and text("abstract"):
            papers.append(
                {
                    "url": f"https://arxiv.org/abs/{text('id')}",
                    "title": text("title"),
                    "abstract": text("abstract"),
                    "authors": ", ".join(authors[:30]),
                    "published": text("created"),
                    "category": (text("categories").split() or [""])[0],
                }
            )
    token = root.findtext(f"{_OAI}ListRecords/{_OAI}resumptionToken") or ""
    return papers, token.strip()


def fetch_page(subject: str, token: str) -> bytes:
    query = {"verb": "ListRecords"}
    if token:
        query["resumptionToken"] = token
    else:
        query.update(metadataPrefix="arXiv", set=subject)
    request = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(query)}", headers={"User-Agent": "ScholarScout/1.0"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def _retry_after(error: Exception, attempt: int) -> float:
    """arXiv asks clients to wait with a 503 and a Retry-After header."""
    if isinstance(error, urllib.error.HTTPError):
        asked = (error.headers or {}).get("Retry-After", "")
        if re.fullmatch(r"\d+", asked or ""):
            return int(asked)
    return min(PAUSE_SECONDS * 2**attempt, 300)


def harvest(out: Path, sets=SETS, fetch=fetch_page, pause=time.sleep, attempts: int = 8) -> int:
    """Append every paper in `sets` to `out`. Progress is saved after each page."""
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_name(out.name + ".harvest.json")
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"done": [], "tokens": {}}
    seen: set[str] = set()
    columns = FIELDS
    if out.exists() and out.stat().st_size:
        with out.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            seen = {paper_id(row["url"]) for row in reader}
            columns = reader.fieldnames or FIELDS
    new_file = not (out.exists() and out.stat().st_size)

    with out.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for subject in sets:
            if subject in state["done"]:
                continue
            token, failures = state["tokens"].get(subject, ""), 0
            while True:
                try:
                    papers, token_next = parse_page(fetch(subject, token))
                except (OSError, ET.ParseError, ValueError) as error:
                    failures += 1
                    if "badResumptionToken" in str(error):
                        token = ""  # it expired: start this subject again, skipping what is saved
                    if failures >= attempts:
                        logger.warning("Giving up on %s for now: %s", subject, error)
                        break
                    pause(_retry_after(error, failures))
                    continue
                failures = 0
                for paper in papers:
                    key = paper_id(paper["url"])
                    if key not in seen:
                        seen.add(key)
                        writer.writerow(paper)
                handle.flush()
                logger.info("%s: %d papers so far", subject, len(seen))
                token = token_next
                state["tokens"][subject] = token
                if not token:
                    state["done"].append(subject)
                state_path.write_text(json.dumps(state), encoding="utf-8")
                if not token:
                    break
                pause(PAUSE_SECONDS)
    return len(seen)
