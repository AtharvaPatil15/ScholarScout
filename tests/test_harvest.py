import csv
import json
import urllib.error

from scholarscout.collect import paper_id
from scholarscout.harvest import harvest, parse_page

RECORD = """<record><metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
<id>{id}</id><created>2025-02-03</created>
<authors><author><keyname>Rao</keyname><forenames>Asha</forenames></author></authors>
<title>A  title</title><categories>cs.CR cs.DC</categories><abstract> Ledgers. </abstract>
</arXiv></metadata></record>"""


def page(ids, token=""):
    records = "".join(RECORD.format(id=i) for i in ids)
    return (
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords>'
        f"{records}<resumptionToken>{token}</resumptionToken></ListRecords></OAI-PMH>"
    ).encode()


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_record_becomes_a_row():
    papers, token = parse_page(page(["2502.00001"], "next"))
    assert token == "next"
    assert papers == [
        {
            "url": "https://arxiv.org/abs/2502.00001",
            "title": "A title",
            "abstract": "Ledgers.",
            "authors": "Asha Rao",
            "published": "2025-02-03",
            "category": "cs.CR",
        }
    ]


def test_old_identifiers_keep_their_archive_name():
    assert paper_id("https://arxiv.org/abs/solv-int/9901001v2") == "solv-int/9901001"
    assert paper_id("https://arxiv.org/abs/quant-ph/0101001") == "quant-ph/0101001"


def test_pages_are_followed_and_saved_once_each(tmp_path):
    pages = {("cs", ""): page(["1", "2"], "t"), ("cs", "t"): page(["2", "3"]), ("stat", ""): page(["3", "4"])}
    out = tmp_path / "p.csv"
    assert harvest(out, ["cs", "stat"], fetch=lambda s, t: pages[s, t], pause=lambda _: None) == 4
    assert [r["url"][-1] for r in rows(out)] == ["1", "2", "3", "4"]


def test_a_busy_server_is_waited_for_and_a_stopped_run_resumes(tmp_path):
    out, waits, asked = tmp_path / "p.csv", [], []

    def fetch(subject, token):
        asked.append(token)
        if token == "":
            return page(["1"], "t")
        raise urllib.error.HTTPError("u", 503, "busy", {"Retry-After": "7"}, None)

    assert harvest(out, ["cs"], fetch=fetch, pause=waits.append, attempts=3) == 1
    assert 7 in waits
    state = json.loads((tmp_path / "p.csv.harvest.json").read_text())
    assert state == {"done": [], "tokens": {"cs": "t"}}

    asked.clear()
    assert harvest(out, ["cs"], fetch=lambda s, t: asked.append(t) or page(["5"]), pause=waits.append) == 2
    assert asked == ["t"]
