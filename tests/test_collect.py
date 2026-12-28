import csv

import pytest

from scholarscout.collect import collect, paper_id, parse_feed, unfinished

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <title>A  wrapped
      title</title>
    <summary> An abstract. </summary>
    <published>2024-01-02T10:00:00Z</published>
    <author><name>Asha Rao</name></author><author><name>Ravi Mehta</name></author>
    <arxiv:primary_category term="cs.CL"/>
  </entry>
</feed>"""


def test_a_feed_entry_becomes_a_row():
    assert parse_feed(FEED) == [
        {
            "url": "https://arxiv.org/abs/2401.00001v2",
            "title": "A wrapped title",
            "abstract": "An abstract.",
            "authors": "Asha Rao, Ravi Mehta",
            "published": "2024-01-02",
            "category": "cs.CL",
        }
    ]


def test_versions_are_one_paper():
    assert paper_id("https://arxiv.org/abs/2401.00001v3") == "2401.00001"


def fake_fetch(category, start):
    """Fifty papers per page, three pages per category."""
    if start >= 1500:
        return []
    return [
        {"url": f"https://arxiv.org/abs/{category}.{start + n}v1", "title": "t", "abstract": "a",
         "authors": "", "published": "2024-01-01", "category": category}
        for n in range(50)
    ]


def test_collect_reaches_the_total_and_resumes(tmp_path):
    out = tmp_path / "papers.csv"
    assert collect(out, 120, fetch=fake_fetch, pause=lambda _: None) == 120
    assert collect(out, 200, fetch=fake_fetch, pause=lambda _: None) == 200
    with out.open(encoding="utf-8", newline="") as handle:
        urls = [row["url"] for row in csv.DictReader(handle)]
    assert len(urls) == len(set(urls)) == 200


def test_a_failing_api_gives_up_instead_of_looping(tmp_path):
    def broken(category, start):
        raise OSError("offline")

    assert collect(tmp_path / "papers.csv", 10, fetch=broken, pause=lambda _: None) == 0


def test_an_interrupted_download_is_remembered_until_it_finishes(tmp_path):
    out = tmp_path / "papers.csv"

    def stop_after_one_page(category, start):
        if category != "cs.CL":  # the second category asked for
            raise KeyboardInterrupt
        return fake_fetch(category, start)

    with pytest.raises(KeyboardInterrupt):
        collect(out, 200, fetch=stop_after_one_page, pause=lambda _: None)
    assert unfinished(out).exists()

    assert collect(out, 200, fetch=fake_fetch, pause=lambda _: None) == 200
    assert not unfinished(out).exists()


def test_rows_follow_the_columns_already_in_the_file(tmp_path):
    out = tmp_path / "papers.csv"
    out.write_text("title,url,abstract,read_time\n", encoding="utf-8")
    collect(out, 3, fetch=fake_fetch, pause=lambda _: None)
    with out.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["title"] == "t" and row["url"].startswith("https://arxiv.org/abs/")
