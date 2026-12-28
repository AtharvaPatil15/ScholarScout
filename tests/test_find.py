import pytest

from scholarscout.find import FindError, key_words, search_arxiv


def feed(*ids):
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{i}v1</id><title>T{i}</title><summary>S</summary>"
        "<published>2026-01-01T00:00:00Z</published></entry>"
        for i in ids
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode()


def test_only_the_telling_words_are_sent():
    assert key_words("How do the blockchains work?") == ["blockchains"]


def test_any_of_the_words_is_tried_when_all_of_them_find_little():
    asked = []

    def fetch(query):
        asked.append(query)
        return feed("1") if " AND " in query else feed("1", "2")

    papers = search_arxiv("quantum blockchain", fetch=fetch)
    assert asked == ['all:"quantum" AND all:"blockchain"', 'all:"quantum" OR all:"blockchain"']
    assert [p["title"] for p in papers] == ["T1", "T2"]


def test_nothing_is_sent_for_a_question_without_words():
    assert search_arxiv("how is it?", fetch=None) == []


def test_network_trouble_is_reported():
    def fetch(query):
        raise OSError("down")

    with pytest.raises(FindError):
        search_arxiv("quantum", fetch=fetch)
