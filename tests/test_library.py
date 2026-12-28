from types import SimpleNamespace

import pytest
from conftest import PAPERS, fake_embed, write_csv

from scholarscout.library import Library, build, read_papers
from scholarscout.pinecone_store import PineconeLibrary, push


def test_search_puts_the_matching_paper_first(library):
    found = library.search("federated training", fake_embed(["federated training"])[0], k=2)
    assert found[0].arxiv_id == "2401.00001"
    assert found[0].url == "https://arxiv.org/abs/2401.00001v1"
    assert found[0].score == pytest.approx(1.0)


def test_word_search_survives_punctuation_and_empty_input(library):
    assert library.by_words('protein "AND (') == [2]
    assert library.by_words("?! the of") == []


def test_word_search_matches_other_forms_of_a_word(library):
    assert 1 in library.by_words("trained model")


def test_duplicates_and_empty_rows_are_dropped(tmp_path):
    write_csv(tmp_path / "p.csv", [PAPERS[0], PAPERS[0], ("2401.00009", "No abstract", "")])
    assert len(read_papers(tmp_path / "p.csv")) == 1


def test_a_missing_index_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="scholarscout build"):
        Library(tmp_path)


def test_rebuilding_replaces_the_index(tmp_path, library):
    write_csv(tmp_path / "one.csv", PAPERS[:1])
    build(tmp_path / "one.csv", tmp_path / "data", fake_embed, "fake-embed")
    assert len(Library(tmp_path / "data")) == 1


def test_pinecone_holds_the_vectors_and_answers_by_meaning(tmp_path, library):
    stored = []

    class Index:
        def upsert(self, vectors):
            stored.extend(vectors)

        def query(self, vector, top_k):
            return SimpleNamespace(matches=[SimpleNamespace(id="2", score=0.9)])

    assert push(library, Index()) == 3
    assert [v["id"] for v in stored] == ["1", "2", "3"]
    assert PineconeLibrary(tmp_path / "data", Index()).by_meaning([0, 1, 0, 0]) == [(2, 0.9)]
