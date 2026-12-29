from types import SimpleNamespace

import pytest
from conftest import PAPERS, fake_embed, write_csv

from scholarscout import library as library_module
from scholarscout.library import Library, build, read_papers
from scholarscout.models import ModelError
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
    assert len(list(read_papers(tmp_path / "p.csv"))) == 2
    assert build(tmp_path / "p.csv", tmp_path / "data", fake_embed, "fake-embed") == 1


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


def test_a_large_collection_is_narrowed_by_bits_and_still_finds_the_paper(tmp_path, monkeypatch):
    monkeypatch.setattr(library_module, "EXACT_LIMIT", 2)
    monkeypatch.setattr(library_module, "RESCORE", 2)
    write_csv(tmp_path / "p.csv", PAPERS)
    build(tmp_path / "p.csv", tmp_path / "data", fake_embed, "fake-embed")
    big = Library(tmp_path / "data")
    assert big._codes is not None
    assert big.by_meaning(fake_embed(["protein"])[0], limit=1) == [(2, pytest.approx(1.0))]
    assert big.search("protein folding", fake_embed(["protein"])[0], k=1)[0].arxiv_id == "2401.00002"
    assert big.by_words("protein vision federated attention")  # common words are thinned, not all lost


def test_an_interrupted_build_continues_where_it_stopped(tmp_path):
    # Progress is saved every four batches, so stop after the fifth of six.
    many = [(f"2401.1000{n}", f"Vision paper {n}", "A study.") for n in range(6)]
    write_csv(tmp_path / "p.csv", many)
    asked = []

    def stops_after_five(texts):
        if len(asked) == 5:
            raise KeyboardInterrupt
        asked.append(texts)
        return fake_embed(texts)

    with pytest.raises(KeyboardInterrupt):
        build(tmp_path / "p.csv", tmp_path / "data", stops_after_five, "fake-embed", batch=1)

    rest = []
    build(tmp_path / "p.csv", tmp_path / "data", lambda t: rest.extend(t) or fake_embed(t), "fake-embed", batch=1)
    assert len(rest) == 2  # only what was left after the last save
    assert len(Library(tmp_path / "data")) == 6


def test_building_waits_out_a_model_that_restarts():
    calls = []

    def flaky(texts):
        calls.append(texts)
        if len(calls) < 3:
            raise ModelError("restarting")
        return fake_embed(texts)

    assert library_module._embed_patiently(flaky, ["protein"], pause=lambda _: None) == fake_embed(["protein"])


def test_adding_papers_embeds_only_the_new_ones(tmp_path):
    write_csv(tmp_path / "p.csv", PAPERS[:2])
    build(tmp_path / "p.csv", tmp_path / "data", fake_embed, "fake-embed")
    write_csv(tmp_path / "p.csv", PAPERS)
    sent = []
    build(tmp_path / "p.csv", tmp_path / "data", lambda t: sent.extend(t) or fake_embed(t), "fake-embed")
    assert [s.split("\n")[0] for s in sent] == [PAPERS[2][1]]
    grown = Library(tmp_path / "data")
    assert len(grown) == 3
    assert grown.by_meaning(fake_embed(["protein"])[0], limit=1) == [(2, pytest.approx(1.0))]


def test_another_model_or_a_changed_abstract_is_embedded_again(tmp_path):
    def embedded(rows, model):
        write_csv(tmp_path / "p.csv", rows)
        sent: list[str] = []

        def embed(texts):
            sent.extend(texts)
            return fake_embed(texts)

        build(tmp_path / "p.csv", tmp_path / "data", embed, model)
        return len(sent)

    changed = [(*PAPERS[0][:2], "Rewritten."), *PAPERS[1:]]
    assert embedded(PAPERS, "fake-embed") == 3
    assert embedded(PAPERS, "other-model") == 3
    assert embedded(changed, "other-model") == 1
