import pandas as pd
import pytest

import clean_arxiv_csv as clean
import embed_chunks_to_pinecone as embed
import scrape_arxiv_selenium as scrape


def test_chunks_overlap_and_cover_the_text():
    text = "".join(chr(97 + i % 26) for i in range(100))
    chunks = embed.chunk_text(text, chunk_size=40, overlap=10)
    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[0] + "".join(chunk[10:] for chunk in chunks[1:]) == text


@pytest.mark.parametrize("overlap", [40, 50, -1])
def test_an_overlap_that_cannot_advance_is_refused(overlap):
    with pytest.raises(ValueError):
        embed.chunk_text("x" * 100, chunk_size=40, overlap=overlap)


def test_cleaning_keeps_real_parentheticals():
    cleaned = clean.clean_text_pipeline("Large language models (LLMs) [music] work [3, 4].")
    assert cleaned == "Large language models (LLMs) work ."


def test_clean_script_end_to_end(tmp_path):
    source, output = tmp_path / "in.csv", tmp_path / "out.csv"
    abstract = "We study retrieval augmented generation (RAG) " * 6
    row = {"url": "http://arxiv.org/abs/1", "title": "T", "abstract": abstract, "authors": "A; B"}
    pd.DataFrame([row, row]).to_csv(source, index=False)
    clean.main([str(source), "--output", str(output)])
    result = pd.read_csv(output)
    assert len(result) == 1
    assert result.authors[0] == "A, B"
    assert "(RAG)" in result.text[0]


def test_vectors_carry_the_text_and_source():
    model = type("Model", (), {"encode": lambda self, chunks, **_: [[0.5]] * len(chunks)})()
    row = pd.Series({"title": "T", "url": "u", "text": "y" * 100, "original_row_index": 4})
    vectors = embed.row_vectors(row, 0, model, chunk_size=60, overlap=10)
    assert [v["id"] for v in vectors] == ["4_chunk_0", "4_chunk_1"]
    assert vectors[0]["metadata"]["url"] == "u"


def test_submission_date_parsing():
    assert scrape.parse_date("Submitted 1 March, 2026".replace(",", "").replace("March", "Mar")) == "2026-03-01"
    assert scrape.parse_date("nonsense") == ""


def test_cleaning_creates_the_output_folder(tmp_path):
    from clean_arxiv_csv import main

    source = tmp_path / "papers.csv"
    words = " ".join(["graph"] * 30)
    source.write_text(f"url,title,abstract\nhttps://example.org/a,A paper,{words}\n", encoding="utf-8")
    output = tmp_path / "not" / "there" / "clean.csv"

    main([str(source), "--output", str(output), "--no-lang-detect"])

    assert output.exists()

