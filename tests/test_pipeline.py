"""The optional Selenium scraper and the CSV cleaner."""

import pandas as pd

from scholarscout import clean, scrape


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


def test_submission_date_parsing():
    assert scrape.parse_date("Submitted 1 March, 2026".replace(",", "").replace("March", "Mar")) == "2026-03-01"
    assert scrape.parse_date("nonsense") == ""


def test_cleaning_creates_the_output_folder(tmp_path):
    from scholarscout.clean import main

    source = tmp_path / "papers.csv"
    words = " ".join(["graph"] * 30)
    source.write_text(f"url,title,abstract\nhttps://example.org/a,A paper,{words}\n", encoding="utf-8")
    output = tmp_path / "not" / "there" / "clean.csv"

    main([str(source), "--output", str(output), "--no-lang-detect"])

    assert output.exists()

