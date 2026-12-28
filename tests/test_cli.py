from dataclasses import replace

import pytest
from conftest import PAPERS, fake_embed, write_csv

from scholarscout import __main__ as cli
from scholarscout import config
from scholarscout.collect import unfinished
from scholarscout.library import build


@pytest.fixture
def settings(tmp_path):
    return replace(config.load(), data_dir=tmp_path / "data", csv_path=tmp_path / "papers.csv",
                   chat_model="chat", embed_model="fake-embed", gguf_path="", vector_store="local")


def test_missing_models_are_named_with_the_command_that_gets_them(monkeypatch, settings):
    monkeypatch.setattr(cli.Ollama, "installed", lambda self: {"fake-embed"})
    with pytest.raises(SystemExit, match="ollama pull chat"):
        cli.check_ollama(settings)


def test_installed_models_pass(monkeypatch, settings):
    monkeypatch.setattr(cli.Ollama, "installed", lambda self: {"fake-embed", "chat"})
    cli.check_ollama(settings)


def test_first_run_builds_the_index_from_an_existing_csv(monkeypatch, settings):
    write_csv(settings.csv_path, PAPERS)
    monkeypatch.setattr(cli.Ollama, "embed", lambda self, texts, kind="document": fake_embed(texts))
    assert len(cli.open_library(settings, 10)) == 3


def test_an_index_from_another_embedding_model_is_refused(settings):
    write_csv(settings.csv_path, PAPERS)
    build(settings.csv_path, settings.data_dir, fake_embed, "some-other-model")
    with pytest.raises(SystemExit, match="scholarscout build"):
        cli.open_library(settings, 10)


def test_an_unfinished_download_is_resumed_before_indexing(monkeypatch, settings):
    write_csv(settings.csv_path, PAPERS[:1])
    unfinished(settings.csv_path).touch()
    monkeypatch.setattr(cli.Ollama, "embed", lambda self, texts, kind="document": fake_embed(texts))
    monkeypatch.setattr(cli, "collect", lambda path, count: write_csv(path, PAPERS) or len(PAPERS))
    assert len(cli.open_library(settings, 3)) == 3


def test_being_offline_on_the_first_run_is_explained(monkeypatch, settings):
    monkeypatch.setattr(cli, "collect", lambda path, count: 0)
    with pytest.raises(SystemExit, match="Check your connection"):
        cli.open_library(settings, 3)


def test_the_time_left_ignores_papers_copied_in_an_instant(monkeypatch, capsys, settings):
    clock = [0.0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: clock[0])

    def fake_build(*args, progress, **kwargs):
        progress(0, 10_000)
        clock[0] = 1
        progress(8000, 10_000)  # copied from the old index
        for second in (70, 130):
            clock[0] = second
            progress(8000 + second, 10_000)  # one paper a second
        return 10_000

    monkeypatch.setattr(cli, "build", fake_build)
    cli.build_index(settings)
    assert capsys.readouterr().out.split("\r")[-1].split("about ")[1].startswith("31 minutes")
