import pytest

from scholarscout.find import FindError


def run(assistant, message, history=None, paper_id=None):
    events = list(assistant.reply(message, history, paper_id))
    text = "".join(e.get("text", "") for e in events)
    sources = [s for e in events if e["type"] == "sources" for s in e["sources"]]
    return text, sources


def test_a_greeting_needs_no_model_or_search(assistant, model):
    text, sources = run(assistant, "Hello!")
    assert "3 arXiv papers" in text and not sources and not model.calls


def test_an_answer_comes_with_its_numbered_sources(assistant, model):
    text, sources = run(assistant, "What is federated learning?")
    assert text == "An answer [1]."
    assert sources[0]["title"] == "Federated learning on phones"
    prompt = model.calls[-1][-1]["content"]
    assert "[1] Federated learning on phones (2024-01-01)" in prompt


def test_papers_far_below_the_best_match_are_not_cited(assistant, model):
    _, sources = run(assistant, "What is federated learning?")
    assert [s["title"] for s in sources] == ["Federated learning on phones"]


def test_nothing_relevant_means_no_answer_is_made_up(assistant, model):
    text, sources = run(assistant, "How do I bake bread?")
    assert "won't guess" in text and not sources and not model.calls


def test_a_follow_up_is_rewritten_before_searching(assistant, model):
    model.replies = [["How are vision transformers evaluated?"], ["On images [1]."]]
    history = [{"role": "user", "content": "Tell me about vision transformers"},
               {"role": "assistant", "content": "They use attention [1]."}]

    text, sources = run(assistant, "how are they evaluated?", history)

    assert sources[0]["title"] == "Vision transformers"
    assert "Question: How are vision transformers evaluated?" in model.calls[1][-1]["content"]


def test_asking_about_one_paper_uses_only_that_paper(assistant, model):
    _, sources = run(assistant, "What is the main idea?", paper_id=2)
    assert [s["title"] for s in sources] == ["Protein folding with graphs"]


def test_an_unknown_paper_is_refused(assistant):
    text, sources = run(assistant, "Summarise it", paper_id=99)
    assert "couldn't find" in text and not sources


def test_old_citation_numbers_are_not_sent_back_to_the_model(assistant, model):
    model.replies = [["vision transformers evaluation"], ["On images [1]."]]
    history = [{"role": "assistant", "content": "Attention helps [2][3], see [1, 4]."}]

    run(assistant, "how is it evaluated?", history)

    assert model.calls[1][1]["content"] == "Attention helps, see."


@pytest.mark.parametrize("message", ["How many papers do you have?", "what do you cover", "Who are you?"])
def test_questions_about_the_assistant_need_no_search(assistant, model, message):
    text, sources = run(assistant, message)
    assert "3 arXiv papers" in text and not sources and not model.calls


def test_the_introduction_names_what_the_collection_covers(assistant):
    assert "retrieval" in assistant.intro()
    assistant.library.meta["categories"] = ["cs.CR", "quant-ph"]
    assert "quantum" not in assistant.intro()  # a few cross-listed papers are not coverage
    assistant.library.meta["papers"] = 1_200_000
    assert "quantum physics" in assistant.intro()


FOUND = [
    {"url": "https://arxiv.org/abs/2601.00009v1", "title": "Protein design today", "abstract": "Protein work.",
     "authors": "A, B, C", "published": "2026-01-01", "category": "q-bio.BM"},
    {"url": "https://arxiv.org/abs/2601.00010v1", "title": "Unrelated", "abstract": "Cooking.",
     "authors": "D", "published": "2026-01-01", "category": "cs.HC"},
]


def offers(events):
    return [e for e in events if e["type"] == "offer"]


def test_a_refusal_offers_to_search_arxiv(assistant, model):
    events = list(assistant.reply("how do volcanoes erupt?"))
    assert offers(events) == [{"type": "offer", "query": "how do volcanoes erupt?", "refused": True, "searched": False}]


def test_an_answer_also_offers_more(assistant):
    assert offers(assistant.reply("federated learning"))[0]["refused"] is False


def test_searching_arxiv_answers_from_the_close_matches_only(assistant):
    assistant.find = lambda question: FOUND
    events = list(assistant.reply("protein design", live=True))
    sources = events[0]["sources"]
    assert [s["title"] for s in sources] == ["Protein design today"]
    assert sources[0]["id"] == 0 and sources[0]["arxiv_id"] == "2601.00009"
    assert not offers(events)


def test_when_arxiv_has_nothing_it_points_elsewhere(assistant):
    assistant.find = lambda question: []
    events = list(assistant.reply("medieval poetry", live=True))
    assert offers(events)[0]["searched"] is True and all(e["type"] != "sources" for e in events)


def test_being_offline_is_explained(assistant):
    def offline(question):
        raise FindError("no network")

    assistant.find = offline
    events = list(assistant.reply("protein design", live=True))
    assert "couldn't reach arXiv" in events[0]["text"] and offers(events)[0]["searched"] is False
