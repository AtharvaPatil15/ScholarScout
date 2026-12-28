import pytest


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
    assert "quantum physics" in assistant.intro()
