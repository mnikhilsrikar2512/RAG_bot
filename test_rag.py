from types import SimpleNamespace

import rag
from gradio_rag import text_of


def test_followup_uses_last_real_question():
    past = ["What is a heap?", "elaborate"]
    assert rag.resolve_question("Tell me more", past) == "Explain in more detail: What is a heap?"


def test_followup_without_history_and_normal_question_are_unchanged():
    assert rag.resolve_question("elaborate", []) == "elaborate"
    assert rag.resolve_question("What is AI?", ["What is a heap?"]) == "What is AI?"


def test_answer_sends_whole_chunks_to_the_model(monkeypatch):
    chunk = "x" * 790 + "THE END"
    prompts = []
    retriever = SimpleNamespace(invoke=lambda q: [SimpleNamespace(page_content=chunk)])
    llm = SimpleNamespace(invoke=lambda p: prompts.append(p) or SimpleNamespace(content=" ok "))
    monkeypatch.setattr(rag, "get_retriever", lambda: retriever)
    monkeypatch.setattr(rag, "get_llm", lambda: llm)

    assert rag.answer("What is AI?") == "ok"
    assert chunk in prompts[0]


def test_text_of_reads_gradio_blocks_and_strings():
    assert text_of([{"type": "text", "text": "hello"}]) == "hello"
    assert text_of("hello") == "hello"
