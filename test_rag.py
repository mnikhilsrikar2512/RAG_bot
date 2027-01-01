import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import accounts
import gradio_rag
import ingest
import rag
from gradio_rag import text_of


def test_followup_uses_last_real_question():
    past = ["What is a heap?", "elaborate"]
    assert rag.resolve_question("Tell me more", past) == "Explain in more detail: What is a heap?"


def test_followup_without_history_and_normal_question_are_unchanged():
    assert rag.resolve_question("elaborate", []) == "elaborate"
    assert rag.resolve_question("What is AI?", ["What is a heap?"]) == "What is AI?"


def write_pdf(path, *pages):
    """Writes a small PDF with one line of text on each page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    data, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode()
    start = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    data += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF".encode()
    path.write_bytes(data)
    return str(path)


@pytest.fixture
def prompts(tmp_path, monkeypatch):
    """A temporary project folder with fake models. Returns the prompts sent to the LLM."""
    monkeypatch.chdir(tmp_path)
    sent = []
    llm = SimpleNamespace(invoke=lambda p: sent.append(p) or SimpleNamespace(content=" ok "))
    embeddings = DeterministicFakeEmbedding(size=8)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(rag, "get_llm", lambda: llm)
    monkeypatch.setattr(rag, "get_embeddings", lambda: embeddings)
    monkeypatch.setattr(ingest, "get_embeddings", lambda: embeddings)
    rag.get_db.cache_clear()
    yield sent
    rag.get_db.cache_clear()


def test_answer_uses_the_document_and_names_its_pages(prompts, tmp_path):
    ingest.add_document(write_pdf(tmp_path / "notes.pdf", "Heaps are trees", "Graphs have edges"))
    assert rag.answer("What is a heap?") == "ok\n\nSources: notes.pdf (pages 1, 2)"
    assert "Heaps are trees" in prompts[0]


def test_users_only_see_their_own_documents(prompts, tmp_path):
    ana, ben = accounts.home_for("ana"), accounts.home_for("ben")
    ingest.add_document(write_pdf(tmp_path / "ana.pdf", "Salary of Ana"), ana)
    assert "no documents yet" in rag.answer("salary", home=ben)
    ingest.add_document(write_pdf(tmp_path / "ben.pdf", "Recipe of Ben"), ben)
    rag.answer("salary", home=ben)
    assert len(prompts) == 1 and "Salary" not in prompts[0]
    assert ingest.list_documents(ben) == ["ben.pdf"]
    with pytest.raises(ValueError):
        ingest.remove_document("../../ana/docs/ana.pdf", ben)


def test_replacing_and_removing_a_document_forgets_its_text(prompts, tmp_path):
    ingest.add_document(write_pdf(tmp_path / "a.pdf", "Old text"))
    ingest.add_document(write_pdf(tmp_path / "a.pdf", "New text"))
    rag.answer("text?")
    assert "New text" in prompts[0] and "Old text" not in prompts[0]
    ingest.remove_document("a.pdf")
    assert "no documents yet" in rag.answer("text?")
    assert ingest.list_documents() == []


def test_unreadable_files_are_refused_and_not_kept(prompts, tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "notes.txt").write_text("hello")
    for path in (tmp_path / "broken.pdf", tmp_path / "notes.txt", write_pdf(tmp_path / "scan.pdf", "")):
        with pytest.raises(ValueError):
            ingest.add_document(str(path))
    assert ingest.list_documents() == []


def test_build_index_skips_bad_files(prompts, tmp_path):
    (tmp_path / "docs").mkdir()
    write_pdf(tmp_path / "docs" / "good.pdf", "Good text")
    (tmp_path / "docs" / "bad.pdf").write_bytes(b"not a pdf")
    ingest.build_index()
    assert rag.answer("text?").endswith("Sources: good.pdf (page 1)")


def test_login(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(accounts, "_failures", {})
    accounts.add_user("ana", "a long password")
    assert accounts.check("ana", "a long password")
    assert not accounts.check("ana", "wrong password")
    assert not accounts.check("nobody", "a long password")
    assert "a long password" not in (tmp_path / "data" / "users.json").read_text()
    for name, password in (("../ana", "a long password"), ("Ana", "a long password"), ("ben", "short")):
        with pytest.raises(ValueError):
            accounts.add_user(name, password)
    accounts.remove_user("ana")
    assert not accounts.check("ana", "a long password")


def test_text_of_reads_gradio_blocks_and_strings():
    assert text_of([{"type": "text", "text": "hello"}]) == "hello"
    assert text_of("hello") == "hello"


@pytest.fixture
def ana(prompts, monkeypatch):
    """A customer on a tiny free plan, as the web chat sees them."""
    monkeypatch.setattr(accounts, "PLANS", {"free": {"questions": 2, "documents": 1},
                                            "pro": {"questions": 9, "documents": 9}})
    monkeypatch.setattr(accounts, "_failures", {})
    monkeypatch.setattr(gradio_rag.gr, "Warning", lambda text: None)
    accounts.add_user("ana", "a long password")
    return SimpleNamespace(username="ana")


def test_question_limit_stops_the_llm_until_the_plan_or_month_changes(ana, prompts, tmp_path, monkeypatch):
    ingest.add_document(write_pdf(tmp_path / "a.pdf", "Text"), accounts.home_for("ana"))
    history = []
    for _ in range(3):
        history, box = gradio_rag.chat("text?", history, ana)
    assert len(prompts) == 2 and len(history) == 4
    assert box == "text?"  # the refused question is not lost
    accounts.set_plan("ana", "pro")
    gradio_rag.chat("text?", [], ana)
    assert len(prompts) == 3
    accounts.set_plan("ana", "free")
    monkeypatch.setattr(accounts.time, "strftime", lambda f: "2099-01")
    gradio_rag.chat("text?", [], ana)
    assert len(prompts) == 4


def test_failed_answer_is_not_charged(ana, monkeypatch):
    def fail(*args):
        raise ConnectionError
    monkeypatch.setattr(gradio_rag, "answer", fail)
    assert gradio_rag.chat("text?", [], ana) == ([], "text?")
    assert accounts.questions_used("ana") == 0


def test_document_limit_allows_replacing_but_not_adding(ana, tmp_path):
    home = accounts.home_for("ana")
    ingest.add_document(write_pdf(tmp_path / "a.pdf", "Text"), home, 1)
    ingest.add_document(write_pdf(tmp_path / "a.pdf", "Newer text"), home, 1)
    with pytest.raises(ValueError, match="allows 1"):
        ingest.add_document(write_pdf(tmp_path / "b.pdf", "Text"), home, 1)


def test_changing_the_password_keeps_the_plan(ana):
    accounts.set_plan("ana", "pro")
    with pytest.raises(ValueError):
        accounts.change_password("ana", "wrong password", "another long one")
    accounts.change_password("ana", "a long password", "another long one")
    assert accounts.check("ana", "another long one") and not accounts.check("ana", "a long password")
    assert accounts.plan_of("ana")[0] == "pro"


def test_guessing_locks_the_login_for_a_while(ana, monkeypatch):
    for _ in range(accounts.MAX_FAILURES):
        assert not accounts.check("ana", "wrong password")
    assert not accounts.check("ana", "a long password")
    later = accounts.time.time() + accounts.LOCK_SECONDS + 1
    monkeypatch.setattr(accounts.time, "time", lambda: later)
    assert accounts.check("ana", "a long password")


def test_without_logins_nothing_is_limited(prompts):
    gradio_rag.chat("text?", [], SimpleNamespace(username=None))
    assert accounts.plan_of(None) is None


@pytest.mark.parametrize("model, has_fallback", [("claude-opus-5-6", True), ("claude-haiku-5-5", False)])
def test_api_key_switches_to_claude(prompts, tmp_path, monkeypatch, model, has_fallback):
    """Goes through the real SDK, with the network replaced."""
    replies = [
        {"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                                {"type": "text", "text": "From Claude"}]},
        {"stop_reason": "refusal", "content": []},
        {"stop_reason": "max_tokens", "content": []},
    ]
    sent = []

    class FakeClaude(BaseHTTPRequestHandler):
        def do_POST(self):
            sent.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"id": "m", "type": "message", "role": "assistant", "model": model,
                               "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
                               **replies.pop(0)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), FakeClaude)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(rag, "ANSWER_MODEL", model)
    rag.get_claude.cache_clear()
    try:
        ingest.add_document(write_pdf(tmp_path / "a.pdf", "Heaps are trees"))
        assert rag.answer("heap?") == "From Claude\n\nSources: a.pdf (page 1)"
        assert rag.answer("heap?") == rag.DECLINED
        with pytest.raises(RuntimeError):
            rag.answer("heap?")
    finally:
        rag.get_claude.cache_clear()
        server.shutdown()
        server.server_close()
    assert prompts == []  # the local model was not used
    assert sent[0]["model"] == model and "Heaps are trees" in sent[0]["messages"][0]["content"]
    assert ("fallbacks" in sent[0]) == has_fallback
