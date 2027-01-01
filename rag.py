import json
import os
import time
from functools import lru_cache

import anthropic
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

DB_PATH = "vector_db"
MODEL = os.getenv("OLLAMA_MODEL", "mistral")
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "claude-opus-5-6")

NOT_FOUND = "I could not find this in the provided documents."
SOURCES = "Sources: "
DECLINED = "This question could not be answered. Please try asking it another way."

PROMPT = """You answer questions about the user's documents.
Answer strictly from the provided context.
If the answer is not in the context, say:
"{not_found}"
Use the conversation only to understand what the question refers to.

Be clear and concise.

Context:
{context}

Conversation so far:
{conversation}

Question:
{question}

Answer:
"""


@lru_cache
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# shortcut: every index in use stays in memory, move to a vector database past a few hundred users
@lru_cache(maxsize=None)
def get_db(home="."):
    path = os.path.join(home, DB_PATH)
    if not os.path.exists(os.path.join(path, "index.faiss")):
        return None
    # The index is a pickle: only load one that ingest.py built on this machine.
    return FAISS.load_local(path, get_embeddings(), allow_dangerous_deserialization=True)


@lru_cache
def get_llm():
    return ChatOllama(model=MODEL, temperature=0)


@lru_cache
def get_claude():
    return anthropic.Anthropic(timeout=120)


def uses_claude():
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def ask_claude(prompt):
    extra = {}
    if "haiku" not in ANSWER_MODEL:  # Haiku has no fallback model
        # If a safety check wrongly declines a question, another model answers it
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    with get_claude().beta.messages.stream(
        model=ANSWER_MODEL,
        max_tokens=8000,
        output_config={"effort": "low"},  # short answers from a few passages need little thinking
        messages=[{"role": "user", "content": prompt}],
        **extra,
    ) as stream:
        written = ""
        for piece in stream.text_stream:
            written += piece
            yield written
        response = stream.get_final_message()
    if response.stop_reason == "refusal":
        yield DECLINED
        return
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise RuntimeError(f"Claude returned no text (stop reason: {response.stop_reason})")
    yield text


def generate(prompt):
    """Yields the answer so far as it is written, by Claude when an API key is set or else by Ollama."""
    if uses_claude():
        yield from ask_claude(prompt)
        return
    written = ""
    for piece in get_llm().stream(prompt):
        written += piece.content
        yield written.strip()


def list_sources(docs):
    """One line naming each file and its pages, such as "notes.pdf (pages 3, 7)"."""
    pages = {}
    for d in docs:
        pages.setdefault(d.metadata["source"], set()).add(d.metadata.get("page"))
    names = []
    for name, found in pages.items():
        found = sorted(p for p in found if p)  # only PDFs have pages
        label = f" ({'page' if len(found) == 1 else 'pages'} {', '.join(map(str, found))})" if found else ""
        names.append(name + label)
    return SOURCES + "; ".join(names)


def find_passages(db, question, history):
    docs = db.similarity_search(question, k=4)
    asked = [t["content"] for t in history if t["role"] == "user"]
    if asked:
        # "How much does it cost?" only finds the right passages together with the question before it
        docs = docs[:3] + db.similarity_search(f"{asked[-1]}\n{question}", k=3)
    return list({d.page_content: d for d in docs}.values())


def unanswered_path(home):
    return os.path.join(home, "unanswered.jsonl")


def note_unanswered(question, home):
    with open(unanswered_path(home), "a", encoding="utf-8") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%d"), "question": question}) + "\n")


def list_unanswered(home="."):
    """The latest questions the documents had no answer for, newest first."""
    if not os.path.exists(unanswered_path(home)):
        return []
    with open(unanswered_path(home), encoding="utf-8") as f:
        return [json.loads(line) for line in f][:-51:-1]


def stream_answer(question, history=(), home="."):
    """Yields the answer so far. `history` holds earlier {"role", "content"} turns, oldest first."""
    db = get_db(home)
    if db is None or not db.index.ntotal:
        yield "There are no documents yet. Add one first."
        return
    history = list(history)[-6:]
    docs = find_passages(db, question, history)
    conversation = "\n".join(f"{t['role']}: {t['content'].split(SOURCES)[0][:1500]}" for t in history)
    prompt = PROMPT.format(
        not_found=NOT_FOUND,
        context="\n\n".join(d.page_content for d in docs),
        conversation=conversation or "(none)",
        question=question,
    )
    reply = ""
    for reply in generate(prompt):
        yield reply
    if NOT_FOUND in reply:
        note_unanswered(question, home)
    elif reply != DECLINED:
        yield f"{reply}\n\n{list_sources(docs)}"


def answer(question, history=(), home="."):
    """Returns the finished answer."""
    *_, last = stream_answer(question, history, home)
    return last
