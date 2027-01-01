import os
from functools import lru_cache

import anthropic
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

DB_PATH = "vector_db"
MODEL = os.getenv("OLLAMA_MODEL", "mistral")
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "claude-opus-5-6")

FOLLOWUPS = {
    "elaborate", "elaborate it", "explain more",
    "tell me more", "expand", "continue",
}

NOT_FOUND = "I could not find this in the provided documents."
DECLINED = "This question could not be answered. Please try asking it another way."

PROMPT = """You answer questions about the user's documents.
Answer strictly from the provided context.
If the answer is not in the context, say:
"{not_found}"

Be clear and concise.

Context:
{context}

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
    response = get_claude().beta.messages.create(
        model=ANSWER_MODEL,
        max_tokens=8000,
        output_config={"effort": "low"},  # short answers from a few passages need little thinking
        messages=[{"role": "user", "content": prompt}],
        **extra,
    )
    if response.stop_reason == "refusal":
        return DECLINED
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise RuntimeError(f"Claude returned no text (stop reason: {response.stop_reason})")
    return text


def generate(prompt):
    """Uses Claude when an API key is set, and otherwise the local Ollama model."""
    return ask_claude(prompt) if uses_claude() else get_llm().invoke(prompt).content.strip()


def resolve_question(message, past_questions):
    """Turn a follow-up such as "elaborate" into a question about the last real one."""
    if message.lower().strip() in FOLLOWUPS:
        for question in reversed(past_questions):
            if question.lower().strip() not in FOLLOWUPS:
                return f"Explain in more detail: {question}"
    return message


def list_sources(docs):
    """One line naming each file and its pages, such as "notes.pdf (pages 3, 7)"."""
    pages = {}
    for d in docs:
        pages.setdefault(d.metadata["source"], set()).add(d.metadata["page"])
    return "Sources: " + "; ".join(
        f"{name} ({'page' if len(p) == 1 else 'pages'} {', '.join(map(str, sorted(p)))})"
        for name, p in pages.items()
    )


def answer(message, past_questions=(), home="."):
    db = get_db(home)
    if db is None or not db.index.ntotal:
        return "There are no documents yet. Add a PDF first."
    question = resolve_question(message, past_questions)
    docs = db.similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = PROMPT.format(not_found=NOT_FOUND, context=context, question=question)
    reply = generate(prompt)
    if NOT_FOUND in reply or reply == DECLINED:
        return reply
    return f"{reply}\n\n{list_sources(docs)}"
