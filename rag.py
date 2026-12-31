import os
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

DB_PATH = "vector_db"
MODEL = os.getenv("OLLAMA_MODEL", "mistral")

FOLLOWUPS = {
    "elaborate", "elaborate it", "explain more",
    "tell me more", "expand", "continue",
}

PROMPT = """You are an educational assistant.
Answer strictly from the provided context.
If the answer is not in the context, say:
"I could not find this in the provided documents."

Use a clear, conversational tone and end with a clear conclusion.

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


@lru_cache
def get_retriever():
    # The index is a pickle: only load one that ingest.py built on this machine.
    db = FAISS.load_local(
        DB_PATH, get_embeddings(), allow_dangerous_deserialization=True
    )
    return db.as_retriever(search_kwargs={"k": 4})


@lru_cache
def get_llm():
    return ChatOllama(model=MODEL, temperature=0)


def resolve_question(message, past_questions):
    """Turn a follow-up such as "elaborate" into a question about the last real one."""
    if message.lower().strip() in FOLLOWUPS:
        for question in reversed(past_questions):
            if question.lower().strip() not in FOLLOWUPS:
                return f"Explain in more detail: {question}"
    return message


def answer(message, past_questions=()):
    question = resolve_question(message, past_questions)
    docs = get_retriever().invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = PROMPT.format(context=context, question=question)
    return get_llm().invoke(prompt).content.strip()
