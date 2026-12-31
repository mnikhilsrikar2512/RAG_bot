# RAG Bot

A chatbot that answers questions from your own PDFs. It finds the most relevant passages with semantic search, then a local LLM writes the answer from them. Everything runs on your machine, with no API keys.

This repo also replaces [Educational_RAG](https://github.com/mnikhilsrikar2512/Educational_RAG), which used the same PDFs and indexing code.

## How it works

1. `ingest.py` splits the PDFs in `docs/` into chunks and stores their embeddings in a FAISS index.
2. `rag.py` retrieves the four closest chunks for a question and sends them to the LLM.
3. `gradio_rag.py` (web) and `cli.py` (terminal) are two ways to chat with it. Follow-ups such as "elaborate" expand on your last question.

## Tech stack

Python, LangChain, FAISS, HuggingFace embeddings (`all-MiniLM-L6-v2`), Ollama, Gradio

## Setup

Install [Ollama](https://ollama.com) and start it, then:

```bash
git clone https://github.com/mnikhilsrikar2512/RAG_bot.git
cd RAG_bot
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
ollama pull mistral
python ingest.py
```

Run `python ingest.py` again whenever you change the files in `docs/`.

## Run

```bash
python gradio_rag.py   # web chat at http://127.0.0.1:7860
python cli.py          # terminal chat, "exit" to quit
```

To use another Ollama model, such as the smaller `phi3:mini`, pull it and set `OLLAMA_MODEL`:

```bash
ollama pull phi3:mini
OLLAMA_MODEL=phi3:mini python gradio_rag.py
```

## Tests

```bash
pip install pytest
python -m pytest
```
