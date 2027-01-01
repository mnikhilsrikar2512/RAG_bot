# RAG Bot

A chatbot that answers questions from your own PDFs and names the pages it used. It finds the most relevant passages with semantic search, then a local LLM writes the answer from them. It runs fully on your machine, or uses Claude through an API key for better and faster answers.

This repo also replaces [Educational_RAG](https://github.com/mnikhilsrikar2512/Educational_RAG), which used the same PDFs and indexing code.

## How it works

1. `ingest.py` splits the PDFs in `docs/` into chunks and stores their embeddings in a FAISS index.
2. `rag.py` retrieves the four closest chunks for a question and sends them to the LLM.
3. `gradio_rag.py` (web) and `cli.py` (terminal) are two ways to chat with it. Follow-ups such as "elaborate" expand on your last question.

## Tech stack

Python, LangChain, FAISS, HuggingFace embeddings (`all-MiniLM-L6-v2`), Ollama or Claude, Gradio, Docker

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

You can add and remove PDFs in the web chat. If you change the files in `docs/` yourself, run `python ingest.py` again. Also run it once after updating from a version that did not show page numbers.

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

To answer with Claude instead of Ollama, set `ANTHROPIC_API_KEY`. `ANSWER_MODEL` picks the model, `claude-opus-5-6` by default.

## Logins

Without logins, the app is for one person on their own computer. To give each customer a private set of documents, add a login for each one. Restart the app after adding the first one:

```bash
python accounts.py add ana        # asks for a password, run again to reset it
python accounts.py plan ana pro   # new users start on the free plan
python accounts.py remove ana
```

Each user's PDFs and index are kept in `data/NAME/`. Rebuild one user's index with `python ingest.py NAME`. Put the app behind HTTPS before opening it to the internet, and never do that without logins.

Each plan limits questions per month and the number of documents. Set the plans in `PLANS` in `accounts.py`. Customers see what they have left and can change their password in the web chat. After 10 wrong passwords in 15 minutes, a login is refused until those 15 minutes have passed, even with the right password.

## Put it on a server

You need a Linux server with [Docker](https://docs.docker.com/engine/install/) and at least 2 GB of memory, a domain name pointing to it, ports 80 and 443 open, and an API key from the [Claude Console](https://platform.claude.com).

```bash
cp .env.example .env                                  # then fill in the key and your domain
docker compose up -d --build
docker compose exec app python accounts.py add ana    # your first customer
```

The site then runs at `https://YOUR-DOMAIN` and always asks for a login. Customers' files, logins and usage are in the `app_data` volume, so back that up. `docker compose down -v` deletes it.

PDFs are stored and indexed on your server. Each question, with the four matching passages, is sent to Anthropic, so say so in your privacy policy. The default model also keeps requests for 30 days.

## Tests

```bash
pip install pytest
python -m pytest
```
