# RAG Bot

A chatbot that answers questions from your own documents and names the files and pages it used. Use it alone on your computer, or run it on a server where each customer has a login, private documents and a chat page for their own website.

## Features

- **Reads your files:** PDF, Word, text, Markdown and CSV, added and removed in the web chat (up to 50 MB each)
- **Shows its sources:** every answer ends with the files and PDF pages that were searched
- **Real conversations:** answers appear as they are written, and follow-up questions use the conversation so far
- **Your choice of AI:** a local model through Ollama, or Claude through an API key
- **Many languages:** ask in Hindi, Hinglish, Telugu, Tamil, English and more, whatever language the documents are in
- **Logins and plans:** private documents for each customer, with monthly question and document limits
- **Chat page for a website:** customers put the chat on their own site with one line of code
- **Unanswered questions:** a list of what the documents could not answer, so you know what to add

Good answers in Indian languages need Claude or a strong local model. Small local models often reply in English. PDFs in Indian scripts can come out with extra spaces inside words, so add a Word or text version when you have one.

Scanned PDFs need text recognition (OCR) first, and password-protected files are refused.

## Run it on your computer

Install Python 3.10 or newer and [Ollama](https://ollama.com), start Ollama, then:

```bash
git clone https://github.com/mnikhilsrikar2512/RAG_bot.git
cd RAG_bot
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
ollama pull mistral
python ingest.py              # reads the files in docs/
python gradio_rag.py          # web chat at http://127.0.0.1:7860
```

`python cli.py` is the same chat in the terminal. If you change the files in `docs/` yourself, or update from a version with an older index, run `python ingest.py` again.

## Put it on a server

You need a Linux server with [Docker](https://docs.docker.com/engine/install/) and at least 2 GB of memory, a domain name pointing to it, ports 80 and 443 open, and an API key from the [Claude Console](https://platform.claude.com).

```bash
git clone https://github.com/mnikhilsrikar2512/RAG_bot.git
cd RAG_bot
cp .env.example .env                                  # then fill in the key and your domain
docker compose up -d --build
docker compose exec app python accounts.py add ana    # your first customer
```

The site then runs at `https://YOUR-DOMAIN`. Everything except the chat pages that customers turn on needs a login.

- **Backups:** customers' files, logins and usage are in the `app_data` volume. `docker compose down -v` deletes it.
- **Privacy:** files are stored and indexed on your server. Each question, the recent conversation and the matching passages are sent to Anthropic, so say so in your privacy policy. The default model also keeps requests for 30 days.

## Customers and plans

```bash
python accounts.py add ana        # asks for a password, run again to reset it
python accounts.py plan ana pro   # new users start on the free plan
python accounts.py remove ana     # their files stay in data/ana until you delete them
```

On a server, put `docker compose exec app` in front of each command. On your computer, restart the app after adding the first login.

| Plan | Questions a month | Documents |
|---|---|---|
| free | 50 | 3 |
| pro | 1,000 | 50 |

These are examples to change in `PLANS` in `accounts.py`. Customers see what they have left and can change their own password. After 10 wrong passwords in 15 minutes, a login is refused until those 15 minutes have passed, even with the right password.

There is no online payment, sign-up or password reset by email yet.

## Chat page for a website

A logged-in customer opens "Chat page for your website" to get a secret address and the code for their site. It is off until they turn it on.

- Visitors need no login, and can ask up to 30 questions an hour each (`MAX_PER_HOUR` in `share.py`).
- Their questions count towards the customer's plan.
- Answers can include text from **any** of that customer's documents, so they should only upload what visitors may read.
- "Create a new address" or "Turn off" closes the old address at once.

## Settings

| Variable | What it does | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Answers with Claude instead of Ollama | not set |
| `ANSWER_MODEL` | The Claude model | `claude-opus-5-6` |
| `OLLAMA_MODEL` | The local model, such as the smaller `phi3:mini`. Pull it first | `mistral` |
| `REQUIRE_LOGIN` | Asks for a login even before any exist. Always on in Docker | not set |
| `SITE_ADDRESS` | Your domain, in `.env` on a server | none |

## How it works

1. `ingest.py` splits files into chunks and stores their embeddings in a FAISS index, one for each user.
2. `rag.py` finds the closest chunks for a question and has the AI answer only from them.
3. `gradio_rag.py` is the web chat, `cli.py` the terminal chat, and `share.py` the page for visitors.
4. `accounts.py` keeps logins, plans and usage in `data/`.

Built with Python, LangChain, FAISS, `multilingual-e5-small` embeddings, Ollama or Claude, Gradio, FastAPI, Docker and Caddy.

## Tests

The tests need no AI model or API key:

```bash
pip install pytest
python -m pytest
```

## Sample documents

The PDFs in `docs/` are other authors' course material, for trying the app only. *Introduction to Theoretical Computer Science* (Boaz Barak) and *Programming in Standard ML* (Robert Harper) are licensed for non-commercial use, and no licence was found in the other three. Do not use them in a paid product. The Docker version leaves them out.

This repo replaces [Educational_RAG](https://github.com/mnikhilsrikar2512/Educational_RAG), which is archived.
