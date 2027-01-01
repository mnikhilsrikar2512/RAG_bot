"""A public chat page for each customer's visitors, at /share/TOKEN. It needs no login."""
import logging
import time
from threading import Lock

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import accounts
from rag import answer

MAX_PER_HOUR = 30  # questions from one visitor address

router = APIRouter()
_lock = Lock()
_visits = {}


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=20_000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field([], max_length=6)


def owner_of(token):
    name = accounts.find_share(token)
    if not name:
        raise HTTPException(404, "This chat is not available.")
    return name


def limit_visitor(address):
    now = time.time()
    with _lock:
        for a in [a for a, times in _visits.items() if times[-1] < now - 3600]:
            del _visits[a]
        recent = [t for t in _visits.get(address, []) if t > now - 3600]
        if len(recent) >= MAX_PER_HOUR:
            raise HTTPException(429, "You have asked a lot of questions. Please try again in an hour.")
        _visits[address] = recent + [now]


@router.get("/share/{token}", response_class=HTMLResponse)
def page(token: str):
    owner_of(token)
    return PAGE


@router.post("/share/{token}/ask")
def ask(token: str, body: Question, request: Request):
    name = owner_of(token)
    limit_visitor(request.client.host if request.client else "")
    try:
        accounts.count_question(name)
    except ValueError:
        raise HTTPException(503, "This chat cannot answer more questions this month.")
    try:
        return {"answer": answer(body.question, [t.model_dump() for t in body.history], accounts.home_for(name))}
    except Exception:
        logging.exception("No answer")
        accounts.count_question(name, -1)
        raise HTTPException(503, "The answer could not be written. Please try again in a minute.")


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Ask a question</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { margin: 0; height: 100dvh; display: flex; flex-direction: column; font: 16px/1.5 system-ui, sans-serif; }
  #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  #chat p { margin: 0; padding: 10px 14px; border-radius: 12px; max-width: 85%; white-space: pre-wrap; overflow-wrap: anywhere; }
  .user { align-self: flex-end; background: #1d4ed8; color: #fff; }
  .assistant { align-self: flex-start; background: light-dark(#eef0f3, #2b2f36); }
  form { display: flex; gap: 8px; padding: 12px 16px; border-top: 1px solid light-dark(#d5d9e0, #3a3f47); }
  input, button { font: inherit; padding: 10px 14px; border-radius: 8px; border: 1px solid light-dark(#8a919c, #6b7280); }
  input { flex: 1; min-width: 0; }
  button { background: #1d4ed8; color: #fff; border-color: #1d4ed8; cursor: pointer; }
  button:disabled { opacity: .6; cursor: default; }
  small { padding: 0 16px 10px; color: light-dark(#565d68, #a5acb8); }
</style>
</head>
<body>
<div id="chat" role="log" aria-live="polite"><p class="assistant">Hello! What would you like to know?</p></div>
<form id="form">
  <input id="question" aria-label="Your question" placeholder="Type your question" maxlength="2000" autocomplete="off" required>
  <button id="send">Send</button>
</form>
<small>Answers are written by AI and can be wrong.</small>
<script>
  const chat = document.getElementById('chat'), box = document.getElementById('question');
  const send = document.getElementById('send'), turns = [];
  function show(role, text) {
    const p = document.createElement('p');
    p.className = role;
    p.textContent = text;
    chat.append(p);
    chat.scrollTop = chat.scrollHeight;
    return p;
  }
  document.getElementById('form').addEventListener('submit', async event => {
    event.preventDefault();
    const question = box.value.trim();
    if (!question || send.disabled) return;
    send.disabled = true;
    box.value = '';
    show('user', question);
    const reply = show('assistant', 'Looking it up...');
    try {
      const response = await fetch(location.pathname.replace(/\\/$/, '') + '/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question, history: turns.slice(-6)})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Please try again.');
      reply.textContent = data.answer;
      turns.push({role: 'user', content: question}, {role: 'assistant', content: data.answer.slice(0, 20000)});
    } catch (error) {
      reply.textContent = error instanceof SyntaxError || error instanceof TypeError
        ? 'There was a connection problem. Please try again.' : error.message;
      box.value = question;
    }
    chat.scrollTop = chat.scrollHeight;
    send.disabled = false;
    box.focus();
  });
</script>
</body>
</html>
"""
