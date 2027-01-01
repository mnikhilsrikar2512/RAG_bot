import logging
import os

import gradio as gr
import uvicorn
from fastapi import FastAPI

import accounts
import share
from ingest import FILE_TYPES, add_document, list_documents, remove_document
from rag import list_unanswered, stream_answer, uses_claude

MAX_UPLOAD = "50mb"
MAX_QUESTION = 2000


def text_of(content):
    """Gradio 6 sends message content as a list of blocks, not a string."""
    if isinstance(content, str):
        return content
    return " ".join(block.get("text", "") for block in content)


def chat(message, history, request: gr.Request):
    """Shows the answer while it is being written."""
    history = history or []
    if not message.strip():
        yield history, ""
        return

    user = request.username
    try:
        accounts.count_question(user)
    except ValueError as e:
        gr.Warning(str(e))
        yield history, message
        return

    past = [{"role": m["role"], "content": text_of(m["content"])} for m in history]
    asked = history + [{"role": "user", "content": message}]
    yield asked, ""
    try:
        for reply in stream_answer(message, past, accounts.home_for(user)):
            yield asked + [{"role": "assistant", "content": reply}], ""
    except Exception:
        logging.exception("No answer")
        accounts.count_question(user, -1)
        gr.Warning("The answer could not be written. Please try again in a minute.")
        yield history, message


def show_unanswered(request: gr.Request):
    return [[u["date"], u["question"]] for u in list_unanswered(accounts.home_for(request.username))]


def show_share(request: gr.Request):
    """The address of the public page and the code that puts it on a website."""
    token = accounts.load_users().get(request.username, {}).get("share")
    if not token:
        return gr.Textbox(visible=False), gr.Textbox(visible=False)
    url = f"{request.headers.get('origin') or ''}/share/{token}"
    code = f'<iframe src="{url}" title="Ask a question" style="width:100%;height:600px;border:0"></iframe>'
    return gr.Textbox(url, visible=True), gr.Textbox(code, visible=True)


def turn_share_on(request: gr.Request):
    if request.username:
        accounts.set_share(request.username, True)
    return show_share(request)


def turn_share_off(request: gr.Request):
    if request.username:
        accounts.set_share(request.username, False)
    return show_share(request)


def show_documents(request: gr.Request):
    return gr.Dropdown(choices=list_documents(accounts.home_for(request.username)), value=None)


def show_plan(request: gr.Request):
    """Shows what is left of the plan, and hides the account section without logins."""
    user = request.username
    if not user:
        return "", gr.Accordion(visible=False), gr.Accordion(visible=False)
    plan, limits = accounts.plan_of(user)
    documents = len(list_documents(accounts.home_for(user)))
    return (
        f"**{plan.capitalize()} plan:** {accounts.questions_used(user)} of {limits['questions']} questions "
        f"used this month, {documents} of {limits['documents']} documents"
    ), gr.Accordion(visible=True), gr.Accordion(visible=True)


def change_password(old, new, request: gr.Request):
    try:
        if request.username:
            accounts.change_password(request.username, old, new)
            gr.Info("Your password is changed.")
    except ValueError as e:
        gr.Warning(str(e))
    return "", ""


def upload(paths, request: gr.Request):
    plan = accounts.plan_of(request.username)
    limit = plan[1]["documents"] if plan else None
    for path in paths:
        try:
            gr.Info(f"Added {add_document(path, accounts.home_for(request.username), limit)}")
        except ValueError as e:
            gr.Warning(str(e))
        finally:
            os.remove(path)  # Gradio's own copy
    return show_documents(request)


def remove(name, request: gr.Request):
    if name:
        remove_document(name, accounts.home_for(request.username))
    return show_documents(request)


with gr.Blocks(title="RAG Bot") as demo:
    gr.Markdown("# 📚 Ask your documents")

    if uses_claude():
        gr.Markdown("Answers are written by Claude. Your question, the recent conversation and the matching "
                    "parts of your documents are sent to Anthropic for this.")
    plan_text = gr.Markdown()

    with gr.Row():
        documents = gr.Dropdown(label="Your documents", interactive=True)
        remove_button = gr.Button("Remove selected")
        upload_button = gr.UploadButton("Add files", file_types=list(FILE_TYPES), file_count="multiple")

    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(label="Your question", placeholder="Ask from your documents...", max_length=MAX_QUESTION)
    clear = gr.Button("Clear")

    with gr.Accordion("Questions your documents could not answer", open=False):
        gr.Markdown("Add a document that covers these, and the next person gets an answer.")
        unanswered = gr.Dataframe(headers=["Date", "Question"], interactive=False)

    with gr.Accordion("Chat page for your website", open=False, visible=False) as sharing:
        gr.Markdown("Anyone with the address can ask questions, without a login, and the answers can include "
                    "text from **all** your documents. Their questions count towards your plan.")
        with gr.Row():
            share_on = gr.Button("Create a new address")
            share_off = gr.Button("Turn off")
        share_url = gr.Textbox(label="Address", visible=False, buttons=["copy"])
        share_code = gr.Textbox(label="Code for your website", visible=False, buttons=["copy"])

    with gr.Accordion("Change password", open=False, visible=False) as account:
        old_password = gr.Textbox(label="Current password", type="password")
        new_password = gr.Textbox(label="New password (at least 10 characters)", type="password")
        password_button = gr.Button("Change password")

    plan_view = [plan_text, account, sharing]
    share_view = [share_url, share_code]
    demo.load(show_documents, None, documents).then(show_plan, None, plan_view)
    demo.load(show_unanswered, None, unanswered)
    demo.load(show_share, None, share_view)
    share_on.click(turn_share_on, None, share_view)
    share_off.click(turn_share_off, None, share_view)
    upload_button.upload(upload, upload_button, documents).then(show_plan, None, plan_view)
    remove_button.click(remove, documents, documents).then(show_plan, None, plan_view)
    msg.submit(chat, [msg, chatbot], [chatbot, msg], concurrency_limit=10).then(
        show_plan, None, plan_view).then(show_unanswered, None, unanswered)
    password_button.click(change_password, [old_password, new_password], [old_password, new_password])
    clear.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(share.router)
    gr.mount_gradio_app(
        app, demo, path="/",
        auth=accounts.check if accounts.load_users() or os.getenv("REQUIRE_LOGIN") else None,
        max_file_size=MAX_UPLOAD,
    )
    uvicorn.run(
        app,
        host=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
