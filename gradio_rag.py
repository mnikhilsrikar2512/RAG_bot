import logging
import os

import gradio as gr

import accounts
from ingest import add_document, list_documents, remove_document
from rag import answer, uses_claude

MAX_UPLOAD = "50mb"
MAX_QUESTION = 2000


def text_of(content):
    """Gradio 6 sends message content as a list of blocks, not a string."""
    if isinstance(content, str):
        return content
    return " ".join(block.get("text", "") for block in content)


def chat(message, history, request: gr.Request):
    history = history or []
    if not message.strip():
        return history, ""

    user = request.username
    try:
        accounts.count_question(user)
    except ValueError as e:
        gr.Warning(str(e))
        return history, message

    past = [text_of(m["content"]) for m in history if m["role"] == "user"]
    try:
        response = answer(message, past, accounts.home_for(user))
    except Exception:
        logging.exception("No answer")
        accounts.count_question(user, -1)
        gr.Warning("The answer could not be written. Please try again in a minute.")
        return history, message

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history, ""


def show_documents(request: gr.Request):
    return gr.Dropdown(choices=list_documents(accounts.home_for(request.username)), value=None)


def show_plan(request: gr.Request):
    """Shows what is left of the plan, and hides the account section without logins."""
    user = request.username
    if not user:
        return "", gr.Accordion(visible=False)
    plan, limits = accounts.plan_of(user)
    documents = len(list_documents(accounts.home_for(user)))
    return (
        f"**{plan.capitalize()} plan:** {accounts.questions_used(user)} of {limits['questions']} questions "
        f"used this month, {documents} of {limits['documents']} documents"
    ), gr.Accordion(visible=True)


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
        gr.Markdown("Answers are written by Claude. Your question and the matching parts of your "
                    "documents are sent to Anthropic for this.")
    plan_text = gr.Markdown()

    with gr.Row():
        documents = gr.Dropdown(label="Your documents", interactive=True)
        remove_button = gr.Button("Remove selected")
        upload_button = gr.UploadButton("Add PDFs", file_types=[".pdf"], file_count="multiple")

    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(label="Your question", placeholder="Ask from your documents...", max_length=MAX_QUESTION)
    clear = gr.Button("Clear")

    with gr.Accordion("Change password", open=False, visible=False) as account:
        old_password = gr.Textbox(label="Current password", type="password")
        new_password = gr.Textbox(label="New password (at least 10 characters)", type="password")
        password_button = gr.Button("Change password")

    plan_view = [plan_text, account]
    demo.load(show_documents, None, documents).then(show_plan, None, plan_view)
    upload_button.upload(upload, upload_button, documents).then(show_plan, None, plan_view)
    remove_button.click(remove, documents, documents).then(show_plan, None, plan_view)
    msg.submit(chat, [msg, chatbot], [chatbot, msg], concurrency_limit=10).then(show_plan, None, plan_view)
    password_button.click(change_password, [old_password, new_password], [old_password, new_password])
    clear.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    demo.launch(
        auth=accounts.check if accounts.load_users() or os.getenv("REQUIRE_LOGIN") else None,
        max_file_size=MAX_UPLOAD,
    )
