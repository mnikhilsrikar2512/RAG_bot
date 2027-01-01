import os

import gradio as gr

import accounts
from ingest import add_document, list_documents, remove_document
from rag import answer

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

    past = [text_of(m["content"]) for m in history if m["role"] == "user"]
    response = answer(message, past, accounts.home_for(request.username))

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history, ""


def show_documents(request: gr.Request):
    return gr.Dropdown(choices=list_documents(accounts.home_for(request.username)), value=None)


def upload(paths, request: gr.Request):
    for path in paths:
        try:
            gr.Info(f"Added {add_document(path, accounts.home_for(request.username))}")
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

    with gr.Row():
        documents = gr.Dropdown(label="Your documents", interactive=True)
        remove_button = gr.Button("Remove selected")
        upload_button = gr.UploadButton("Add PDFs", file_types=[".pdf"], file_count="multiple")

    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(placeholder="Ask from your documents...", max_length=MAX_QUESTION)
    clear = gr.Button("Clear")

    demo.load(show_documents, None, documents)
    upload_button.upload(upload, upload_button, documents)
    remove_button.click(remove, documents, documents)
    msg.submit(chat, [msg, chatbot], [chatbot, msg])
    clear.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    demo.launch(
        auth=accounts.check if accounts.load_users() else None,
        max_file_size=MAX_UPLOAD,
    )
