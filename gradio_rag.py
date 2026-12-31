import gradio as gr

from rag import answer


def text_of(content):
    """Gradio 6 sends message content as a list of blocks, not a string."""
    if isinstance(content, str):
        return content
    return " ".join(block.get("text", "") for block in content)


def chat(message, history):
    history = history or []
    if not message.strip():
        return history, ""

    past = [text_of(m["content"]) for m in history if m["role"] == "user"]
    response = answer(message, past)

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return history, ""


with gr.Blocks(title="Educational RAG Bot") as demo:
    gr.Markdown("# 📚 Educational RAG Chatbot")

    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(placeholder="Ask from your documents...")
    clear = gr.Button("Clear")

    msg.submit(chat, [msg, chatbot], [chatbot, msg])
    clear.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    demo.launch()
