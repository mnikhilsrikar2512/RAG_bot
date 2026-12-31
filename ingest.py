from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

from rag import DB_PATH, get_embeddings

DOCS_PATH = "docs"

def load_documents():
    docs = []
    for file in os.listdir(DOCS_PATH):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DOCS_PATH, file))
            docs.extend(loader.load())
    return docs

def build_index():
    documents = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    db = FAISS.from_documents(chunks, get_embeddings())
    db.save_local(DB_PATH)

    print(f"Indexed {len(chunks)} chunks from {len(documents)} pages.")

if __name__ == "__main__":
    build_index()
