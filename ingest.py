import os
import shutil
import sys
import zipfile
from threading import Lock
from xml.etree import ElementTree

from langchain_community.document_loaders import PyPDFium2Loader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from accounts import home_for
from rag import DB_PATH, get_db, get_embeddings

DOCS_PATH = "docs"
FILE_TYPES = (".pdf", ".docx", ".txt", ".md", ".csv")
MAX_DOCX_TEXT = 50_000_000
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

_write_lock = Lock()


def list_documents(home="."):
    folder = os.path.join(home, DOCS_PATH)
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(FILE_TYPES))


def read_docx(path):
    with zipfile.ZipFile(path) as z:
        # A small file can unpack to a huge one
        if z.getinfo("word/document.xml").file_size > MAX_DOCX_TEXT:
            raise ValueError("too large")
        root = ElementTree.fromstring(z.read("word/document.xml"))
    return "\n".join("".join(t.text or "" for t in p.iter(f"{WORD}t")) for p in root.iter(f"{WORD}p"))


def read_text(path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # older Windows files


def read_chunks(path, name):
    """Splits a file into chunks that remember its name and, for a PDF, their page."""
    kind = os.path.splitext(name)[1].lower()
    try:
        if kind == ".pdf":
            pages = PyPDFium2Loader(path).load()
        else:
            pages = [Document(page_content=read_docx(path) if kind == ".docx" else read_text(path))]
    except Exception as e:
        raise ValueError(f"{name} could not be read. It may be damaged or password protected.") from e
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    ).split_documents(pages)
    if not chunks:
        raise ValueError(f"{name} has no text. Scanned pages need text recognition (OCR) first.")
    for chunk in chunks:
        page = chunk.metadata.get("page")
        chunk.metadata = {"source": name, "page": None if page is None else page + 1}
    return chunks


def embed(chunks):
    texts = [c.page_content for c in chunks]
    return list(zip(texts, get_embeddings().embed_documents(texts))), [c.metadata for c in chunks]


def open_for_change(home):
    """A second copy to edit, while questions keep using the cached one until save()."""
    get_db(home)
    return get_db.__wrapped__(home)


def save(db, home):
    db.save_local(os.path.join(home, DB_PATH))
    get_db.cache_clear()


def forget(db, name):
    ids = [id for id, doc in db.docstore._dict.items() if doc.metadata["source"] == name]
    if ids:
        db.delete(ids)


def check_room(name, home, max_documents):
    names = list_documents(home)
    if max_documents is not None and name not in names and len(names) >= max_documents:
        raise ValueError(f"Your plan allows {max_documents} documents. Remove one before adding {name}.")


def add_document(path, home=".", max_documents=None):
    """Adds one file to the index, replacing an earlier one with the same name."""
    name = os.path.basename(path)
    if not name.lower().endswith(FILE_TYPES):
        raise ValueError(f"{name} cannot be read. Use one of these: {', '.join(FILE_TYPES)}.")
    check_room(name, home, max_documents)  # before the slow part
    vectors, metadatas = embed(read_chunks(path, name))
    with _write_lock:
        check_room(name, home, max_documents)  # another upload may have finished meanwhile
        db = open_for_change(home)
        if db:
            forget(db, name)
            db.add_embeddings(vectors, metadatas)
        else:
            db = FAISS.from_embeddings(vectors, get_embeddings(), metadatas)
        os.makedirs(os.path.join(home, DOCS_PATH), exist_ok=True)
        shutil.copyfile(path, os.path.join(home, DOCS_PATH, name))
        save(db, home)
    return name


def remove_document(name, home="."):
    if name not in list_documents(home):
        raise ValueError(f"There is no document called {name}.")
    with _write_lock:
        db = open_for_change(home)
        if db:
            forget(db, name)
            save(db, home)
        os.remove(os.path.join(home, DOCS_PATH, name))


def build_index(home="."):
    """Rebuilds the index from every file in the docs folder."""
    chunks = []
    for name in list_documents(home):
        try:
            chunks.extend(read_chunks(os.path.join(home, DOCS_PATH, name), name))
        except ValueError as e:
            print(f"Skipped: {e}")
    if not chunks:
        shutil.rmtree(os.path.join(home, DB_PATH), ignore_errors=True)
        get_db.cache_clear()
        print(f"No readable files in {os.path.join(home, DOCS_PATH)}.")
        return
    vectors, metadatas = embed(chunks)
    with _write_lock:
        save(FAISS.from_embeddings(vectors, get_embeddings(), metadatas), home)
    print(f"Indexed {len(chunks)} chunks.")


if __name__ == "__main__":
    build_index(home_for(sys.argv[1] if len(sys.argv) > 1 else None))
