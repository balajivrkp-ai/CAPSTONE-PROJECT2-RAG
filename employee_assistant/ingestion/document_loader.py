# employee_assistant/ingestion/document_loader.py
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_and_chunk_docs(folder_path, chunk_size=500, chunk_overlap=100):
    docs = []

    if os.path.isfile(folder_path):
        paths = [folder_path]
    elif os.path.isdir(folder_path):
        paths = [os.path.join(folder_path, file) for file in os.listdir(folder_path)]
    else:
        raise FileNotFoundError(
            f"Policy document location was not found: {folder_path}"
        )

    for path in paths:
        if path.endswith(".txt"):
            loader = TextLoader(path)
        elif path.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            continue

        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)

    print(f"✅ Loaded {len(docs)} docs → {len(chunks)} chunks")
    return chunks
