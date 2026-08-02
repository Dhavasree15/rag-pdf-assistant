"""
ingest.py
----------
Builds the knowledge base: loads PDFs, chunks them, embeds them,
and stores everything in a local Chroma vector database.

Run this once (or whenever you add new PDFs):
    python3 ingest.py
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

PDF_FOLDER = "./data"
VECTOR_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def load_pdfs(folder_path):
    all_documents = []
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder '{folder_path}' not found.")
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith(".pdf")]
    if not pdf_files:
        raise ValueError(f"No PDF files found in '{folder_path}'. Add PDFs first.")
    for filename in pdf_files:
        filepath = os.path.join(folder_path, filename)
        print(f"Loading: {filename}")
        loader = PyPDFLoader(filepath)
        all_documents.extend(loader.load())
    print(f"\nLoaded {len(all_documents)} pages from {len(pdf_files)} PDF(s).")
    return all_documents


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


def build_vector_store(chunks):
    print("\nCreating embeddings and building vector store...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=VECTOR_DB_PATH,
    )
    print(f"Done! Vector store saved to '{VECTOR_DB_PATH}'")
    return vector_store


def main():
    documents = load_pdfs(PDF_FOLDER)
    chunks = chunk_documents(documents)
    build_vector_store(chunks)
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()
