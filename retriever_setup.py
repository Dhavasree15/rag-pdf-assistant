"""
retriever_setup.py
--------------------
Builds a HYBRID retriever: semantic (Chroma vector) + keyword (BM25) search combined.
"""

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

VECTOR_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
PDF_FOLDER = "./data"
TOP_K = 3
SEMANTIC_WEIGHT = 0.5
KEYWORD_WEIGHT = 0.5


def load_and_chunk_pdfs():
    all_documents = []
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    for filename in pdf_files:
        filepath = os.path.join(PDF_FOLDER, filename)
        loader = PyPDFLoader(filepath)
        all_documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(all_documents)


def build_hybrid_retriever():
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

    chunks = load_and_chunk_pdfs()
    keyword_retriever = BM25Retriever.from_documents(chunks)
    keyword_retriever.k = TOP_K

    return EnsembleRetriever(
        retrievers=[semantic_retriever, keyword_retriever],
        weights=[SEMANTIC_WEIGHT, KEYWORD_WEIGHT],
    )
