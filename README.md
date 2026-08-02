# RAG PDF Assistant

A fully local Retrieval-Augmented Generation (RAG) system that answers questions about your PDF documents. No cloud APIs, no data leaves your machine.

## Features

- Hybrid retrieval: combines semantic (vector) search with BM25 keyword search using an ensemble retriever, so both conceptual questions and exact-term queries (names, acronyms, numbers) are handled well
- Fully local LLM: runs Llama 3.1 via Ollama, no OpenAI or API costs, works offline
- Source citations: every answer shows exactly which document and page it came from
- Custom evaluation suite: measures retrieval accuracy, answer accuracy, and response latency against a test set
- Clean chat UI: built with Streamlit, markdown-formatted responses

## Architecture

The pipeline works in these stages:

1. PDF documents are loaded and split into overlapping chunks
2. Each chunk is embedded using the nomic-embed-text model via Ollama and stored in a Chroma vector database
3. The same chunks are also indexed with BM25 for keyword-based search
4. At query time, a hybrid retriever combines results from both the vector store and BM25 index
5. Retrieved chunks are passed as context to Llama 3.1 via Ollama, which generates a grounded answer
6. The Streamlit UI displays the answer along with the exact source document and page it came from

## Tech Stack

- LLM and Embeddings: Ollama (Llama 3.1, nomic-embed-text)
- Orchestration: LangChain
- Vector Database: ChromaDB
- Keyword Search: rank_bm25
- UI: Streamlit
- Language: Python 3.11

## Setup

### Prerequisites

- Python 3.11 or higher
- Ollama installed from ollama.com

### Installation

Clone the repo and enter the project folder.

Pull the required models:

    ollama pull llama3.1
    ollama pull nomic-embed-text

Set up the Python environment:

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Add your PDFs to the data folder, then build the vector store:

    python3 ingest.py

Run the app:

    streamlit run app.py

## Evaluation

Run the evaluation suite to measure retrieval accuracy, answer accuracy, and latency:

    python3 evaluate.py

Edit the test cases in eval_sets to evaluate against your own documents.

## Project Structure

- app.py: Streamlit UI
- ingest.py: PDF ingestion pipeline (loading, chunking, embedding)
- retriever_setup.py: hybrid retriever combining semantic and keyword search
- evaluate.py: evaluation script
- eval_sets: test cases for evaluation
- data: PDF documents, not tracked in git
- requirements.txt: Python dependencies

## Future Improvements

- Multi-document support with source filtering
- Docker containerization for deployment
- Support for additional file types such as DOCX and TXT
- Fine-tuned re-ranking model for improved retrieval precision

---

Built as a learning project to explore production RAG architecture: hybrid retrieval, local LLM serving, and evaluation methodology.
