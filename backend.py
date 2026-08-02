"""
backend.py
-----------
FastAPI backend exposing the RAG pipeline as a web API.
Run with: uvicorn backend:app --reload --port 8000
"""

import os
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from retriever_setup import build_hybrid_retriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

LLM_MODEL = "llama3.1"
PDF_FOLDER = "./data"

PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer using ONLY the information in the context above.
- If the context doesn't contain enough information to answer, say "I don't have enough information to answer that."
- Be concise and direct.

Answer:"""

app = FastAPI(title="RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading retriever and LLM...")
retriever = build_hybrid_retriever()
llm = ChatOllama(model=LLM_MODEL, temperature=0)
prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
chain = prompt | llm | StrOutputParser()
print("Ready.")


class ChatRequest(BaseModel):
    question: str


def format_docs_for_context(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def format_sources(docs):
    sources = []
    for doc in docs:
        sources.append({
            "source": os.path.basename(doc.metadata.get("source", "unknown")),
            "page": doc.metadata.get("page", "?"),
            "snippet": doc.page_content[:300],
        })
    return sources


@app.get("/api/documents")
def list_documents():
    if not os.path.exists(PDF_FOLDER):
        return {"documents": []}
    pdfs = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    return {"documents": pdfs}


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question

    def event_stream():
        docs = retriever.invoke(question)
        context = format_docs_for_context(docs)
        sources = format_sources(docs)

        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        for token in chain.stream({"context": context, "question": question}):
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/")
def health_check():
    return {"status": "RAG API is running"}
