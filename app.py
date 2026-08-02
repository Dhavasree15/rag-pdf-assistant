"""
app.py
-------
Streamlit UI for the RAG system.
Hybrid retrieval (semantic + keyword), formatted answers, cited sources.
Slate/charcoal theme with a blue accent.

Run with: streamlit run app.py
"""

import streamlit as st
import os
import re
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
- When listing multiple items or categories, use proper markdown formatting: put each category on its own line as a bullet point (starting with "- "), with a blank line between the intro sentence and the list.

Answer:"""


@st.cache_resource
def load_retriever():
    return build_hybrid_retriever()


@st.cache_resource
def load_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0)


def format_docs_for_context(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def force_markdown_formatting(text):
    """
    Safety net: if the LLM outputs 'Category: item, item Category2: item'
    all on one line instead of proper markdown, insert line breaks before
    each bold category label so it always renders as a clean list.
    """
    text = re.sub(r'(?<!^)(?<!\n)(\*\*[A-Za-z /]+:\*\*)', r'\n\n\1', text)
    return text


def get_answer(question, retriever, llm):
    docs = retriever.invoke(question)
    context = format_docs_for_context(docs)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    raw_answer = chain.invoke({"context": context, "question": question})
    formatted_answer = force_markdown_formatting(raw_answer)
    return formatted_answer, docs


# ---------- Page setup ----------
st.set_page_config(page_title="RAG Assistant", page_icon="🤖", layout="wide")

st.markdown("""
    <style>
    .stApp {
        background: #101114;
    }
    .main .block-container {
        max-width: 820px;
        padding-top: 2.5rem;
    }
    h1 {
        color: #ECEDEE !important;
        font-weight: 600 !important;
        font-size: 1.9rem !important;
        letter-spacing: -0.02em;
    }
    [data-testid="stCaptionContainer"] {
        color: #8A8F98 !important;
    }
    [data-testid="stChatMessage"] {
        border-radius: 10px;
        border: 1px solid #22242A;
        background: #16171B;
        padding: 0.85rem 1.25rem;
        margin-bottom: 0.6rem;
    }
    [data-testid="stSidebar"] {
        background: #0B0C0E;
        border-right: 1px solid #22242A;
    }
    [data-testid="stSidebar"] h3 {
        color: #5B9BD5 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stButton button {
        border-radius: 8px;
        border: 1px solid #2A2D34;
        background: #16171B;
        color: #ECEDEE;
        transition: all 0.15s ease;
    }
    .stButton button:hover {
        border-color: #5B9BD5;
        color: #5B9BD5;
    }
    [data-testid="stExpander"] {
        border-radius: 8px;
        border: 1px solid #22242A;
        background: #16171B;
    }
    [data-testid="stChatInput"] textarea {
        background: #16171B !important;
        border: 1px solid #22242A !important;
        color: #ECEDEE !important;
    }
    [data-testid="stChatMessage"] ul, [data-testid="stChatMessage"] ol {
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
        padding-left: 1.4rem;
    }
    [data-testid="stChatMessage"] li {
        margin-bottom: 0.4rem;
        line-height: 1.6;
        color: #D4D6D9;
    }
    [data-testid="stChatMessage"] p {
        margin-bottom: 0.6rem;
        line-height: 1.6;
        color: #D4D6D9;
    }
    [data-testid="stChatMessage"] strong {
        color: #5B9BD5;
    }
    </style>
""", unsafe_allow_html=True)

st.title("RAG Assistant")
st.caption("Ask questions about your documents — powered by a fully local LLM, with hybrid search and cited sources")

with st.sidebar:
    st.subheader("Documents")
    if os.path.exists(PDF_FOLDER):
        pdfs = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
        if pdfs:
            for pdf in pdfs:
                st.markdown(f"— {pdf}")
        else:
            st.info("No PDFs found in `data/` folder.")

    st.divider()
    st.subheader("System")
    st.markdown(f"**Model:** `{LLM_MODEL}`")
    st.markdown("**Retrieval:** Hybrid (semantic + keyword)")
    st.markdown("**Mode:** 100% local")

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("View sources"):
                for i, doc in enumerate(msg["sources"], start=1):
                    source = os.path.basename(doc.metadata.get("source", "unknown"))
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**[{i}] {source}, Page {page}**")
                    st.text(doc.page_content[:300] + "...")

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    retriever = load_retriever()
    llm = load_llm()

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            full_answer, sources = get_answer(question, retriever, llm)
        st.markdown(full_answer)
        with st.expander("View sources"):
            for i, doc in enumerate(sources, start=1):
                source = os.path.basename(doc.metadata.get("source", "unknown"))
                page = doc.metadata.get("page", "?")
                st.markdown(f"**[{i}] {source}, Page {page}**")
                st.text(doc.page_content[:300] + "...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": sources
    })
