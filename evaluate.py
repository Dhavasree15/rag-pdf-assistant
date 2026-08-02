import time
from retriever_setup import build_hybrid_retriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from eval_sets.dhava_resu_tests import test_cases

LLM_MODEL = "llama3.1"

PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer using ONLY the information in the context above.
- If the context doesn't contain enough information to answer, say "I don't have enough information to answer that."
- Be concise and direct.

Answer:"""


def format_docs_for_context(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def run_evaluation():
    print("Loading retriever and LLM...")
    retriever = build_hybrid_retriever()
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()

    retrieval_hits = 0
    answer_hits = 0
    latencies = []

    for i, case in enumerate(test_cases, start=1):
        question = case["question"]
        expected_keywords = case["expected_keywords"]
        start_time = time.time()

        docs = retriever.invoke(question)
        context = format_docs_for_context(docs)
        retrieved_text_lower = context.lower()
        retrieval_hit = any(kw.lower() in retrieved_text_lower for kw in expected_keywords)
        if retrieval_hit:
            retrieval_hits += 1

        answer = chain.invoke({"context": context, "question": question})
        elapsed = time.time() - start_time
        latencies.append(elapsed)

        answer_lower = answer.lower()
        answer_hit = any(kw.lower() in answer_lower for kw in expected_keywords)
        if answer_hit:
            answer_hits += 1

        print(f"[Test {i}] {question}")
        status_r = "PASS" if retrieval_hit else "FAIL"
        status_a = "PASS" if answer_hit else "FAIL"
        print(f"  Retrieval: {status_r} | Answer: {status_a} | Time: {elapsed:.2f}s")

    total = len(test_cases)
    print("=" * 50)
    print(f"Retrieval Accuracy: {retrieval_hits}/{total}")
    print(f"Answer Accuracy: {answer_hits}/{total}")
    print(f"Avg Response Time: {sum(latencies)/len(latencies):.2f}s")


if __name__ == "__main__":
    run_evaluation()
