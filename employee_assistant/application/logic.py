import os
import re
import shutil
from pathlib import Path

import yaml
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from employee_assistant.ingestion.document_loader import load_and_chunk_docs
from employee_assistant.retrieval.hybrid import HybridRetriever
from employee_assistant.retrieval.reranker import CrossEncoderReranker


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: str | os.PathLike = CONFIG_PATH) -> dict:
    with open(path, "r") as config_file:
        return yaml.safe_load(config_file)


def get_llm(config: dict):
    provider = config["llm"]["provider"]
    temperature = config["llm"]["temperature"]

    if provider == "openai":
        return ChatOpenAI(
            model=config["llm"]["model_openai"],
            temperature=temperature,
        )
    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=config["llm"]["model_gemini"],
            temperature=temperature,
        )
    raise ValueError("Provider must be one of: openai | gemini")


def unify_docs(docs_or_pairs):
    """Convert either Documents or (Document, score) pairs to Documents."""
    if not docs_or_pairs:
        return []
    if hasattr(docs_or_pairs[0], "page_content"):
        return docs_or_pairs
    return [doc for doc, _ in docs_or_pairs]


def make_context(docs, max_chars=3000):
    text = "\n\n---\n\n".join(doc.page_content.strip() for doc in docs)
    return text[:max_chars]


def is_greeting(question: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    greetings = {
        "hi",
        "hello",
        "hey",
        "greetings",
        "good morning",
        "good afternoon",
        "good evening",
        "hi there",
        "hello there",
        "hey there",
    }
    return normalized in greetings


def answer_with_context(llm, context: str, question: str, chat_history=None) -> str:
    if is_greeting(question):
        return "Hello! How can I help you with employee policies today?"

    prompt = [
        (
            "system",
            "Answer only using the provided context and conversation history. "
            "If the answer is not present, say: I couldn't find this information in the available documents.",
        ),
    ]

    for message in chat_history.messages if chat_history else []:
        prompt.append((message.type, message.content))

    prompt.append(("human", f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"))
    return llm.invoke(prompt).content.strip()


def trim_chat_history(chat_history: InMemoryChatMessageHistory, max_messages: int = 6):
    if len(chat_history.messages) > max_messages:
        chat_history.messages = chat_history.messages[-max_messages:]


def resolve_followup_query(llm, chat_history: InMemoryChatMessageHistory, question: str) -> str:
    if not chat_history.messages:
        return question

    prompt = [
        (
            "system",
            "Rewrite the latest question as a standalone search query. "
            "Use conversation history only to resolve references. "
            "Return only the rewritten query.",
        ),
    ]

    for message in chat_history.messages:
        prompt.append((message.type, message.content))
    prompt.append(("human", question))

    resolved = llm.invoke(prompt).content.strip()
    return resolved or question


def run_hybrid_reranked(
    query: str,
    hybrid: HybridRetriever,
    reranker: CrossEncoderReranker,
    llm,
    initial_k: int,
    final_k: int,
    chat_history=None,
):
    if is_greeting(query):
        return "Hello! How can I help you with employee policies today?", []

    hybrid_results = hybrid.retrieve(query, top_k=initial_k)
    candidates = unify_docs(hybrid_results)

    ranked_pairs = reranker.rerank(query, candidates, top_k=final_k)
    final_docs = [doc for doc, _ in ranked_pairs]

    context = make_context(final_docs, max_chars=3000)
    answer = answer_with_context(llm, context, query, chat_history)
    return answer, final_docs


def build_rag():
    config = load_config()
    policy_folder = PROJECT_ROOT / "data" / "raw" / "employee_policies"

    config["vectordb"]["faiss_openai"] = str(
        PROJECT_ROOT / "data" / "embeddings" / "faiss_employee_policies_openai"
    )
    config["vectordb"]["faiss_gemini"] = str(
        PROJECT_ROOT / "data" / "embeddings" / "faiss_employee_policies_gemini"
    )

    provider = config["llm"]["provider"].lower()
    config["llm"]["provider"] = provider
    index_key = "faiss_openai" if provider == "openai" else "faiss_gemini"
    index_path = config["vectordb"][index_key]

    chunks = load_and_chunk_docs(str(policy_folder))
    hybrid_retriever = HybridRetriever(chunks, config=config)

    return {
        "config": config,
        "provider": provider,
        "index_path": index_path,
        "hybrid_retriever": hybrid_retriever,
        "reranker": CrossEncoderReranker(config_path=str(CONFIG_PATH)),
        "llm": get_llm(config),
    }


def reset_active_faiss_index():
    provider = load_config()["llm"]["provider"].lower()
    index_path = PROJECT_ROOT / "data" / "embeddings" / f"faiss_employee_policies_{provider}"
    shutil.rmtree(index_path, ignore_errors=True)