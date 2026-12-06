"""Retrieve relevant chunks via hybrid search and generate answers with Groq + LangChain."""

import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import DEFAULT_GROQ_MODEL, TOP_K
from src.ingest import get_vector_store
from src.prompts import CONDENSE_QUESTION_PROMPT, RAG_PROMPT

load_dotenv()


def format_page_label(metadata: dict) -> str:
    """Format a chunk's page metadata as a human-readable label."""
    page = metadata.get("page")
    if isinstance(page, int):
        return f"Page {page + 1}"
    page_label = metadata.get("page_label")
    if page_label is not None:
        return f"Page {page_label}"
    return "Page N/A"


def format_docs(docs: list[Document]) -> str:
    """Format retrieved chunks for inclusion in the LLM context prompt."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page_str = format_page_label(doc.metadata)
        parts.append(f"[{i}] ({source} | {page_str})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def format_sources_markdown(docs: list[Document]) -> str:
    """Format retrieved chunks with filename and page citations for the Streamlit UI."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page_str = format_page_label(doc.metadata)
        parts.append(f"**[{i}] `{source}` — {page_str}**\n\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def get_llm(model_name: str | None = None) -> ChatGroq:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your free key from "
            "https://console.groq.com/keys"
        )
    model = model_name or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    return ChatGroq(model=model, temperature=0.2, groq_api_key=api_key)


def get_all_stored_documents(store: Chroma) -> list[Document]:
    """Reconstruct Document objects from Chroma for BM25 keyword indexing."""
    data = store.get(include=["documents", "metadatas"])
    texts = data.get("documents") or []
    metadatas = data.get("metadatas") or [{} for _ in texts]
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
        if text
    ]


def get_retriever(store: Chroma, top_k: int = TOP_K) -> EnsembleRetriever:
    """Combine Chroma vector similarity and BM25 keyword search (0.5 / 0.5 weights)."""
    stored_docs = get_all_stored_documents(store)
    if not stored_docs:
        raise ValueError(
            "Knowledge base is empty. Upload files or rebuild from sample docs first."
        )

    chroma_retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    bm25_retriever = BM25Retriever.from_documents(stored_docs)
    bm25_retriever.k = top_k

    return EnsembleRetriever(
        retrievers=[chroma_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )


def format_chat_history(chat_history: list[dict], max_messages: int = 4) -> str:
    """Format the most recent conversation turns for standalone query rewriting."""
    recent = chat_history[-max_messages:]
    lines = []
    for msg in recent:
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def condense_question(
    question: str,
    chat_history: list[dict] | None,
    llm: ChatGroq,
) -> str:
    """Rewrite follow-up questions into standalone search queries using recent chat history."""
    if not chat_history:
        return question
    history_text = format_chat_history(chat_history, max_messages=4)
    if not history_text:
        return question

    prompt = ChatPromptTemplate.from_template(CONDENSE_QUESTION_PROMPT)
    chain = prompt | llm | StrOutputParser()
    standalone = chain.invoke({"chat_history": history_text, "question": question}).strip()
    return standalone or question


def ask_question(
    question: str,
    chat_history: list[dict] | None = None,
    model_name: str | None = None,
    top_k: int = TOP_K,
) -> tuple[str, list[Document]]:
    """
    Conversational Hybrid RAG pipeline:
    1. Rewrite follow-up questions into standalone search queries (using last 4 messages)
    2. Retrieve top-k chunks via EnsembleRetriever (ChromaDB + BM25, 0.5 / 0.5 weights)
    3. Format chunks with source & page citations as prompt context
    4. Generate grounded answer with the selected Groq model
    """
    store = get_vector_store()
    if store is None:
        raise ValueError(
            "Knowledge base not built yet. Upload documents or build from sample docs in the sidebar."
        )

    retriever = get_retriever(store, top_k=top_k)
    llm = get_llm(model_name=model_name)

    search_query = condense_question(question, chat_history, llm)
    docs = retriever.invoke(search_query)[:top_k]
    context = format_docs(docs)
    history_text = format_chat_history(chat_history or [], max_messages=4) or "None"

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {"chat_history": history_text, "context": context, "question": search_query}
    ).strip()
    if not answer:
        answer = "I couldn't generate a response from the retrieved chunks. Please try rephrasing your question."
    return answer, docs
