"""Retrieve relevant chunks via hybrid search and generate answers with Groq + LangChain."""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from sentence_transformers import CrossEncoder

from src.config import DEFAULT_GROQ_MODEL, EMBEDDING_MODEL, RERANKER_MODEL, TOP_K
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
    return ChatGroq(model=model, temperature=0.2, groq_api_key=api_key, request_timeout=45)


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


@lru_cache(maxsize=2)
def get_reranker(model_name: str = RERANKER_MODEL) -> CrossEncoder:
    """Load and cache the cross-encoder reranker model."""
    return CrossEncoder(model_name)


def rerank_documents(
    query: str,
    docs: list[Document],
    top_k: int,
    model_name: str = RERANKER_MODEL,
) -> list[Document]:
    """Rerank retrieved candidate chunks with a CrossEncoder and return top_k."""
    if not docs or len(docs) <= 1:
        return docs[:top_k]
    reranker = get_reranker(model_name)
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)
    return [doc for _, doc in ranked[:top_k]]


def get_retriever(
    store: Chroma,
    top_k: int = TOP_K,
    retriever_mode: str = "hybrid",
    weights: tuple[float, float] = (0.5, 0.5),
    search_type: str = "similarity",
):
    """Build a vector, BM25, or hybrid EnsembleRetriever over stored Chroma chunks."""
    if retriever_mode not in {"hybrid", "vector", "bm25"}:
        raise ValueError(
            f"Unsupported retriever_mode '{retriever_mode}'. Expected 'hybrid', 'vector', or 'bm25'."
        )
    if search_type not in {"similarity", "mmr"}:
        raise ValueError(
            f"Unsupported search_type '{search_type}'. Expected 'similarity' or 'mmr'."
        )

    search_kwargs: dict = {"k": top_k}
    if search_type == "mmr":
        search_kwargs["fetch_k"] = max(20, top_k * 4)

    if retriever_mode == "vector":
        return store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    stored_docs = get_all_stored_documents(store)
    if not stored_docs:
        raise ValueError(
            "Knowledge base is empty. Upload files or rebuild from sample docs first."
        )

    bm25_retriever = BM25Retriever.from_documents(stored_docs)
    bm25_retriever.k = top_k
    if retriever_mode == "bm25":
        return bm25_retriever

    chroma_retriever = store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
    return EnsembleRetriever(
        retrievers=[chroma_retriever, bm25_retriever],
        weights=list(weights),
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


def retrieve_chunks(
    question: str,
    chat_history: list[dict] | None = None,
    model_name: str | None = None,
    top_k: int = TOP_K,
    retriever_mode: str = "hybrid",
    weights: tuple[float, float] = (0.5, 0.5),
    llm: ChatGroq | None = None,
    rewrite_query: bool = True,
    search_type: str = "similarity",
    embedding_model: str = EMBEDDING_MODEL,
    use_reranker: bool = False,
    rerank_candidate_k: int = 12,
) -> tuple[list[Document], str]:
    """Retrieve top-k chunks for a question, with optional query rewriting and cross-encoder reranking."""
    store = get_vector_store(embedding_model=embedding_model)
    if store is None:
        raise ValueError(
            "Knowledge base not built yet. Upload documents or build from sample docs in the sidebar."
        )

    fetch_k = max(rerank_candidate_k, top_k * 3) if use_reranker else top_k
    retriever = get_retriever(
        store,
        top_k=fetch_k,
        retriever_mode=retriever_mode,
        weights=weights,
        search_type=search_type,
    )
    if chat_history and rewrite_query:
        condenser_llm = llm or get_llm(model_name=model_name)
        search_query = condense_question(question, chat_history, condenser_llm)
    else:
        search_query = question

    candidates = retriever.invoke(search_query)[:fetch_k]
    if use_reranker:
        docs = rerank_documents(search_query, candidates, top_k=top_k)
    else:
        docs = candidates[:top_k]
    return docs, search_query


def ask_question(
    question: str,
    chat_history: list[dict] | None = None,
    model_name: str | None = None,
    top_k: int = TOP_K,
    retriever_mode: str = "hybrid",
    weights: tuple[float, float] = (0.5, 0.5),
    search_type: str = "similarity",
    embedding_model: str = EMBEDDING_MODEL,
    use_reranker: bool = False,
    rerank_candidate_k: int = 12,
) -> tuple[str, list[Document]]:
    """
    Conversational Hybrid RAG pipeline:
    1. Rewrite follow-up questions into standalone search queries (using last 4 messages)
    2. Retrieve candidate chunks via vector, BM25, or EnsembleRetriever
    3. Optionally rerank candidates with a CrossEncoder down to top_k
    4. Format chunks with source & page citations as prompt context
    5. Generate grounded answer with the selected Groq model
    """
    llm = get_llm(model_name=model_name)
    docs, search_query = retrieve_chunks(
        question=question,
        chat_history=chat_history,
        model_name=model_name,
        top_k=top_k,
        retriever_mode=retriever_mode,
        weights=weights,
        llm=llm,
        search_type=search_type,
        embedding_model=embedding_model,
        use_reranker=use_reranker,
        rerank_candidate_k=rerank_candidate_k,
    )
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
