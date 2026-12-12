"""
Streamlit UI for the LangChain RAG Chatbot.
Run: streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from src.config import DEFAULT_GROQ_MODEL, GROQ_MODELS, TOP_K, UPLOAD_DIR
from src.ingest import (
    add_documents_to_store,
    build_vector_store,
    clear_knowledge_base,
    get_store_chunk_count,
    get_vector_store,
    load_documents,
    load_sample_documents,
)
from src.rag_chain import ask_question, format_sources_markdown

st.set_page_config(
    page_title="LangChain RAG Chatbot",
    page_icon="💬",
    layout="wide",
)

st.title("LangChain RAG Chatbot")
st.caption(
    "Ask questions about your documents. Answers use **Hybrid RAG (Vector + BM25)** "
    "with conversational query rewriting and page citations."
)


def save_uploads(uploaded_files) -> list[Path]:
    """Save uploaded Streamlit files into data/uploaded/ and return their paths."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for f in uploaded_files:
        dest = UPLOAD_DIR / Path(f.name).name
        dest.write_bytes(f.getvalue())
        paths.append(dest)
    return paths


with st.sidebar:
    st.header("Model & Retrieval")
    model_ids = list(GROQ_MODELS.keys())
    default_idx = model_ids.index(DEFAULT_GROQ_MODEL) if DEFAULT_GROQ_MODEL in model_ids else 0
    selected_model = st.selectbox(
        "Groq Model",
        options=model_ids,
        index=default_idx,
        format_func=lambda m: GROQ_MODELS.get(m, m),
    )
    top_k = st.slider(
        "Top-K Retrieved Chunks",
        min_value=1,
        max_value=10,
        value=TOP_K,
    )
    use_reranker = st.checkbox(
        "Cross-Encoder Reranker (12 → Top-K, experimental)",
        value=False,
        help="Retrieves 12 hybrid candidates and reranks them with ms-marco-MiniLM-L-6-v2 before answering.",
    )

    st.divider()
    st.header("Knowledge Base")
    st.markdown(
        "1. **Upload** PDF, TXT, or MD files and click **Process & Index Files**  \n"
        "2. Or **Rebuild from Sample Docs** (`data/sample_docs/`)  \n"
        "3. Chat with conversational memory on the right"
    )

    uploaded = st.file_uploader(
        "Upload documents (PDF, TXT, MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Process & Index Files", type="primary", use_container_width=True):
        if not uploaded:
            st.warning("Please select one or more PDF, TXT, or MD files first.")
        else:
            try:
                upload_paths = save_uploads(uploaded)
                docs = load_documents(upload_paths)
                _, chunk_count = add_documents_to_store(docs)
                st.session_state["kb_cleared"] = False
                st.success(
                    f"Indexed {len(upload_paths)} file(s) into {chunk_count} chunk(s) in ChromaDB."
                )
            except Exception as exc:
                st.error(str(exc))

    if st.button("Build / Rebuild from Sample Docs", use_container_width=True):
        try:
            docs = load_sample_documents()
            store = build_vector_store(docs)
            chunk_count = get_store_chunk_count(store)
            st.session_state["kb_cleared"] = False
            st.success(f"Indexed {len(docs)} sample document(s) ({chunk_count} chunks).")
        except Exception as exc:
            st.error(str(exc))

    if st.button("Clear Knowledge Base", use_container_width=True):
        try:
            clear_knowledge_base()
            st.session_state.messages = []
            st.session_state["kb_cleared"] = True
            st.success("Knowledge base and uploaded files cleared.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    store = get_vector_store()
    chunk_count = get_store_chunk_count(store)
    if chunk_count == 0 and not st.session_state.get("kb_cleared", False):
        sample_docs = load_sample_documents()
        if sample_docs:
            with st.spinner("Building initial knowledge base from sample docs..."):
                store = build_vector_store(sample_docs)
                chunk_count = get_store_chunk_count(store)

    if chunk_count > 0:
        st.info(f"Knowledge base is ready ({chunk_count} chunks).")
    else:
        st.warning("Knowledge base is empty or not built yet.")

    st.divider()
    st.markdown(
        "**Requires** `GROQ_API_KEY` in `.env` or host Secrets "
        "(free at [console.groq.com](https://console.groq.com/keys))"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources used (retrieved chunks)"):
                st.markdown(msg["sources"])

question = st.chat_input("Ask a question about your documents…")

if question:
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            answer, docs = ask_question(
                question,
                chat_history=prior_history,
                model_name=selected_model,
                top_k=top_k,
                use_reranker=use_reranker,
            )
            st.markdown(answer)
            sources_md = format_sources_markdown(docs)
            with st.expander("Sources used (retrieved chunks)"):
                st.markdown(sources_md)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources_md}
            )
        except Exception as exc:
            st.error(str(exc))
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {exc}"}
            )
