# LangChain RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **ChromaDB**, **BM25**, **Groq**, and **Streamlit**, configured for Python 3.12 on macOS.

## Features

- **Hybrid Search (Vector + BM25):** Combines ChromaDB semantic similarity (`sentence-transformers/all-MiniLM-L6-v2`) with `BM25Retriever` (`rank_bm25`) using LangChain `EnsembleRetriever` (`0.5` / `0.5` weights).
- **Conversational Memory (Query Rewriting):** Rewrites follow-up questions into standalone search queries using the last 4 messages in `st.session_state.messages` before retrieval.
- **Groq Model Switcher & Top-K Control:** Switch at runtime in the sidebar between `openai/gpt-oss-20b (Fast)` (default) and `openai/gpt-oss-120b (Reasoning)`, and adjust `Top-K Retrieved Chunks` (`1`–`10`, default `4`).
- **In-App File Upload & Database Reset:** Upload `.pdf`, `.txt`, and `.md` files via the sidebar (`data/uploaded/`), append chunks to the existing ChromaDB store with chunk-count feedback, rebuild from `data/sample_docs/`, or clear `chroma_db/` and `data/uploaded/`.
- **Source & Page Citations:** Displays exact filenames and page numbers (`Page N` for PDFs, `Page N/A` for non-paginated text/markdown files) in the **Sources used (retrieved chunks)** expander.

## macOS Setup (Python 3.12)

> Note: `chromadb` and `onnxruntime` require Python 3.12 (`./venv`). Use `./venv/bin/python` rather than global `python3` or Python 3.15.

1. **Create / verify the Python 3.12 virtual environment and install dependencies:**
   ```bash
   python3.12 -m venv venv
   ./venv/bin/python -m pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set `GROQ_API_KEY` to your key from [console.groq.com](https://console.groq.com/keys) (with `GROQ_MODEL=openai/gpt-oss-20b`).

3. **Build the initial knowledge base from sample documents:**
   ```bash
   ./venv/bin/python build_kb.py
   ```

4. **Run the Streamlit app:**
   ```bash
   ./venv/bin/python -m streamlit run app.py
   ```
   Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Project Structure

- `app.py` — Streamlit chat UI, sidebar model/Top-K controls, file uploader, and knowledge base reset
- `build_kb.py` — CLI script to index `data/sample_docs/` into `chroma_db/`
- `src/config.py` — Paths, chunking defaults, embedding model, and active Groq models
- `src/ingest.py` — Document loading, splitting, ChromaDB persistence, and reset helpers
- `src/prompts.py` — Standalone query condensation prompt and grounded RAG prompt
- `src/rag_chain.py` — Hybrid retriever (`Chroma` + `BM25Retriever`), conversational memory, and page citation formatting
- `AGENTS.md` — Workspace guardrails for Python 3.12, secrets protection, and active Groq models
