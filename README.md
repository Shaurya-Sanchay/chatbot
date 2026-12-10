# Hybrid RAG Chatbot (LangChain + ChromaDB + Groq)

A Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **ChromaDB**, **BM25 Hybrid Search**, **HuggingFace Embeddings** (`all-MiniLM-L6-v2`), **Groq LLMs** (`openai/gpt-oss-20b` & `openai/gpt-oss-120b`), and **Streamlit**.

Upload `.pdf`, `.txt`, or `.md` documents directly in the browser—or index a local knowledge base via CLI—and ask multi-turn questions grounded strictly in your documents with exact filename and page citations.

---

## Key Features

* **Hybrid Retrieval (Dense Vector + Sparse Keyword Search):** Combines ChromaDB semantic similarity search with `BM25Retriever` (`rank_bm25`) via LangChain's `EnsembleRetriever` (`0.5` / `0.5` weighting) so both conceptual queries and exact technical terms, numbers, or codes are retrieved accurately.
* **Conversational Memory & Standalone Query Rewriting:** Automatically rewrites follow-up questions (e.g., *"Explain the second one in more detail"*) into standalone search queries using the last 4 messages in chat history before querying the retriever, while ignoring prior refusal turns when inferring context.
* **Runtime Model & Retrieval Controls:** Switch live in the sidebar between **`openai/gpt-oss-20b`** (low-latency responses) and **`openai/gpt-oss-120b`** (deeper reasoning), and tune the **Top-K Retrieved Chunks** slider (`1–10`, default `4`).
* **In-App Document Upload & Database Reset:** Drag and drop `.pdf`, `.txt`, or `.md` files in the sidebar (**Process & Index Files**) to chunk, embed, and append them to ChromaDB on the fly, rebuild from `data/sample_docs/`, or reset `chroma_db/` and `data/uploaded/` cleanly (**Clear Knowledge Base**) without SQLite file-lock errors.
* **Verifiable Source & Page Citations:** Every response includes an expandable **Sources used (retrieved chunks)** panel displaying the exact source filename, page number (`Page N` for PDFs, `Page N/A` for plain text/Markdown), and retrieved passage text.

---

## System Architecture

```text
                     ┌──────────────────────────────────────┐
                     │            Streamlit UI              │
                     │  • Chat History & Follow-up Input    │
                     │  • File Uploader (.pdf, .txt, .md)   │
                     │  • Model Switcher & Top-K Slider     │
                     └──────────────────┬───────────────────┘
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
┌───────────────────────┐                               ┌──────────────────────┐
│  Ingestion Pipeline   │                               │  Query Condenser     │
│  PyPDFLoader / Text   │                               │  Rewrites follow-ups │
│  RecursiveChunker     │                               │  from last 4 turns   │
│  (800 chars / 120 ov) │                               └───────────┬──────────┘
└───────────┬───────────┘                                           │
            │                                                       ▼
            ▼                                           ┌──────────────────────┐
┌───────────────────────┐                               │   Hybrid Retriever   │
│  HuggingFace Embeds   │                               │   EnsembleRetriever  │
│  all-MiniLM-L6-v2     │────── ChromaDB + BM25 ◄───────│   (0.5 Vec + 0.5 BM25│
└───────────────────────┘        (chroma_db/)           └───────────┬──────────┘
                                                                    │
                                                                    ▼
                                                        ┌──────────────────────┐
                                                        │   Groq Chat LLM      │
                                                        │   gpt-oss-20b / 120b │
                                                        │   Grounded + Citations│
                                                        └──────────────────────┘
```

---

## Quickstart Setup (macOS)

> **Python Version Note:** `chromadb` and `onnxruntime` require Python 3.10–3.12 (Python 3.15+ lacks pre-built `onnxruntime` wheels). On macOS, install Python 3.12 via Homebrew (`brew install python@3.12`) before creating your virtual environment.

### 1. Clone the Repository

```bash
git clone https://github.com/Shaurya-Sanchay/chatbot.git
cd chatbot
```

### 2. Create & Activate a Python 3.12 Virtual Environment

```bash
python3.12 -m venv venv
source venv/bin/activate
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt
```

### 3. Configure Your Groq API Key

1. Generate a free API key at [console.groq.com/keys](https://console.groq.com/keys).
2. Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
```

Open `.env` and set:

```env
GROQ_API_KEY=gsk_your_actual_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

### 4. Build the Initial Sample Knowledge Base

```bash
./venv/bin/python build_kb.py
```

*(The first run downloads the ~90 MB `all-MiniLM-L6-v2` embedding model locally and prints `Done. Stored 8 chunks in chroma_db/`.)*

### 5. Launch the Application

```bash
./venv/bin/python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.  
*(Tip: After the first run caches the embedding model, you can launch faster offline with `HF_HUB_OFFLINE=1 ./venv/bin/python -m streamlit run app.py`.)*

---

## Project Structure

```text
chatbot/
├── app.py                 # Streamlit UI: chat interface, sidebar uploads, model/Top-K controls, citations
├── build_kb.py            # CLI script to index sample documents into chroma_db/
├── requirements.txt       # Python dependencies (LangChain, ChromaDB, rank_bm25, Groq, Streamlit)
├── AGENTS.md              # Workspace guardrails (Python 3.12 venv, secret protection, active model IDs)
├── .env.example           # Environment variable template
├── data/
│   ├── sample_docs/       # Default sample knowledge base documents
│   └── uploaded/          # Runtime directory for user-uploaded files (gitignored)
├── chroma_db/             # Local persistent Chroma vector database (gitignored)
└── src/
    ├── config.py          # Paths, chunking parameters, Top-K defaults, and active Groq model IDs
    ├── ingest.py          # Document loading, chunking, Chroma indexing, cache clearing, and DB reset
    ├── prompts.py         # Grounded RAG system prompt and standalone follow-up condenser prompt
    └── rag_chain.py       # Hybrid retriever (Chroma + BM25), query rewriting, LLM chain, page citations
```

---

## Configuration Reference

| Variable / Constant | Location | Default | Description |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | `.env` | Required | Your GroqCloud API key (`gsk_...`) |
| `GROQ_MODEL` | `.env` / `src/config.py` | `openai/gpt-oss-20b` | Default chat model (`openai/gpt-oss-20b` or `openai/gpt-oss-120b`) |
| `CHUNK_SIZE` | `src/config.py` | `800` | Character length per document chunk |
| `CHUNK_OVERLAP` | `src/config.py` | `120` | Overlap between adjacent chunks to preserve context |
| `TOP_K` | `src/config.py` | `4` | Default number of chunks retrieved per query (`1–10` in UI) |

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| `ResolutionImpossible` / `onnxruntime` error during `pip install` | Ensure you created `venv` with Python 3.12 (`python3.12 -m venv venv`) rather than Python 3.15+. |
| `GROQ_API_KEY` authentication error | Verify `.env` exists in the project root with no spaces around `=` (`GROQ_API_KEY=gsk_...`). |
| SQLite `readonly` / lock error after resetting DB | Use the sidebar **Clear Knowledge Base** button (`clear_knowledge_base()`), which clears Chroma's `SharedSystemClient` cache before deleting `chroma_db/`. |
| `No module named src` | Run all commands from inside the root `chatbot/` directory. |

---
## Demo

https://github.com/user-attachments/assets/17ac6a32-79c6-4c83-afcc-e569cd2dec28

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-orange?style=for-the-badge)
![BM25](https://img.shields.io/badge/BM25-Keyword_Search-blue?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLM_Inference-F55036?style=for-the-badge)

## Author

Shaurya Sanchay — [GitHub](https://github.com/Shaurya-Sanchay)
