---
title: Hybrid RAG Chatbot
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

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

*(The first run downloads the ~90 MB `all-MiniLM-L6-v2` embedding model locally and stores 760 chunks across 134 pages in `chroma_db/`.)*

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
├── SOURCES.md             # Provenance and arXiv IDs for all 10 documents in data/sample_docs/
├── .env.example           # Environment variable template
├── data/
│   ├── sample_docs/       # Default sample knowledge base (8 ML/RAG PDFs + 2 TXT docs; 760 chunks)
│   └── uploaded/          # Runtime directory for user-uploaded files (gitignored)
├── eval/
│   ├── dataset.jsonl      # 85-question stratified dev/test benchmark (57 dev / 28 test)
│   ├── metrics.py         # Retrieval, token-F1, refusal, Wilson/bootstrap CIs, paired tests, p50/p95, judge
│   ├── run_eval.py        # CLI evaluation runner (imports src/rag_chain.py directly; CI gate)
│   ├── run_ablations.py   # Dev retrieval ablation sweep (retrievers, Top-K, MMR, reranker, BGE, chunks)
│   ├── plot_results.py    # Generates summary charts into eval/charts/
│   ├── reference_labels.jsonl # 25 audited reference labels for judge agreement check
│   ├── FAILURES.md        # Detailed error taxonomy across over-refusals, chunk splits, and judge slips
│   ├── charts/            # Benchmark PNG visualizations
│   └── results/           # Saved JSON/CSV evaluation runs (with git SHA, dataset hash, 95% CIs)
├── pages/
│   └── 1_Evaluation.py    # Streamlit page displaying saved benchmark tables and charts
├── .github/workflows/
│   └── eval.yml           # CI workflow (HF cache, Hit@K >= 80% gate, JSON artifact upload)
├── chroma_db/             # Local persistent Chroma vector database (gitignored)
└── src/
    ├── config.py          # Paths, chunking defaults, Top-K, embedding & reranker model IDs
    ├── ingest.py          # Document loading, chunking, cached HuggingFace embeddings, Chroma reset
    ├── prompts.py         # Grounded RAG system prompt and standalone follow-up condenser prompt
    └── rag_chain.py       # Hybrid retriever (Chroma similarity/MMR + BM25), CrossEncoder reranker, Groq chain
```

---

## Evaluation & Ablation Benchmark

The [`eval/`](eval/) suite benchmarks both the **retriever** and the **end-to-end RAG pipeline** directly via `src/rag_chain.py` over **85 audited questions** ([`eval/dataset.jsonl`](eval/dataset.jsonl)) across **10 documents** (listed in [`SOURCES.md`](SOURCES.md): 8 ML/RAG arXiv PDFs + 2 project TXT docs = **134 pages / 760 chunks** at default `800 / 120` chunking), stratified into **`dev` (57)** for configuration analysis and held-out **`test` (28)**:

| Category | Total | `dev` | `test` | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Factual** | 15 | 10 | 5 | Single-fact lookup with unambiguous ground truth |
| **Exact-Term** | 15 | 10 | 5 | Exact metrics, hyperparameters, table cells, URLs (stresses BM25) |
| **Conceptual** | 15 | 10 | 5 | Paraphrased reasoning questions (stresses dense vector search) |
| **Multi-Hop** | 13 | 9 | 4 | Synthesis across multiple pages or documents |
| **Follow-Up** | 12 | 8 | 4 | Multi-turn queries with `history` (including prior refusal turns) testing `condense_question()` |
| **Unanswerable** | 15 | 10 | 5 | Out-of-scope + **near-miss** questions where the paper is in the KB but the specific metric isn't |

### Metric Definitions

| Category | Metric | Definition |
| :--- | :--- | :--- |
| **Retrieval** | **Hit Rate@K** | Fraction of answerable queries with at least one relevant `(source, page)` chunk in top-K. |
| **Retrieval** | **MRR** | Mean Reciprocal Rank (`1 / rank`) of the first relevant chunk in top-K. |
| **Retrieval** | **Recall@K** | Fraction of ground-truth `(source, page)` targets covered in top-K (critical for multi-hop). |
| **Retrieval** | **Precision@K** | Fraction of the K retrieved chunks matching a relevant `(source, page)` target. |
| **Generation** | **LLM Correctness** | Graded `0.0 / 0.5 / 1.0` against `ground_truth` by `qwen/qwen3.8-27b` or `openai/gpt-oss-120b` (`temp=0`, JSON). |
| **Generation** | **LLM Faithfulness** | Graded `0.0 / 0.5 / 1.0` checking whether every claim is supported by retrieved context. |
| **Generation** | **Token F1** | Normalized SQuAD-style token overlap F1 against `ground_truth`. |
| **Generation** | **Refusal Accuracy** | Refuses on `unanswerable` questions and avoids false refusals on answerable questions. |
| **Generation** | **Citation Hit** | Whether the returned source citations include the ground-truth `(source, page)`. |
| **Performance** | **p50 / p95 Latency** | Median & 95th-percentile query latency excluding rate-limit retry waits (`call_with_retry_timed`). |

### Running the Evaluation

```bash
# Fast deterministic retrieval check with CI threshold gate (no Groq API calls)
./venv/bin/python eval/run_eval.py --split all --retrieval-only --no-rewrite --min-hit-rate 0.80

# End-to-end evaluation with Cross-Encoder Reranker & cross-family Qwen judge
./venv/bin/python eval/run_eval.py --split test --rerank --model openai/gpt-oss-20b --judge-model qwen/qwen3.8-27b

# Run the full dev-split retrieval ablation sweep (14 configs)
./venv/bin/python eval/run_ablations.py
```

*(CI runs the deterministic retrieval benchmark on every push/PR via [`.github/workflows/eval.yml`](.github/workflows/eval.yml), caching HuggingFace weights, enforcing `--min-hit-rate 0.80`, and uploading result JSON artifacts.)*

### Key Findings

1. **Reranker evidence is promising on `dev` but mixed on held-out `test` retrieval:** Adding `cross-encoder/ms-marco-MiniLM-L-6-v2` (`12 → 4`) improved `dev` Hit@4 (`80.9% → 89.4%`, paired McNemar `p = 0.219`) and yielded a statistically consistent `dev` **MRR gain (`0.684 → 0.786`, paired delta `+0.101`, 95% CI `[+0.002, +0.202]`)**. On held-out `test` (`n = 23` answerable), `Rerank(800)` raised Precision@4 (`38.0% → 41.3%`) while Hit@4 moved from `91.3%` to `87.0%` (`1` question difference, McNemar `p = 1.0`), and `Chunk 500 + Rerank` reached `95.7%` (`22/23`). Warm CPU retrieval latency increased by **+0.11s at p50** (`0.103s → 0.217s`) and **+0.15s at p95** (`0.308s → 0.461s`). Because end-to-end `test` generation verification is still pending Groq quota reset, the reranker remains **opt-in** (`False` by default) in `app.py`.
2. **No single retriever configuration reaches statistical significance on `test` (`n = 23`):** All `test` Hit@4 Wilson 95% intervals overlap (`78.3%` BM25 vs. `82.6%` Vector vs. `91.3%` Hybrid vs. `95.7%` Chunk 500 + Rerank; paired McNemar `p = 1.0`). Larger test sets (50+ answerable queries) are needed to separate close retrievers cleanly.
3. **Chunk-size trade-off (suggestive only, inside CIs):** On `dev` (`n = 57`, `qwen/qwen3.8-27b` judge), `Chunk 500` improved Hit@4 (`83.0% → 89.4%`) while end-to-end correctness was slightly lower (`83.3% → 80.7%`, paired delta `-2.6%`, 95% CI `[-13.2%, +8.8%]`). While well within noise, per-item failure analysis (`eval/FAILURES.md`) suggests 500-char chunks split tables (`q16`, `q20`) across boundaries (`exact_term` `90.0% → 70.0%`).
4. **Query rewriting is the clearest observed retrieval lift (`n = 12`):** Enabling `condense_question()` on `follow_up` queries raised retrieval Hit@4 from **`75.0%` (`9/12`, Wilson 95% CI `[46.8–91.1%]`) to `100.0%` (`12/12`, Wilson 95% CI `[75.8–100.0%]`)** and MRR from **`0.667 → 0.944`** (paired delta `+25.0%`, McNemar `p = 0.25`).
5. **Why `dev` retrieval-only vs. end-to-end Hit@4 differ by +2.1% (`80.9%` vs. `83.0%`, `87.2%` vs. `89.4%`):** Retrieval-only ablation sweeps ran with `--no-rewrite` (`38/47` and `41/47`), whereas end-to-end `dev` runs executed the live LLM query rewriter (`+1` net follow-up hit → `39/47` and `42/47`).
6. **Why `EnsembleRetriever` weights barely shift rankings:** LangChain's `EnsembleRetriever` fuses lists via **Reciprocal Rank Fusion (RRF)** (`weight / (rank + c)`), so rank position dominates over raw cosine/BM25 scores (`0.5 / 0.5` remains a balanced default).
7. **False refusals (`14.9%` on `dev`) track retrieval misses, not prompt strictness:** All `7/47` false refusals occurred when the answer span was missing from the top-4 chunks (`0` prompt refusals when the answer was retrieved). Conversely, `unanswerable` refusal accuracy was `100.0%` (`10/10`) on `dev`.

---

### Observed Results

#### 1. Dev vs. Held-Out Test Retrieval Ablations (760+ Chunks, 10 Docs, `Top-K=4`)

*(Note: `--no-rewrite` used on follow-ups for deterministic comparison. Proportions use **Wilson 95% CIs** on `test`; across `n = 23` answerable `test` queries, differences between top configs are within statistical noise.)*

| Configuration | `dev` Hit@4 | `dev` MRR | `dev` Prec@4 | `test` Hit@4 (Wilson 95% CI) | `test` MRR | `test` Prec@4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 only (`0.0 / 1.0`) | 80.9% | 0.665 | 29.3% | 78.3% [58.1–90.3%] | 0.728 | 32.6% |
| Vector only (`1.0 / 0.0`) | 76.6% | 0.615 | 31.9% | 82.6% [62.9–93.0%] | 0.685 | 35.9% |
| Hybrid (`0.3 Vec / 0.7 BM25`) | 80.9% | 0.679 | 29.3% | — | — | — |
| Hybrid (`0.5 Vec / 0.5 BM25`, Baseline) | 80.9% | 0.684 | 34.6% | 91.3% [73.2–97.6%] | 0.815 | 38.0% |
| Hybrid (`0.7 Vec / 0.3 BM25`) | 76.6% | 0.665 | 31.9% | — | — | — |
| Hybrid + MMR (`search_type="mmr"`) | 83.0% | 0.686 | 30.3% | 82.6% [62.9–93.0%] | 0.678 | 38.0% |
| Hybrid + CrossEncoder Rerank (`12 → 4`) | **89.4%** | 0.786 | 39.9% | 87.0% [67.9–95.5%] | 0.765 | 41.3% |
| `Chunk 500 / 75` | 87.2% | 0.734 | 38.8% | 91.3% [73.2–97.6%] | 0.707 | 37.0% |
| `Chunk 500 / 75` + CrossEncoder Rerank | 87.2% | **0.794** | **41.5%** | **95.7% [79.0–99.2%]** | **0.870** | **45.6%** |
| `BAAI/bge-small-en-v1.5` (`Chunk 800`) | 87.2% | 0.702 | 38.8% | 91.3% [73.2–97.6%] | **0.870** | 40.2% |

*(Dev Top-K sweep at `Hybrid 0.5/0.5, Chunk 800`: `K=2` Hit `74.5%` / Prec `47.9%`; `K=4` Hit `80.9%` / Prec `34.6%`; `K=6` Hit `89.4%` / Prec `28.0%`; `K=8` Hit `91.5%` / Prec `23.7%`.)*

![Dev Retrieval Ablations](eval/charts/retriever_ablation.png)
![Dev vs Held-Out Test Retrieval](eval/charts/dev_vs_test_retrieval.png)

#### 2. Query-Rewriter Ablation (`follow_up` Category, `n = 12`, `Top-K=4`)

| Setting | Hit@4 (Wilson 95% CI) | MRR (Bootstrap 95% CI) | Recall@4 | Prec@4 |
| :--- | :---: | :---: | :---: | :---: |
| Without Query Rewriter (`--no-rewrite`) | 75.0% [46.8–91.1%] | 0.667 [0.417–0.875] | 70.8% | 25.0% |
| **With Query Rewriter (`condense_question`)** | **100.0% [75.8–100.0%]** | **0.944 [0.833–1.000]** | **95.8%** | **37.5%** |

#### 3. End-to-End Chunk Size (`dev`, `n = 57`, `openai/gpt-oss-20b`, Cross-Family Judge: `qwen/qwen3.8-27b`)

| Config | Hit@4 (Rewrite) | Correctness (95% CI) | Faithfulness (95% CI) | Refusal Acc | p50 / p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Chunk 800 / 120` | 83.0% | 83.3% [74.6–91.2%] | 97.4% [93.0–100.0%] | 87.7% | **1.03s / 1.88s** |
| `Chunk 500 / 75` | **89.4%** | 80.7% [71.0–89.5%] | 94.7% [90.3–98.2%] | **91.2%** | 1.29s / 2.10s |

*Per-category breakdown (`Chunk 800` dev):* `factual` `100.0%`, `exact_term` `90.0%`, `conceptual` `80.0%`, `follow_up` `68.8%`, `multi_hop` `55.6%`, `unanswerable` `100.0%` refusal (`0` hallucinations).

#### 4. Legacy Pre-Expansion Model Comparison (32q Benchmark, 183 Chunks, Same-Family `openai/gpt-oss-120b` Judge)

*(Note: This table predates the 10-document corpus expansion, `dev`/`test` split, and cross-family Qwen judge; `Avg Latency` includes rate-limit wait time. A cross-family `test`-split model comparison is pending Groq daily quota reset.)*

| Model | Hit@4 | Correctness | Faithfulness | Token F1 | Refusal Acc | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `openai/gpt-oss-20b` | 92.6% | 85.9% | 92.2% | 0.451 | 90.6% | **1.60s** |
| `openai/gpt-oss-120b` | 92.6% | 84.4% | 93.8% | 0.453 | 90.6% | 8.53s |

![Chunk and Model Tradeoffs](eval/charts/chunk_and_model_tradeoffs.png)

#### 5. Reference Label vs. Cross-Family Judge Agreement (`n = 25`, [`eval/reference_labels.jsonl`](eval/reference_labels.jsonl))

*(Small audited sample of 25 `dev` baseline outputs; reported as raw counts alongside agreement metrics.)*

| Metric | Exact / Binary Match | Exact Score Agreement | Cohen's Kappa | MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Correctness (`qwen/qwen3.8-27b`)** | **25 of 25** (100.0%) | 100.0% | 1.000 | 0.00 |
| **Faithfulness (`qwen/qwen3.8-27b`)** | **24 of 25** (96.0%) | 96.0% | — *(all ref. labels ≥ 0.5)* | 0.04 |

---

### Limitations & Next Steps

* **Pending held-out `test` generation runs (Groq 200k TPD cap):** Running >230 evaluation & judge calls in one day exhausted the 200,000 tokens-per-day free-tier quota across `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b`, deferring the `3x` repeated held-out `test` end-to-end runs (`baseline` vs. `--rerank` and `20b` vs. `120b`). Deterministic `test` retrieval ablations are complete across all 8 configs.
* **Sample size & confidence intervals:** With `23` answerable `test` questions, Wilson 95% CIs span ~13–25 points and no retriever difference on `test` is statistically significant (`McNemar p = 1.0`). Expanding to 50+ answerable `test` queries will tighten intervals.
* **Page-level vs. chunk-level ground truth:** Retrieval metrics validate `(source, page)` matches (or `source` for `.txt`), so retrieving the wrong chunk on the right page (e.g., `q23`, `q50`, `q61` in [`eval/FAILURES.md`](eval/FAILURES.md)) still scores `hit_rate = 1.0` even when generation lacks the answer span.
* **Dirty git state during `dev` runs:** Early `dev` JSONs recorded `git_dirty: true` because they were executed while developing the benchmark; final retrieval/CI runs after commit will record clean git SHAs.
* **Domain scope:** The sample corpus covers 10 ML/RAG documents (760 chunks); cross-domain tables, OCR PDFs, and multi-language retrieval are not yet covered.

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
