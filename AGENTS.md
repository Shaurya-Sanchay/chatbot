# Project Rules & Environment Constraints

1. **Python Environment:** Always execute terminal commands and install packages using `./venv/bin/python` and `./venv/bin/pip` (Python 3.12). Never use global `python3`, `conda base`, or Python 3.15, as `chromadb` and `onnxruntime` require the existing Python 3.12 virtual environment.
2. **Secrets Protection:** Never read, print, overwrite, or commit `.env` or `chroma_db/`. Only reference environment variables via `os.getenv()` / `python-dotenv`.
3. **Active Groq Models:** Do not use deprecated Llama 3.1/3.3 IDs. Use `openai/gpt-oss-20b` as the fast default model and `openai/gpt-oss-120b` as the flagship reasoning model.
4. **Code Style & Structure:** Keep configuration constants in `src/config.py`, ingestion logic in `src/ingest.py`, retrieval/chain logic in `src/rag_chain.py`, system prompts in `src/prompts.py`, and UI components in `app.py`. Preserve backward compatibility with `python build_kb.py`.
