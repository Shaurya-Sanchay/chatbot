"""
CLI: build the vector database from sample documents.
Run after installing dependencies: python build_kb.py
"""

from src.ingest import build_vector_store, load_sample_documents


def main() -> None:
    docs = load_sample_documents()
    print(f"Loaded {len(docs)} document(s) from data/sample_docs/")
    store = build_vector_store(docs)
    count = store._collection.count()  # noqa: SLF001 — tutorial visibility
    print(f"Done. Stored {count} chunks in chroma_db/")


if __name__ == "__main__":
    main()
