"""Load documents, split into chunks, embed, and store in Chroma."""

import shutil
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL,
    UPLOAD_DIR,
)


def _clear_chroma_cache() -> None:
    """Release cached Chroma SQLite clients before deleting persisted files."""
    try:
        chromadb.api.client.SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def get_embeddings() -> HuggingFaceEmbeddings:
    """Local embedding model — free, no API key required."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    if suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    raise ValueError(f"Unsupported file type: {suffix}")


def load_documents(paths: list[Path]) -> list[Document]:
    docs: list[Document] = []
    for path in paths:
        if not path.exists():
            continue
        loaded = load_file(path)
        for doc in loaded:
            doc.metadata["source"] = path.name
        docs.extend(loaded)
    return docs


def load_sample_documents() -> list[Document]:
    if not DATA_DIR.exists():
        return []
    paths = sorted(DATA_DIR.glob("*"))
    return load_documents([p for p in paths if p.is_file()])


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vector_store(documents: list[Document]) -> Chroma:
    """Create or replace the persisted Chroma index."""
    if not documents:
        raise ValueError("No documents to index. Add files to data/sample_docs or upload files.")

    chunks = split_documents(documents)
    embeddings = get_embeddings()

    _clear_chroma_cache()
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def add_documents_to_store(documents: list[Document]) -> tuple[Chroma, int]:
    """Chunk documents and append them to the existing Chroma index (or create one)."""
    if not documents:
        raise ValueError("No documents to index.")

    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("No readable text chunks were extracted from the uploaded file(s).")

    store = get_vector_store()
    if store is not None:
        store.add_documents(chunks)
    else:
        store = Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            persist_directory=str(CHROMA_DIR),
        )
    return store, len(chunks)


def clear_knowledge_base() -> None:
    """Safely remove persisted ChromaDB vectors and uploaded source files."""
    _clear_chroma_cache()
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)


def get_vector_store() -> Chroma | None:
    if not CHROMA_DIR.exists():
        return None
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
    )


def get_store_chunk_count(store: Chroma | None) -> int:
    """Return the number of chunks stored in Chroma, or 0 if unavailable."""
    if store is None:
        return 0
    try:
        return store._collection.count()  # noqa: SLF001
    except Exception:
        return 0
