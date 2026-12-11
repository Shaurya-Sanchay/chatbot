"""Run dev-split ablations and held-out test evaluations cleanly."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import run_evaluation  # noqa: E402
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL  # noqa: E402
from src.ingest import build_vector_store, load_sample_documents  # noqa: E402


def _run_config(
    *,
    tag: str,
    split: str = "dev",
    model: str = "openai/gpt-oss-20b",
    judge_model: str = "qwen/qwen3.8-27b",
    embedding_model: str = EMBEDDING_MODEL,
    top_k: int = 4,
    retriever: str = "hybrid",
    weights: str = "0.5,0.5",
    search_type: str = "similarity",
    rerank: bool = False,
    rerank_candidates: int = 12,
    retrieval_only: bool = True,
    no_rewrite: bool = True,
    types: str | None = None,
    sleep: float = 0.75,
    repeats: int = 1,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    output_dir: str = "eval/results",
) -> tuple[dict[str, Any], Path]:
    ns = SimpleNamespace(
        dataset="eval/dataset.jsonl",
        split=split,
        model=model,
        judge_model=judge_model,
        embedding_model=embedding_model,
        top_k=top_k,
        retriever=retriever,
        weights=weights,
        search_type=search_type,
        rerank=rerank,
        rerank_candidates=rerank_candidates,
        limit=None,
        types=types,
        retrieval_only=retrieval_only,
        no_rewrite=no_rewrite,
        no_judge=False,
        sleep=sleep,
        repeats=repeats,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_hit_rate=None,
        output_dir=output_dir,
        tag=tag,
    )
    return run_evaluation(ns)


def run_dev_retrieval_ablations(output_dir: Path) -> list[dict[str, Any]]:
    """Run deterministic retrieval ablations on the dev split (57 questions)."""
    docs = load_sample_documents()
    build_vector_store(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, embedding_model=EMBEDDING_MODEL)

    configs = [
        {"group": "retriever", "label": "BM25 only", "retriever": "bm25", "weights": "0.0,1.0"},
        {"group": "retriever", "label": "Vector only", "retriever": "vector", "weights": "1.0,0.0"},
        {"group": "retriever", "label": "Hybrid (0.3 Vec / 0.7 BM25)", "retriever": "hybrid", "weights": "0.3,0.7"},
        {"group": "retriever", "label": "Hybrid (0.5 Vec / 0.5 BM25)", "retriever": "hybrid", "weights": "0.5,0.5"},
        {"group": "retriever", "label": "Hybrid (0.7 Vec / 0.3 BM25)", "retriever": "hybrid", "weights": "0.7,0.3"},
        {"group": "top_k", "label": "Top-K = 2", "top_k": 2},
        {"group": "top_k", "label": "Top-K = 6", "top_k": 6},
        {"group": "top_k", "label": "Top-K = 8", "top_k": 8},
        {"group": "fusion_rerank", "label": "Hybrid + MMR", "search_type": "mmr"},
        {"group": "fusion_rerank", "label": "Hybrid + CrossEncoder Rerank (12->4)", "rerank": True, "rerank_candidates": 12},
        {"group": "chunk_size", "label": "Chunk 500 (overlap 75)", "chunk_size": 500, "chunk_overlap": 75},
        {"group": "chunk_size", "label": "Chunk 1200 (overlap 180)", "chunk_size": 1200, "chunk_overlap": 180},
        {"group": "chunk_size", "label": "Chunk 500 + CrossEncoder Rerank", "chunk_size": 500, "chunk_overlap": 75, "rerank": True, "rerank_candidates": 12},
        {"group": "embedding", "label": "BGE-Small-EN-v1.5 (Chunk 800)", "embedding_model": "BAAI/bge-small-en-v1.5", "chunk_size": 800, "chunk_overlap": 120},
    ]

    summary_rows: list[dict[str, Any]] = []
    raw_dir = output_dir / "ablation_runs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    current_cs = CHUNK_SIZE
    current_emb = EMBEDDING_MODEL

    try:
        for cfg in configs:
            target_cs = cfg.get("chunk_size")
            target_ov = cfg.get("chunk_overlap")
            target_emb = cfg.get("embedding_model", EMBEDDING_MODEL)
            needs_rebuild = (target_cs is not None and target_cs != current_cs) or (target_emb != current_emb)
            run_cs = (target_cs or CHUNK_SIZE) if needs_rebuild else None
            run_ov = (target_ov if target_ov is not None else CHUNK_OVERLAP) if needs_rebuild else None
            if needs_rebuild:
                current_cs = target_cs or CHUNK_SIZE
                current_emb = target_emb

            tag = "dev_" + cfg["label"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").replace("->", "to")
            payload, _ = _run_config(
                tag=tag,
                split="dev",
                retriever=cfg.get("retriever", "hybrid"),
                weights=cfg.get("weights", "0.5,0.5"),
                top_k=cfg.get("top_k", 4),
                search_type=cfg.get("search_type", "similarity"),
                rerank=cfg.get("rerank", False),
                rerank_candidates=cfg.get("rerank_candidates", 12),
                embedding_model=target_emb,
                chunk_size=run_cs,
                chunk_overlap=run_ov,
                retrieval_only=True,
                no_rewrite=True,
                output_dir=str(raw_dir),
            )
            ov = payload["summary"]["overall"]
            summary_rows.append(
                {
                    "group": cfg["group"],
                    "label": cfg["label"],
                    "retriever": cfg.get("retriever", "hybrid"),
                    "weights": cfg.get("weights", "0.5,0.5"),
                    "search_type": cfg.get("search_type", "similarity"),
                    "rerank": cfg.get("rerank", False),
                    "embedding_model": target_emb,
                    "top_k": cfg.get("top_k", 4),
                    "chunk_size": payload["config"]["chunk_size"],
                    "hit_rate": ov["hit_rate"],
                    "mrr": ov["mrr"],
                    "recall": ov["recall"],
                    "precision": ov["precision"],
                    "exact_term_hit": payload["summary"]["by_type"].get("exact_term", {}).get("hit_rate"),
                    "conceptual_hit": payload["summary"]["by_type"].get("conceptual", {}).get("hit_rate"),
                    "multi_hop_recall": payload["summary"]["by_type"].get("multi_hop", {}).get("recall"),
                }
            )
    finally:
        build_vector_store(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, embedding_model=EMBEDDING_MODEL)

    (output_dir / "ablation_dev_retrieval.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    csv_path = output_dir / "ablation_dev_retrieval.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved consolidated dev retrieval ablations to {csv_path}")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dev-split RAG retrieval ablations.")
    parser.add_argument("--output-dir", default="eval/results")
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dev_retrieval_ablations(out_dir)


if __name__ == "__main__":
    main()
