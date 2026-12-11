"""Run retrieval and end-to-end RAG evaluation over eval/dataset.jsonl."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as `python eval/run_eval.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    bootstrap_ci,
    call_with_retry_timed,
    compute_citation_metrics,
    compute_refusal_metric,
    compute_retrieval_metrics,
    compute_token_f1,
    extract_source_page,
    get_judge_llm,
    judge_answer,
    percentile,
    wilson_ci,
)
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DEFAULT_GROQ_MODEL, EMBEDDING_MODEL, TOP_K  # noqa: E402
from src.ingest import (  # noqa: E402
    build_vector_store,
    get_store_chunk_count,
    get_vector_store,
    load_sample_documents,
)
from src.rag_chain import ask_question, retrieve_chunks  # noqa: E402


def load_dataset(
    path: Path,
    limit: int | None = None,
    types: set[str] | None = None,
    split: str = "all",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if split != "all" and item.get("split", "dev") != split:
                continue
            if types and item.get("type") not in types:
                continue
            rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def parse_weights(raw: str) -> tuple[float, float]:
    parts = [float(p.strip()) for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated weights (e.g. '0.5,0.5'), got '{raw}'.")
    return (parts[0], parts[1])


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _std(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def _get_git_info() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return commit, dirty
    except Exception:
        return None, None


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def aggregate_metrics(results: list[dict[str, Any]], compute_cis: bool = True) -> dict[str, Any]:
    """Aggregate retrieval and generation metrics overall (with 95% CIs + p50/p95 latency) and per type."""
    metric_keys = [
        "hit_rate",
        "mrr",
        "recall",
        "precision",
        "token_f1",
        "refusal_accuracy",
        "citation_hit",
        "citation_recall",
        "citation_precision",
        "llm_correctness",
        "llm_faithfulness",
        "latency_s",
    ]
    ci_keys = {"hit_rate", "mrr", "recall", "llm_correctness", "llm_faithfulness", "refusal_accuracy"}
    proportion_keys = {"hit_rate", "refusal_accuracy"}

    def summarize(items: list[dict[str, Any]], with_ci: bool) -> dict[str, Any]:
        summary: dict[str, Any] = {"count": len(items)}
        cis: dict[str, list[float]] = {}
        for key in metric_keys:
            vals = [float(it[key]) for it in items if it.get(key) is not None]
            summary[key] = round(_mean(vals), 4) if vals else None
            if with_ci and key in ci_keys and len(vals) >= 2:
                if key in proportion_keys and all(v in (0.0, 1.0) for v in vals):
                    ci_pair = wilson_ci(int(sum(vals)), len(vals))
                else:
                    ci_pair = bootstrap_ci(vals)
                if ci_pair is not None:
                    cis[key] = [ci_pair[0], ci_pair[1]]
        if with_ci and cis:
            summary["ci_95"] = cis
        lat_vals = [float(it["latency_s"]) for it in items if it.get("latency_s") is not None]
        if lat_vals:
            p50 = percentile(lat_vals, 50)
            p95 = percentile(lat_vals, 95)
            summary["p50_latency_s"] = round(p50, 4) if p50 is not None else None
            summary["p95_latency_s"] = round(p95, 4) if p95 is not None else None
        unans = [it for it in items if it.get("type") == "unanswerable" and it.get("refused") is not None]
        ans = [it for it in items if it.get("type") != "unanswerable" and it.get("refused") is not None]
        if unans:
            summary["unanswerable_refusal_rate"] = round(
                sum(1.0 for it in unans if it["refused"]) / len(unans), 4
            )
        if ans:
            summary["answerable_false_refusal_rate"] = round(
                sum(1.0 for it in ans if it["refused"]) / len(ans), 4
            )
        return summary

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r)

    return {
        "overall": summarize(results, with_ci=compute_cis),
        "by_type": {qtype: summarize(items, with_ci=False) for qtype, items in sorted(by_type.items())},
    }


def _fmt(val: float | None, as_pct: bool = False) -> str:
    if val is None:
        return "-"
    return f"{val * 100:.1f}%" if as_pct else f"{val:.3f}"


def _fmt_ci(summary: dict[str, Any], key: str, as_pct: bool = False) -> str:
    val = summary.get(key)
    if val is None:
        return "-"
    cis = summary.get("ci_95", {}).get(key)
    base = _fmt(val, as_pct=as_pct)
    if not cis:
        return base
    lo, hi = cis
    if as_pct:
        return f"{base} [{lo * 100:.1f}–{hi * 100:.1f}%]"
    return f"{base} [{lo:.3f}–{hi:.3f}]"


def print_summary_table(summary: dict[str, Any], config: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print(
        f"Eval Summary | split={config['split']} retriever={config['retriever']} "
        f"weights={config['weights']} search={config['search_type']} rerank={config['use_reranker']} "
        f"top_k={config['top_k']} model={config['model']} retrieval_only={config['retrieval_only']}"
    )
    print("=" * 96)
    overall = summary["overall"]
    print(
        f"Questions: {overall['count']} | "
        f"Hit@K: {_fmt_ci(overall, 'hit_rate', True)} | "
        f"MRR: {_fmt_ci(overall, 'mrr')} | "
        f"Recall@K: {_fmt_ci(overall, 'recall', True)} | "
        f"Prec@K: {_fmt(overall.get('precision'), True)}"
    )
    if not config["retrieval_only"]:
        print(
            f"Correctness(Judge): {_fmt_ci(overall, 'llm_correctness', True)} | "
            f"Faithfulness: {_fmt_ci(overall, 'llm_faithfulness', True)} | "
            f"Token F1: {_fmt(overall.get('token_f1'))} | "
            f"Refusal Acc: {_fmt_ci(overall, 'refusal_accuracy', True)} | "
            f"Citation Hit: {_fmt(overall.get('citation_hit'), True)}"
        )
        print(
            f"Latency: avg={_fmt(overall.get('latency_s'))}s "
            f"p50={_fmt(overall.get('p50_latency_s'))}s "
            f"p95={_fmt(overall.get('p95_latency_s'))}s"
        )
    print("-" * 96)
    header = (
        f"{'Type':<14} {'N':>3} {'Hit@K':>8} {'MRR':>7} {'Rec@K':>8} "
        f"{'Prec@K':>8} {'Corr':>8} {'Faith':>8} {'RefAcc':>8} {'F1':>7}"
    )
    print(header)
    print("-" * 96)
    for qtype, stats in summary["by_type"].items():
        print(
            f"{qtype:<14} {stats['count']:>3} "
            f"{_fmt(stats.get('hit_rate'), True):>8} "
            f"{_fmt(stats.get('mrr')):>7} "
            f"{_fmt(stats.get('recall'), True):>8} "
            f"{_fmt(stats.get('precision'), True):>8} "
            f"{_fmt(stats.get('llm_correctness'), True):>8} "
            f"{_fmt(stats.get('llm_faithfulness'), True):>8} "
            f"{_fmt(stats.get('refusal_accuracy'), True):>8} "
            f"{_fmt(stats.get('token_f1')):>7}"
        )
    print("=" * 96 + "\n")


def _run_single_pass(
    args: argparse.Namespace,
    dataset: list[dict[str, Any]],
    weights: tuple[float, float],
    judge_llm: Any,
    pass_label: str = "",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    prefix = f"[{pass_label}] " if pass_label else ""
    for idx, item in enumerate(dataset, start=1):
        qid = item["id"]
        question = item["question"]
        ground_truth = item["ground_truth"]
        relevant_sources = item.get("relevant_sources", [])
        relevant_pages = item.get("relevant_pages", [])
        qtype = item["type"]
        history = item.get("history") or None
        retries = 0

        if args.retrieval_only:
            can_rewrite = (not args.no_rewrite) and bool(history) and bool(os.getenv("GROQ_API_KEY"))
            if can_rewrite:
                (docs, _), latency_s, retries = call_with_retry_timed(
                    lambda: retrieve_chunks(
                        question=question,
                        chat_history=history,
                        model_name=args.model,
                        top_k=args.top_k,
                        retriever_mode=args.retriever,
                        weights=weights,
                        rewrite_query=True,
                        search_type=args.search_type,
                        embedding_model=args.embedding_model,
                        use_reranker=args.rerank,
                        rerank_candidate_k=args.rerank_candidates,
                    )
                )
            else:
                t0 = time.perf_counter()
                docs, _ = retrieve_chunks(
                    question=question,
                    chat_history=history,
                    model_name=args.model,
                    top_k=args.top_k,
                    retriever_mode=args.retriever,
                    weights=weights,
                    rewrite_query=False,
                    search_type=args.search_type,
                    embedding_model=args.embedding_model,
                    use_reranker=args.rerank,
                    rerank_candidate_k=args.rerank_candidates,
                )
                latency_s = time.perf_counter() - t0
            answer = None
        else:
            (answer, docs), latency_s, retries = call_with_retry_timed(
                lambda: ask_question(
                    question=question,
                    chat_history=history,
                    model_name=args.model,
                    top_k=args.top_k,
                    retriever_mode=args.retriever,
                    weights=weights,
                    search_type=args.search_type,
                    embedding_model=args.embedding_model,
                    use_reranker=args.rerank,
                    rerank_candidate_k=args.rerank_candidates,
                )
            )

        retrieved_citations = [
            {"source": src, "page": pg} for src, pg in (extract_source_page(d) for d in docs)
        ]
        ret_metrics = compute_retrieval_metrics(docs, relevant_sources, relevant_pages)

        row: dict[str, Any] = {
            "id": qid,
            "split": item.get("split", "dev"),
            "type": qtype,
            "question": question,
            "ground_truth": ground_truth,
            "relevant_sources": relevant_sources,
            "relevant_pages": relevant_pages,
            "retrieved_citations": retrieved_citations,
            "hit_rate": ret_metrics["hit_rate"] if ret_metrics else None,
            "mrr": ret_metrics["mrr"] if ret_metrics else None,
            "recall": ret_metrics["recall"] if ret_metrics else None,
            "precision": ret_metrics["precision"] if ret_metrics else None,
            "latency_s": round(latency_s, 4),
            "retries": retries,
            "answer": answer,
            "token_f1": None,
            "refused": None,
            "refusal_accuracy": None,
            "citation_hit": None,
            "citation_recall": None,
            "citation_precision": None,
            "llm_correctness": None,
            "llm_faithfulness": None,
            "correctness_reason": None,
            "faithfulness_reason": None,
        }

        if not args.retrieval_only and answer is not None:
            row["token_f1"] = round(compute_token_f1(answer, ground_truth), 4)
            ref_metrics = compute_refusal_metric(answer, qtype)
            row["refused"] = ref_metrics["refused"]
            row["refusal_accuracy"] = ref_metrics["refusal_accuracy"]

            cit_metrics = compute_citation_metrics(docs, relevant_sources, relevant_pages)
            if cit_metrics:
                row["citation_hit"] = cit_metrics["citation_hit"]
                row["citation_recall"] = cit_metrics["citation_recall"]
                row["citation_precision"] = cit_metrics["citation_precision"]

            if judge_llm is not None:
                if args.sleep > 0:
                    time.sleep(args.sleep)
                judged = judge_answer(
                    judge_llm=judge_llm,
                    question=question,
                    ground_truth=ground_truth,
                    answer=answer,
                    docs=docs,
                    question_type=qtype,
                )
                row["llm_correctness"] = judged["correctness"]
                row["llm_faithfulness"] = judged["faithfulness"]
                row["correctness_reason"] = judged["correctness_reason"]
                row["faithfulness_reason"] = judged["faithfulness_reason"]

            if args.sleep > 0 and idx < len(dataset):
                time.sleep(args.sleep)

        results.append(row)
        status = f"{prefix}[{idx}/{len(dataset)}] {qid} ({qtype}) hit={row['hit_rate']}"
        if row["llm_correctness"] is not None:
            status += f" corr={row['llm_correctness']} faith={row['llm_faithfulness']}"
        if row["refused"] is not None and qtype == "unanswerable":
            status += f" refused={row['refused']}"
        print(status)
    return results


def run_evaluation(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    dataset_path = Path(args.dataset)
    types_filter = {t.strip() for t in args.types.split(",") if t.strip()} if args.types else None
    dataset = load_dataset(dataset_path, limit=args.limit, types=types_filter, split=args.split)
    if not dataset:
        raise ValueError(f"No evaluation rows loaded from {dataset_path} (split={args.split}).")

    if args.chunk_size is not None or args.embedding_model != EMBEDDING_MODEL:
        cs = args.chunk_size or CHUNK_SIZE
        overlap = args.chunk_overlap if args.chunk_overlap is not None else max(40, int(cs * 0.15))
        print(
            f"Rebuilding ChromaDB with chunk_size={cs}, chunk_overlap={overlap}, "
            f"embedding_model={args.embedding_model}..."
        )
        docs = load_sample_documents()
        build_vector_store(
            docs,
            chunk_size=cs,
            chunk_overlap=overlap,
            embedding_model=args.embedding_model,
        )

    weights = parse_weights(args.weights)
    judge_llm = None
    if not args.retrieval_only and not args.no_judge:
        judge_llm = get_judge_llm(model_name=args.judge_model)

    repeats = max(1, int(args.repeats))
    repeat_summaries: list[dict[str, Any]] = []
    all_runs_results: list[list[dict[str, Any]]] = []
    for rep in range(1, repeats + 1):
        label = f"run {rep}/{repeats}" if repeats > 1 else ""
        rep_results = _run_single_pass(args, dataset, weights, judge_llm, pass_label=label)
        all_runs_results.append(rep_results)
        repeat_summaries.append(aggregate_metrics(rep_results)["overall"])

    results = all_runs_results[-1]
    summary = aggregate_metrics(results)
    if repeats > 1:
        agg_stats: dict[str, dict[str, float | None]] = {}
        for key in (
            "hit_rate",
            "mrr",
            "recall",
            "llm_correctness",
            "llm_faithfulness",
            "token_f1",
            "refusal_accuracy",
            "p50_latency_s",
            "p95_latency_s",
        ):
            vals = [float(s[key]) for s in repeat_summaries if s.get(key) is not None]
            if vals:
                s_val = _std(vals)
                agg_stats[key] = {
                    "mean": round(_mean(vals) or 0.0, 4),
                    "std": round(s_val, 4) if s_val is not None else 0.0,
                }
        summary["repeats"] = {"n": repeats, "per_run_overall": repeat_summaries, "mean_std": agg_stats}

    git_commit, git_dirty = _get_git_info()
    kb_chunks = get_store_chunk_count(get_vector_store(embedding_model=args.embedding_model))
    config = {
        "dataset": str(dataset_path),
        "dataset_sha256": _file_sha256(dataset_path),
        "split": args.split,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "kb_chunk_count": kb_chunks,
        "model": args.model,
        "judge_model": None if (args.retrieval_only or args.no_judge) else args.judge_model,
        "embedding_model": args.embedding_model,
        "top_k": args.top_k,
        "retriever": args.retriever,
        "weights": list(weights),
        "search_type": args.search_type,
        "use_reranker": args.rerank,
        "rerank_candidate_k": args.rerank_candidates if args.rerank else None,
        "chunk_size": args.chunk_size or CHUNK_SIZE,
        "chunk_overlap": (
            args.chunk_overlap
            if args.chunk_overlap is not None
            else (max(40, int(args.chunk_size * 0.15)) if args.chunk_size else CHUNK_OVERLAP)
        ),
        "retrieval_only": args.retrieval_only,
        "repeats": repeats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    payload = {"config": config, "summary": summary, "results": results}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_part = f"_{args.tag}" if args.tag else ""
    stem = f"{ts}{tag_part}"
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "id", "split", "type", "hit_rate", "mrr", "recall", "precision",
        "token_f1", "refused", "refusal_accuracy",
        "citation_hit", "citation_recall", "citation_precision",
        "llm_correctness", "llm_faithfulness", "latency_s", "retries",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in csv_fields})

    print_summary_table(summary, config)
    if repeats > 1:
        print(f"Repeat summary (n={repeats} runs):")
        for k, st in summary["repeats"]["mean_std"].items():
            print(f"  {k}: {st['mean']:.4f} ± {st['std']:.4f}")
    print(f"Saved JSON results to {json_path}")
    print(f"Saved CSV results  to {csv_path}")

    if args.min_hit_rate is not None:
        observed = summary["overall"].get("hit_rate")
        if observed is None or observed < args.min_hit_rate:
            raise SystemExit(
                f"CI gate failed: Hit@K={observed} < min_hit_rate={args.min_hit_rate}"
            )
    return payload, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG Chatbot benchmark.")
    parser.add_argument("--dataset", default="eval/dataset.jsonl", help="Path to JSONL benchmark dataset.")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all", help="Dataset split to run.")
    parser.add_argument("--model", default=DEFAULT_GROQ_MODEL, help="Generator Groq model ID.")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Judge Groq model ID.")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL, help="HuggingFace embedding model.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--retriever",
        choices=["hybrid", "vector", "bm25"],
        default="hybrid",
        help="Retriever mode.",
    )
    parser.add_argument(
        "--weights",
        default="0.5,0.5",
        help="Comma-separated weights for (vector,bm25) in hybrid mode.",
    )
    parser.add_argument(
        "--search-type",
        choices=["similarity", "mmr"],
        default="similarity",
        help="Chroma search type.",
    )
    parser.add_argument("--rerank", action="store_true", help="Enable cross-encoder reranking.")
    parser.add_argument("--rerank-candidates", type=int, default=12, help="Candidates fetched before reranking.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions.")
    parser.add_argument("--types", default=None, help="Comma-separated question types to run.")
    parser.add_argument("--retrieval-only", action="store_true", help="Run only deterministic retrieval metrics.")
    parser.add_argument("--no-rewrite", action="store_true", help="Skip LLM query rewriting in retrieval-only mode.")
    parser.add_argument("--no-judge", action="store_true", help="Run generation without LLM judge.")
    parser.add_argument("--sleep", type=float, default=0.75, help="Seconds to sleep between Groq API calls.")
    parser.add_argument("--repeats", type=int, default=1, help="Number of generation passes for mean±std.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Rebuild ChromaDB with this chunk size first.")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Chunk overlap when rebuilding ChromaDB.")
    parser.add_argument("--min-hit-rate", type=float, default=None, help="Fail if Hit@K drops below threshold.")
    parser.add_argument("--output-dir", default="eval/results", help="Directory for JSON/CSV outputs.")
    parser.add_argument("--tag", default="", help="Optional label for output filename.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
