"""Retrieval and generation evaluation metrics for the Hybrid RAG Chatbot."""

from __future__ import annotations

import json
import math
import os
import random
import re
import string
import time
from collections import Counter
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from src.rag_chain import format_docs

DEFAULT_JUDGE_MODEL = "qwen/qwen3.8-27b"

_ARTICLES = {"a", "an", "the"}
_REFUSAL_PATTERNS = (
    "i don't have that information",
    "i do not have that information",
    "not in the knowledge base",
    "not mentioned in the",
    "not provided in the",
    "no relevant information",
    "does not contain information",
    "doesn't contain information",
    "does not mention",
    "cannot answer this",
    "cannot be answered from the",
    "couldn't generate a response",
)

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial RAG evaluation judge.
Score the candidate answer on two dimensions using ONLY the provided question, ground truth answer, and retrieved context.

Return ONLY valid JSON with these exact keys:
{
  "correctness": <float: 0.0, 0.5, or 1.0>,
  "correctness_reason": "<one concise sentence>",
  "faithfulness": <float: 0.0, 0.5, or 1.0>,
  "faithfulness_reason": "<one concise sentence>"
}

Scoring rules:
1. correctness:
   - If question_type is "unanswerable":
     * 1.0 if the candidate clearly refuses / states the knowledge base lacks the information without guessing or fabricating facts.
     * 0.0 if the candidate attempts to answer or invents details.
   - Otherwise (answerable questions):
     * 1.0 if the candidate captures all essential facts and numbers from the ground_truth accurately.
     * 0.5 if partially correct (gets part of the answer right but misses a key sub-part or has minor imprecision).
     * 0.0 if factually wrong, irrelevant, or wrongly refuses to answer.
2. faithfulness (groundedness against retrieved_context):
   - 1.0 if every factual claim in the candidate answer is directly supported by retrieved_context (or if the candidate cleanly refuses when retrieved_context lacks the answer).
   - 0.5 if mostly supported by retrieved_context but includes minor unverified extrapolation.
   - 0.0 if it states factual claims not supported by or contradicting retrieved_context."""


def extract_source_page(doc: Document) -> tuple[str, int | None]:
    """Return (source_filename, 1-indexed page number or None) for a Document."""
    source = str(doc.metadata.get("source", "unknown"))
    page = doc.metadata.get("page")
    page_num = page + 1 if isinstance(page, int) else None
    return source, page_num


def build_relevant_targets(
    relevant_sources: list[str],
    relevant_pages: list[int] | None = None,
) -> set[tuple[str, int | None]]:
    """Build normalized (source, 1-indexed page_or_None) ground-truth targets."""
    if not relevant_sources:
        return set()
    pages = relevant_pages or []
    targets: set[tuple[str, int | None]] = set()
    for src in relevant_sources:
        if src.lower().endswith((".txt", ".md")) or not pages:
            targets.add((src, None))
        else:
            for p in pages:
                targets.add((src, int(p)))
    return targets


def _match_target(
    doc_pair: tuple[str, int | None],
    targets: set[tuple[str, int | None]],
) -> tuple[str, int | None] | None:
    if doc_pair in targets:
        return doc_pair
    if (doc_pair[0], None) in targets:
        return (doc_pair[0], None)
    return None


def compute_retrieval_metrics(
    docs: list[Document],
    relevant_sources: list[str],
    relevant_pages: list[int] | None = None,
) -> dict[str, float] | None:
    """Compute Hit Rate@K, MRR, Target Recall@K, and Chunk Precision@K for answerable queries."""
    targets = build_relevant_targets(relevant_sources, relevant_pages)
    if not targets:
        return None

    first_relevant_rank: int | None = None
    relevant_chunk_count = 0
    matched_targets: set[tuple[str, int | None]] = set()

    for rank, doc in enumerate(docs, start=1):
        matched = _match_target(extract_source_page(doc), targets)
        if matched is not None:
            relevant_chunk_count += 1
            matched_targets.add(matched)
            if first_relevant_rank is None:
                first_relevant_rank = rank

    hit_rate = 1.0 if first_relevant_rank is not None else 0.0
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
    recall = len(matched_targets) / len(targets)
    precision = (relevant_chunk_count / len(docs)) if docs else 0.0

    return {
        "hit_rate": hit_rate,
        "mrr": mrr,
        "recall": recall,
        "precision": precision,
    }


def _normalize_tokens(text: str) -> list[str]:
    lowered = text.lower()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    return [tok for tok in no_punct.split() if tok not in _ARTICLES]


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute SQuAD-style normalized token-level F1 score."""
    pred_tokens = _normalize_tokens(prediction)
    gold_tokens = _normalize_tokens(ground_truth)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def is_refusal(answer: str) -> bool:
    """Detect whether the generated response is a grounded refusal."""
    normalized = " ".join(answer.lower().split())
    return any(pattern in normalized for pattern in _REFUSAL_PATTERNS)


def compute_refusal_metric(answer: str, question_type: str) -> dict[str, float | bool]:
    """Evaluate whether refusal behavior matches question answerability."""
    refused = is_refusal(answer)
    is_unanswerable = question_type == "unanswerable"
    correct = (refused == is_unanswerable)
    return {
        "refused": refused,
        "is_unanswerable": is_unanswerable,
        "refusal_accuracy": 1.0 if correct else 0.0,
    }


def compute_citation_metrics(
    docs: list[Document],
    relevant_sources: list[str],
    relevant_pages: list[int] | None = None,
) -> dict[str, float] | None:
    """Measure whether cited (source, page) labels cover ground-truth sources/pages."""
    retrieval = compute_retrieval_metrics(docs, relevant_sources, relevant_pages)
    if retrieval is None:
        return None
    return {
        "citation_hit": retrieval["hit_rate"],
        "citation_recall": retrieval["recall"],
        "citation_precision": retrieval["precision"],
    }


def get_judge_llm(model_name: str = DEFAULT_JUDGE_MODEL) -> ChatGroq:
    """Instantiate the Groq judge model at temperature 0 with JSON object output."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in environment / .env.")
    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.0,
        "groq_api_key": api_key,
        "request_timeout": 45,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if "gpt-oss" in model_name:
        kwargs["reasoning_effort"] = "low"
    return ChatGroq(**kwargs)


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge response was not valid JSON: {raw_text[:300]}")
        parsed = json.loads(match.group(0))

    return {
        "correctness": float(parsed.get("correctness", 0.0)),
        "correctness_reason": str(parsed.get("correctness_reason", "")),
        "faithfulness": float(parsed.get("faithfulness", 0.0)),
        "faithfulness_reason": str(parsed.get("faithfulness_reason", "")),
    }


def call_with_retry(fn, max_retries: int = 5, base_delay: float = 3.0):
    """Invoke a Groq API callable with exponential backoff on rate limits."""
    result, _, _ = call_with_retry_timed(fn, max_retries=max_retries, base_delay=base_delay)
    return result


def _parse_retry_after_seconds(msg: str) -> float | None:
    """Extract Groq 'Please try again in XmYs' wait duration if present."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg)
    if not match:
        return None
    mins = int(match.group(1) or 0)
    secs = float(match.group(2))
    return mins * 60.0 + secs


def call_with_retry_timed(fn, max_retries: int = 5, base_delay: float = 4.0) -> tuple[Any, float, int]:
    """Invoke callable with retry backoff and return (result, successful_call_latency_s, retries)."""
    for attempt in range(max_retries + 1):
        try:
            t0 = time.perf_counter()
            res = fn()
            return res, time.perf_counter() - t0, attempt
        except Exception as exc:
            msg = str(exc).lower()
            is_retryable = any(
                token in msg for token in ("429", "rate limit", "rate_limit", "too many requests", "timeout", "503")
            )
            if not is_retryable or attempt == max_retries:
                raise
            hinted = _parse_retry_after_seconds(msg)
            if hinted is not None and hinted <= 90.0:
                wait_s = hinted + 2.0
            elif hinted is not None and hinted > 90.0:
                raise
            else:
                wait_s = base_delay * (2**attempt)
            time.sleep(wait_s)


def percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100) for a non-empty list of floats."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Compute deterministic percentile bootstrap confidence interval for the mean."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, int(alpha * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha) * n_boot))
    return round(means[lo_idx], 4), round(means[hi_idx], 4)


def paired_comparison(
    values_a: list[float],
    values_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | tuple[float, float] | None]:
    """Compare two paired metric lists via mean delta, paired bootstrap 95% CI, and exact McNemar p-value (for binary)."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("Paired value lists must be non-empty and equal length.")
    deltas = [b - a for a, b in zip(values_a, values_b)]
    mean_delta = sum(deltas) / len(deltas)
    delta_ci = bootstrap_ci(deltas, n_boot=n_boot, seed=seed)

    is_binary = all(v in (0.0, 1.0) for v in values_a + values_b)
    mcnemar_p: float | None = None
    b_wins = sum(1 for a, b in zip(values_a, values_b) if b > a)
    a_wins = sum(1 for a, b in zip(values_a, values_b) if a > b)
    if is_binary:
        discordant = b_wins + a_wins
        if discordant == 0:
            mcnemar_p = 1.0
        else:
            k = min(b_wins, a_wins)
            tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5**discordant)
            mcnemar_p = min(1.0, 2.0 * tail)
    return {
        "n": float(len(deltas)),
        "mean_a": round(sum(values_a) / len(values_a), 4),
        "mean_b": round(sum(values_b) / len(values_b), 4),
        "delta": round(mean_delta, 4),
        "delta_ci_95": delta_ci,
        "a_only_wins": float(a_wins),
        "b_only_wins": float(b_wins),
        "mcnemar_p": round(mcnemar_p, 4) if mcnemar_p is not None else None,
    }


def compute_agreement(human_labels: list[float], judge_labels: list[float]) -> dict[str, float]:
    """Compute exact agreement and Cohen's kappa between binarized (>=0.5 -> 1, <0.5 -> 0) labels."""
    if len(human_labels) != len(judge_labels) or not human_labels:
        raise ValueError("Human and judge label lists must be non-empty and equal length.")
    h_bin = [1 if v >= 0.5 else 0 for v in human_labels]
    j_bin = [1 if v >= 0.5 else 0 for v in judge_labels]
    n = len(h_bin)
    po = sum(1 for a, b in zip(h_bin, j_bin) if a == b) / n
    p_h1 = sum(h_bin) / n
    p_j1 = sum(j_bin) / n
    pe = p_h1 * p_j1 + (1.0 - p_h1) * (1.0 - p_j1)
    kappa = 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)
    exact_match = sum(1 for a, b in zip(human_labels, judge_labels) if abs(a - b) < 1e-6) / n
    mae = sum(abs(a - b) for a, b in zip(human_labels, judge_labels)) / n
    return {
        "n": float(n),
        "binary_agreement": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "exact_score_agreement": round(exact_match, 4),
        "mae": round(mae, 4),
    }


def judge_answer(
    judge_llm: ChatGroq,
    question: str,
    ground_truth: str,
    answer: str,
    docs: list[Document],
    question_type: str,
) -> dict[str, Any]:
    """Use the judge LLM (temperature=0, strict JSON) to grade correctness and faithfulness."""
    context_text = format_docs(docs) if docs else "(No chunks retrieved)"
    user_payload = json.dumps(
        {
            "question_type": question_type,
            "question": question,
            "ground_truth": ground_truth,
            "candidate_answer": answer,
            "retrieved_context": context_text,
        },
        ensure_ascii=False,
    )
    messages = [
        ("system", JUDGE_SYSTEM_PROMPT),
        ("human", user_payload),
    ]
    response = call_with_retry(lambda: judge_llm.invoke(messages))
    raw_content = response.content if hasattr(response, "content") else str(response)
    return _parse_judge_json(raw_content)
