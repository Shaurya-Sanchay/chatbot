"""Generate benchmark summary charts from saved evaluation JSON/CSV results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = Path("eval/results")
CHARTS_DIR = Path("eval/charts")


def _latest_matching(pattern: str) -> Path | None:
    matches = sorted(RESULTS_DIR.glob(pattern))
    return matches[-1] if matches else None


def plot_retriever_ablation() -> None:
    csv_path = RESULTS_DIR / "ablation_dev_retrieval.csv"
    if not csv_path.exists():
        return

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    keep = [
        "BM25 only",
        "Vector only",
        "Hybrid (0.5 Vec / 0.5 BM25)",
        "Hybrid + MMR",
        "Chunk 500 (overlap 75)",
        "BGE-Small-EN-v1.5 (Chunk 800)",
        "Hybrid + CrossEncoder Rerank (12->4)",
    ]
    by_label = {r["label"]: r for r in rows}
    selected = [by_label[k] for k in keep if k in by_label]
    if not selected:
        return

    short_names = {
        "BM25 only": "BM25",
        "Vector only": "Vector",
        "Hybrid (0.5 Vec / 0.5 BM25)": "Hybrid\n(0.5/0.5)",
        "Hybrid + MMR": "Hybrid\n+ MMR",
        "Chunk 500 (overlap 75)": "Chunk\n500",
        "BGE-Small-EN-v1.5 (Chunk 800)": "BGE\nSmall",
        "Hybrid + CrossEncoder Rerank (12->4)": "Hybrid +\nReranker",
    }

    labels = [short_names.get(r["label"], r["label"]) for r in selected]
    hit_rates = [float(r["hit_rate"]) * 100 for r in selected]
    mrrs = [float(r["mrr"]) * 100 for r in selected]

    x = list(range(len(labels)))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    b1 = ax.bar([i - w / 2 for i in x], hit_rates, width=w, label="Hit@4 (%)", color="#2563eb")
    b2 = ax.bar([i + w / 2 for i in x], mrrs, width=w, label="MRR (×100)", color="#10b981")

    ax.set_ylim(45, 104)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_title("Dev-Split Retrieval Ablations (57 Questions, 760 Chunks, 10 Docs)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "retriever_ablation.png")
    plt.close(fig)


def plot_dev_vs_test_retrieval() -> None:
    dev_csv = RESULTS_DIR / "ablation_dev_retrieval.csv"
    test_csv = RESULTS_DIR / "ablation_test_retrieval.csv"
    if not (dev_csv.exists() and test_csv.exists()):
        return

    with dev_csv.open("r", encoding="utf-8") as f:
        dev_rows = {r["label"]: r for r in csv.DictReader(f)}
    with test_csv.open("r", encoding="utf-8") as f:
        test_rows = {r["label"]: r for r in csv.DictReader(f)}

    pairs = [
        ("BM25", "BM25 only", "BM25 only"),
        ("Vector", "Vector only", "Vector only"),
        ("Hybrid\n(0.5/0.5)", "Hybrid (0.5 Vec / 0.5 BM25)", "Hybrid (0.5/0.5)"),
        ("Hybrid\n+ MMR", "Hybrid + MMR", "Hybrid + MMR"),
        ("Hybrid +\nRerank", "Hybrid + CrossEncoder Rerank (12->4)", "Hybrid + Rerank (12->4)"),
        ("Chunk 500\n+ Rerank", "Chunk 500 + CrossEncoder Rerank", "Chunk 500 + Rerank"),
        ("BGE\nSmall", "BGE-Small-EN-v1.5 (Chunk 800)", "BGE-Small-EN-v1.5 (800)"),
    ]
    labels, dev_hits, test_hits = [], [], []
    for short, d_key, t_key in pairs:
        if d_key in dev_rows and t_key in test_rows:
            labels.append(short)
            dev_hits.append(float(dev_rows[d_key]["hit_rate"]) * 100)
            test_hits.append(float(test_rows[t_key]["hit_rate"]) * 100)

    x = list(range(len(labels)))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    b1 = ax.bar([i - w / 2 for i in x], dev_hits, width=w, label="Dev Hit@4 (n=47 ans.)", color="#64748b")
    b2 = ax.bar([i + w / 2 for i in x], test_hits, width=w, label="Held-Out Test Hit@4 (n=23 ans.)", color="#2563eb")
    ax.set_ylim(55, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Hit Rate@4 (%)")
    ax.set_title("Dev vs. Held-Out Test Retrieval Hit@4 (760+ Chunks, 10 Docs)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "dev_vs_test_retrieval.png")
    plt.close(fig)


def plot_chunk_and_model_tradeoffs() -> None:
    d800_p = _latest_matching("*_dev_baseline_800.json")
    d500_p = _latest_matching("*_dev_chunk500.json")
    m20_p = _latest_matching("*_openai_gpt-oss-20b.json")
    m120_p = _latest_matching("*_openai_gpt-oss-120b.json")
    if not (d800_p and d500_p and m20_p and m120_p):
        return

    d800 = json.loads(d800_p.read_text(encoding="utf-8"))["summary"]["overall"]
    d500 = json.loads(d500_p.read_text(encoding="utf-8"))["summary"]["overall"]
    m20 = json.loads(m20_p.read_text(encoding="utf-8"))["summary"]["overall"]
    m120 = json.loads(m120_p.read_text(encoding="utf-8"))["summary"]["overall"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    # Panel 1: Dev Chunk 800 vs Chunk 500 Retrieval-vs-Generation inversion
    cats = ["Hit@4", "Correctness", "Faithfulness", "Refusal Acc"]
    v800 = [d800["hit_rate"] * 100, d800["llm_correctness"] * 100, d800["llm_faithfulness"] * 100, d800["refusal_accuracy"] * 100]
    v500 = [d500["hit_rate"] * 100, d500["llm_correctness"] * 100, d500["llm_faithfulness"] * 100, d500["refusal_accuracy"] * 100]
    x = list(range(len(cats)))
    w = 0.35
    b1 = ax1.bar([i - w / 2 for i in x], v800, width=w, label="Chunk 800 / 120", color="#2563eb")
    b2 = ax1.bar([i + w / 2 for i in x], v500, width=w, label="Chunk 500 / 75", color="#f59e0b")
    ax1.set_ylim(65, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Dev End-to-End: Chunk 800 vs. 500 (57 Questions)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    # Panel 2: Latency vs Correctness/Faithfulness (20B vs 120B on 32q benchmark)
    pts = [
        ("gpt-oss-20b\n(1.60s avg)", m20["latency_s"], m20["llm_correctness"] * 100, m20["llm_faithfulness"] * 100, "#2563eb"),
        ("gpt-oss-120b\n(8.53s avg)", m120["latency_s"], m120["llm_correctness"] * 100, m120["llm_faithfulness"] * 100, "#7c3aed"),
    ]
    for label, lat, corr, faith, col in pts:
        ax2.scatter([lat], [corr], s=140, color=col, marker="o", label=f"{label.splitlines()[0]} Correctness")
        ax2.scatter([lat], [faith], s=140, color=col, marker="^", label=f"{label.splitlines()[0]} Faithfulness")
        ax2.annotate(f"Corr {corr:.1f}%", xy=(lat, corr), xytext=(8, -4), textcoords="offset points", fontsize=8)
        ax2.annotate(f"Faith {faith:.1f}%", xy=(lat, faith), xytext=(8, 4), textcoords="offset points", fontsize=8)
    ax2.set_xlim(0, 11)
    ax2.set_ylim(78, 98)
    ax2.set_xlabel("Avg End-to-End Latency (seconds / query)")
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Model Tradeoff: 20B vs. 120B (32q Benchmark)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "chunk_and_model_tradeoffs.png")
    plt.close(fig)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_retriever_ablation()
    plot_dev_vs_test_retrieval()
    plot_chunk_and_model_tradeoffs()
    print(f"Generated charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
