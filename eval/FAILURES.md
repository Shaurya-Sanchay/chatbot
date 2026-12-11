# Error Analysis & Failure Taxonomy (`eval/FAILURES.md`)

This document categorizes every failure observed during development-set evaluation (`57 dev` questions over the 10-document, 760-chunk corpus) across:
- **Baseline (`Chunk 800/120`, `Hybrid 0.5/0.5`, `Top-K=4`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` judge):** [`20261211_103156_dev_baseline_800.json`](file:///Users/shauryasanchay/chatbot/eval/results/20261211_103156_dev_baseline_800.json) (`Hit@4 = 83.0%`, `Correctness = 83.3%`, `Faithfulness = 97.4%`, `Refusal Accuracy = 87.7%`).
- **Smaller-Chunk Experiment (`Chunk 500/75`, `1,170 chunks`):** [`20261211_104115_dev_chunk500.json`](file:///Users/shauryasanchay/chatbot/eval/results/20261211_104115_dev_chunk500.json) (`Hit@4 = 89.4%`, `Correctness = 80.7%`, `Faithfulness = 94.7%`, `Refusal Accuracy = 91.2%`).

---

## 1. Over-Refusals on Answerable Questions (Baseline `14.9%` False Refusal Rate, `7/47`)

Every single false refusal (`7` out of `47` answerable dev questions; `0` false-acceptances on the `10` unanswerable dev questions) occurred when **the relevant answer span was missing from the top-4 retrieved chunks** (`0` instances where the prompt refused when the answer was actually present in context). Thus the `14.9%` false-refusal rate is driven by retrieval recall (~`17%` page-level miss rate plus chunk-level misses on unpaginated/table files), not an overly strict refusal prompt:

| Question | Category | `hit_rate` | Root Cause | Evidence & Explanation |
| :--- | :--- | :---: | :--- | :--- |
| **`q23`** | `exact_term` | `1.0` | **Bad chunk / page-level split** | Retrieved `bert_devlin_2018.pdf` p7 (prose section 4.3) along with p6/p9, but missed the chunk containing **Table 3** (SQuAD 2.0 `BERTLARGE` EM/F1). Page-level `hit_rate` read `1.0`, yet the answer span was absent. |
| **`q32`** | `conceptual` | `0.0` | **Retrieval miss** | Retrieved Transformer p2, p10, BERT p3, BART p2 instead of **p6** (Positional Encoding). Paraphrased wording (*"capture token ordering"*) lacked the exact term *"positional encoding"*. Fixed by `Chunk 500` (`hit=1.0`). |
| **`q49`** | `multi_hop` | `0.0` | **Retrieval miss** | Retrieved `rag_lewis_2020.pdf` p6/p7/p10 and `dpr_karpukhin_2020.pdf` p4, crowding out both `rag_lewis_2020.pdf` p4 and `rag_and_langchain_faq.txt`. Fixed by `Chunk 500` (`hit=1.0, corr=1.0`). |
| **`q50`** | `multi_hop` | `1.0` | **Bad chunk (unpaginated file)** | Retrieved `about_kamalakar.txt` header/contact chunk (`page=None`), missing the later chunk describing the 2025 NumPy Neural Network Classifier. Fixed by `Chunk 500` (`hit=1.0, corr=1.0`). |
| **`q54`** | `multi_hop` | `0.0` | **Retrieval miss** | Missed both `lost_in_middle_liu_2023.pdf` p3 and p10; distractors (`self_rag`, `rag_lewis`, `dpr`) filled all 4 slots. |
| **`q61`** | `follow_up` | `1.0` | **Bad chunk (unpaginated file)** | After rewriting *"What datasets and loss function did he use in it?"*, retrieved `about_kamalakar.txt` chunk 1 (Education/Cricket) instead of the 2025 Neural Network chunk. Fixed by `Chunk 500` (`corr=1.0`). |
| **`q62`** | `follow_up` | `0.0` | **Query-rewrite / retrieval miss** | History contained a prior refusal turn (*"capital of Mars"*) plus Adam optimizer; retrieval pulled `attention_vaswani_2017.pdf` p8/p9 instead of p7 (`warmup_steps = 4000`). Fixed by `Chunk 500` (`hit=1.0, corr=1.0`). |

---

## 2. Weakest Categories Analysis (`multi_hop` `55.6%`, `follow_up` `68.8%`)

- **`multi_hop` (`55.6%` correctness, `66.7%` Hit@4, `44.4%` Recall@4):** All `4` failures (`q46`, `q49`, `q50`, `q51`, `q54` — 3 refusals + 2 partial `0.5` answers) suffered from missing at least one of the two required chunks/pages (`Recall@4 = 44.4%`), except `q52` which matched an Appendix page.
- **`follow_up` (`68.8%` correctness despite `87.5%` dev Hit@4):** Five of 8 queries (`q60`, `q63`, `q64`, `q65`, `q66`) scored `1.0` correctness. All 3 misses were retrieval/chunking gaps rather than prompt inability to use conversation history: `q59` hit p4's equation chunk but missed p4's decoding-strategy chunk (`0.5`), `q61` hit `about_kamalakar.txt` chunk 1 instead of chunk 2 (`0.0`), and `q62` drifted to p8/p9 after a prior refusal turn (`0.0`).

### Partial / Incorrect Answers (`corr = 0.0` or `0.5` without Refusal)

| Question | Category | `corr` / `faith` | Root Cause | Explanation |
| :--- | :--- | :---: | :--- | :--- |
| **`q34`** | `conceptual` | `0.5 / 1.0` | **Multi-source dilution** | Retrieved 1 chunk of `rag_and_langchain_faq.txt` + 2 chunks of `self_rag_asai_2023.pdf`; model summarized Self-RAG's motivation (*reduces factual errors, off-the-shelf LMs*) and omitted easy document updates without retraining. |
| **`q36`** | `conceptual` | `0.5 / 1.0` | **Partial retrieval** | Mentioned parallel heads and `d_model/h=64`, omitting the explicit linear projections and single-head averaging inhibition from p4/p5. |
| **`q46`** | `multi_hop` | `0.5 / 0.5` | **Retrieval miss (p4) + LLM conflation** | Retrieved p6 (Jeopardy results) and p17 (Appendix A greedy QA decoding), missing **p4** (RAG-Token standard beam search vs. Thorough/Fast Decoding). Model erroneously applied p17's QA greedy decoding note to RAG-Token. |
| **`q51`** | `multi_hop` | `0.5 / 1.0` | **Multi-hop recall miss (`rec=0.5`)** | Retrieved DPR p5 (Table 2) but missed p8 (Table 4), so the model correctly answered Part 1 and refused Part 2. |
| **`q59`** | `follow_up` | `0.5 / 1.0` | **Missing fine-grained chunk on p4** | Retrieved p4's top chunk (marginalization equations) but not the decoding subsection naming *Thorough* and *Fast Decoding*. |

---

## 3. Chunking Trade-off Failures (`Chunk 500/75` Experiment)

While `Chunk 500` improved dev `Hit@4` (`83.0% -> 89.4%`) and reduced false refusals (`14.9% -> 10.6%`), overall LLM Correctness was slightly lower (`83.3% -> 80.7%`, paired delta `-2.6%`, 95% CI `[-13.2%, +8.8%]` — well within noise, suggestive only) and `exact_term` correctness fell from `90.0%` to `70.0%`:
- **`q16` (`corr=0.0` vs `1.0` at 800):** Table 2 in `attention_vaswani_2017.pdf` p8 was split across 500-char chunks, separating the `Transformer (big)` row from its column headers/FLOPs.
- **`q20` (`corr=0.0` vs `1.0` at 800):** Table 6 in `rag_lewis_2020.pdf` p8 split `RAG-Token-BM25` from its `NQ` and `FVR-2` metrics.
- **`q35`, `q36` (`corr=0.0`):** Splitting explanatory paragraphs into 500-char fragments dropped the conclusion sentence on `Retrieval Collapse` (`q35`) and multi-head subspace projection (`q36`).

**Hypothesis from dev error analysis:** Keep `Chunk 800 / 120` to preserve tables and dense explanations intact, and test a **Cross-Encoder Reranker (`12 -> 4`)** (`ms-marco-MiniLM-L-6-v2`) to recover missed chunks (`dev Hit@4: 80.9% -> 89.4%`, paired `MRR` delta `+0.101`, 95% CI `[+0.002, +0.202]`). End-to-end held-out `test` verification remains pending Groq quota reset.

---

## 4. Label & Judge Bugs Caught During Audit

1. **Incomplete `relevant_pages` labels fixed:**
   - `q07`, `q08`, `q52` (`bert_devlin_2018.pdf`, `dev`): Main-body facts (`800M BooksCorpus + 2,500M Wikipedia`, `15%` masking, `BERT vs GPT`) are restated verbatim in the Appendix (`p12`, `p13`, `p14`, `p16`). Added the Appendix pages to `relevant_pages`.
   - `q40` (`lost_in_middle_liu_2023.pdf`, `dev`): The U-shaped curve is also explicitly summarized on `p9` (`Figure 10`), in addition to `p1` and `p5`. Added `9` to `relevant_pages`.
   - `q67` (`lost_in_middle_liu_2023.pdf`, `test`): Extended context token limits (`16K` / `100K` vs `4K` / `8K`) are explicitly stated on `p6` as well as Figure 5 on `p5`. Updated `relevant_pages` to `[5, 6]`.
2. **Judge calibration bug (`q71`):**
   - On `q71` (unanswerable WMT EN-JA BLEU), `qwen/qwen3.8-27b` wrote `"The candidate's refusal is consistent with the retrieved context..."` yet output `"faithfulness": 0.0`. Across 25 audited reference samples ([`eval/reference_labels.jsonl`](file:///Users/shauryasanchay/chatbot/eval/reference_labels.jsonl)), `qwen/qwen3.8-27b` matched the reference labels on **25 of 25** correctness judgments (`kappa = 1.0`) and **24 of 25** faithfulness judgments (`1` error on `q71`).
