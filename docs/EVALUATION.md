# Evaluation

How LARP is measured, and the rules that keep phase comparisons fair. Measured numbers live in
`docs/BENCHMARK.md` (generated) and `results/benchmark/*.json` (raw, per question).

## Datasets

| Set | Questions | Corpus | Status |
|---|---|---|---|
| `v1` | 5 | `data/sample_10k.pdf` (1 company) | Retired: ceiling reached (D-008) |
| `v2` | 26 | 4 synthetic 10-Ks (`data/corpus/`) | Kept unchanged for comparability with earlier runs |
| `v3` | 32 | same 4 documents | **Current**: v2 + 6 new items (below) |

v3 categories (counts): narrative 4, table_exact 4, table_multicolumn 3, table_section 2, footnote 4,
reverse_lookup 2, paraphrase 2, comparison 2, unanswerable 4, **numerical_derived 2, cross_section 1,
citation_sensitive 1, exact_identifier 1**.

**Ground truth independence.** `scripts/build_eval_dataset.py` computes every answer from the same
company profiles that `scripts/generate_sample_pdf.py` renders into the PDFs. The pipeline under test is
never used to produce ground truth. Data-contract tests (`tests/test_eval_dataset*.py`) prove that every
`key_fact` occurs on its expected page, that graded figures are unique to their company, that distractors
really occur in the corpus, and that derived answers (e.g. an operating margin) do **not** appear verbatim,
so they genuinely test arithmetic.

No technical-documentation PDFs are available, so the eval has no technical-doc category. Identifier
handling (`ERR_CONNECTION_RESET`, `HTTP-429`, `v2.1.0`) is tested on a fixture only.

## Phase ladder (same documents, questions and generator)

| Config | What changes | Code |
|---|---|---|
| p1 | Naive 500/50-char windows, dense only | `phase1_naive_rag.py` |
| p2 | Structure-aware nodes (Markdown parents, row children, semantic prose), dense only | `phase2_structured_rag.py` |
| p3 | + BM25 and RRF | `phase3_hybrid_rag.py` |
| p4 | + cross-encoder rerank 20 → 4 | `phase4_rerank_cache.py` |
| p5 | + structured claims, citation validation, numeric checks, NLI | `phase5_grounded_citations.py` |

Fairness rules:
- Generator `gemini-3.5-flash-lite` for every phase (pinned in `.env`, recorded in every result file).
- Top-k = 4 contexts for every phase.
- **Cache disabled** for all quality runs. Cache latency is measured separately (`--cache-run`): a cold pass
  over all questions with an empty cache, then a warm pass with the same questions.
- p1–p4 use the free-text prompt. p5 uses the structured prompt, because structured output *is* the
  layer under test.
- RAGAS grades every answerable question that has an answer string, **including refusals** ("I don't
  know" / "Insufficient evidence"), in every phase. Excluding refusals would flatter whichever phase
  refuses most.

## Metrics

| Metric | Definition | Where |
|---|---|---|
| page_hit@4 | Any of the 4 contexts lies on an expected (document, page) | `retrieval_metrics` |
| recall@4 | Fraction of expected (document, page) pairs covered by the 4 contexts | `retrieval_metrics` |
| MRR@4 | 1 / rank of the first context on an expected page (0 if none) | `retrieval_metrics` |
| fact_recall@4 | Fraction of exact key facts present in the text the LLM sees | `retrieval_metrics` |
| answer accuracy | Key facts (+ derived facts) present in the answer; for unanswerable items, 1 if refused and no distractor | `score_answer` |
| distractor hits | Answers quoting a trap figure (wrong year / company) | `score_answer` |
| false refusals | Answerable questions answered with a refusal | `score_answer` |
| answer coverage (p5) | Share of answerable questions with status `verified` or `partial` | `evaluate_grounded` |
| correct abstention (p5) | Share of unanswerable questions with status `rejected` or `abstained` | `evaluate_grounded` |
| citation validity (p5) | Valid citations / all citations returned by the generator | `evaluate_grounded` |
| unsupported claim rate (p5) | Claims that failed any check / all claims | `evaluate_grounded` |
| RAGAS faithfulness | Share of answer statements supported by the contexts (LLM judge) | `phase6_benchmark.grade_row` |
| RAGAS context recall | Share of reference statements attributable to the contexts (LLM judge) | `phase6_benchmark.grade_row` |
| RAGAS answer relevancy | Similarity of questions regenerated from the answer to the real question (`AnswerRelevancy`, the RAGAS 0.4.x name for Response Relevancy) | `phase6_benchmark.grade_row` |
| latency | Per-stage P50/P95: retrieval stages, rerank, generation, citation validation, NLI, total | result JSON |

Answer coverage is reported next to every verification metric, so a verifier that rejects everything
cannot look good: its unsupported-claim rate would be 0 but its coverage would collapse too.

## Commands

```powershell
# deterministic tests (unit + integration with local models)
.\.venv\Scripts\python.exe -m pytest -q
# retrieval-only checks per phase (no API key needed)
.\.venv\Scripts\python.exe phase3_hybrid_rag.py --retrieval-only --eval v3
# full benchmark on v3 (needs GEMINI_API_KEY), then RAGAS, then cache latency
$env:BENCH_EVAL="v3"; .\.venv\Scripts\python.exe phase6_benchmark.py --run --repeats 1
$env:BENCH_EVAL="v3"; .\.venv\Scripts\python.exe phase6_benchmark.py --ragas
$env:BENCH_EVAL="v3"; .\.venv\Scripts\python.exe phase6_benchmark.py --cache-run
```

## Provenance recorded in every result file

`date_utc`, `git_commit`, `git_dirty`, `python`, `platform`, `processor`, `cpu_count`, `llm_model`,
`embed_model`, `dataset_size`, `corpus_version`, `cache`, `seeds` (retrieval is deterministic; LLM
sampling uses provider defaults), plus per-row `llm_error` for excluded rows and `ragas_errors` for failed
judge calls.
