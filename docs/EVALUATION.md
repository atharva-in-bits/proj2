# Evaluation

How LARP is measured, and the rules that keep phase comparisons fair. Measured numbers live in
`docs/BENCHMARK.md` (generated) and `results/benchmark/<eval>/*.json` (raw, per question).

## Datasets

| Set | Questions | Corpus | Status |
|---|---|---|---|
| `v1` | 5 | `data/sample_10k.pdf` (1 company) | Retired: ceiling reached (D-008) |
| `v2` | 26 | 4 synthetic 10-Ks (`data/corpus/`) | Kept unchanged for comparability with earlier runs |
| `v3` | 32 | same 4 documents | **Current synthetic set**: v2 + 6 new items (below) |
| `rw` | 34 | 4 genuine public PDFs (`data/real_world/`, see `SOURCES.json`) | **Current real-world set**, reported separately (below) |

v3 categories (counts): narrative 4, table_exact 4, table_multicolumn 3, table_section 2, footnote 4,
reverse_lookup 2, paraphrase 2, comparison 2, unanswerable 4, **numerical_derived 2, cross_section 1,
citation_sensitive 1, exact_identifier 1**.

**Ground truth independence.** `scripts/build_eval_dataset.py` computes every answer from the same
company profiles that `scripts/generate_sample_pdf.py` renders into the PDFs. The pipeline under test is
never used to produce ground truth. Data-contract tests (`tests/test_eval_dataset*.py`) prove that every
`key_fact` occurs on its expected page, that graded figures are unique to their company, that distractors
really occur in the corpus, and that derived answers (e.g. an operating margin) do **not** appear verbatim,
so they genuinely test arithmetic.

## Real-world set (`rw`) and the tuning / held-out split

`data/eval_real_world.json` asks 34 questions over genuine public documents: Berkshire Hathaway's 2023
10-K statements and 2023 shareholder letter, Texas Instruments' LM317 datasheet, and Apple's FY2023 10-K
statements. Source URLs, publisher, SHA-256 of the original file and the excerpted pages are in
`data/real_world/SOURCES.json`. The PDFs are not committed (third-party copyright);
`python scripts/fetch_real_world_corpus.py` downloads them, verifies the hashes and cuts the excerpts
deterministically.

Categories: table_exact, table_multicolumn, sign_negative (accounting parentheses), multi_page_table,
borderless_table, merged_cell, technical_identifier, derived, narrative, unanswerable.

**Ground truth** was read from the raw PyMuPDF text layer of each page, never from LARP's parser, and
`tests/test_eval_real_world.py` re-checks it the same way: every key fact is on its expected page, every
`negative_facts` value is printed in parentheses or with a minus, derived answers do not appear verbatim,
and unanswerable questions are absent from the document they ask about.

**Splits.** The extraction fixes of 2026-11-29 were developed while looking at three of these documents,
so their questions are **dev** data: a good score there is not an unbiased estimate. Apple's 10-K is
**held_out**: its questions were written from its raw text, and `phase2_structured_rag.py` was frozen
(SHA-256 recorded in D-017) before the parser was first run on it. Problems found on the held-out document
are documented, not fixed. No retrieval, chunking, reranking or generation parameter was tuned on any
real-world question. Synthetic and real-world scores are never averaged together.

**Sign-aware grading.** An item may list `negative_facts`. Such a fact only counts as found when the answer
states it as negative: in parentheses, with a minus, or next to a loss/decline word. "Gains of 67,899" for
a loss of 67,899 scores 0, not 1. The check is a regex and can be fooled by a loss word elsewhere in the
same sentence, so it is approximate (it errs towards accepting).

Identifier handling for technical documents is tested on the LM317 datasheet (`KCS`, `DCY`, `SOT-223`,
`RθJA`) and on a unit-test fixture (`ERR_CONNECTION_RESET`, `HTTP-429`, `v2.1.0`).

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
| answer coverage | p5: share of answerable questions with status `verified` or `partial`. p1-p4: share of answerable questions answered without a refusal | `evaluate_grounded`, `evaluate` |
| correct abstention | p5: share of unanswerable questions with status `rejected` or `abstained`. p1-p4: share refused without quoting a distractor | `evaluate_grounded`, `evaluate` |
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
# deterministic tests (unit + integration with local models); real-world tests skip until fetched
.\.venv\Scripts\python.exe scripts\fetch_real_world_corpus.py
.\.venv\Scripts\python.exe -m pytest -q
# retrieval-only checks per phase (no API key needed)
.\.venv\Scripts\python.exe phase3_hybrid_rag.py --retrieval-only --eval v3
# full benchmark (needs GEMINI_API_KEY): answers, then RAGAS, then cache latency; then the report
.\.venv\Scripts\python.exe phase6_benchmark.py --eval v3 --run --llm-delay 1
.\.venv\Scripts\python.exe phase6_benchmark.py --eval rw --run --llm-delay 1
.\.venv\Scripts\python.exe phase6_benchmark.py --eval v3 --ragas
.\.venv\Scripts\python.exe phase6_benchmark.py --eval rw --ragas
.\.venv\Scripts\python.exe phase6_benchmark.py --eval v3 --cache-run
.\.venv\Scripts\python.exe phase6_benchmark.py          # rewrites docs/BENCHMARK.md
```

The reranker question (does p4 beat p3 enough to pay for its latency?) is answered in the report by a
paired per-question comparison of p4 against p3, with a seeded bootstrap 95% confidence interval and
win/loss/tie counts, next to the latency difference.

## Provenance recorded in every result file

`date_utc`, `git_commit`, `git_dirty`, `python`, `platform`, `processor`, `cpu_count`, `llm_model`,
`embed_model`, `dataset_size`, `corpus_version`, `cache`, `seeds` (retrieval is deterministic; LLM
sampling uses provider defaults), plus per-row `llm_error` for excluded rows and `ragas_errors` for failed
judge calls.

## Reproducing the reliability checks

Run these commands from the repository root with the project environment active.

```powershell
python phase4_rerank_cache.py --eval rw --retrieval-only --no-rerank --repeats 1
python phase4_rerank_cache.py --eval rw --retrieval-only --rerank --repeats 1
python phase4_rerank_cache.py --eval rw --diagnose rw_aapl_accumulated_deficit_2023
python -m scripts.evaluate_cache
$env:RAGAS_JUDGE_MODEL="gemini-3.1-flash-lite"
$env:RAGAS_REQUESTS_PER_MINUTE="14"
python phase6_benchmark.py --eval v3 --ragas --concurrency 3
```

Diagnostics list one-based ranks by chunk ID. An absent rank means that stage did not retain that
candidate. The fact markers use the benchmark's existing text-match rule. In the Apple accumulated
deficit case the chunk containing the expected figure ranked first for BM25, dense search and fusion.
Reranking moved it to position 17, outside the four chunks sent to generation.

The cache evaluation records the exact probes, matches and similarities. Only seed questions are
stored. Original probes exposed qualifier collisions, and the additional Beacon probes were written
after implementing the guards. Separate results preserve the distinction between regression cases
and fresh probes. The contention section measures in-process warm hits, including embedding queue
time, at one and four clients. Latency depends on CPU load.

Grading checkpoints each batch in the phase JSON. Running again with the same judge retries missing
metrics and retains successful scores. The saved real-world run contains retrieval results only.
