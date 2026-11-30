# Known Limitations

Honest boundaries of what is implemented and verified. Each item says what happens today.

## Documents and parsing
- **Scanned PDFs / OCR: not supported.** Extraction uses the PDF text layer. A scanned page yields no
  text and therefore no nodes.
- **Table detection is PyMuPDF's** (`page.find_tables()`). Since 2026-11-29 the body cells are rebuilt
  from word coordinates, which repairs four failures reproduced on real PDFs (dev split): `$` / value /
  `)` fragment columns (signs were lost), merged MIN/MAX cells, borderless tables collapsed into one row
  of multi-line cells, and dot leaders. What is **not** repaired:
  - **Held-out Apple 10-K balance sheet and cash-flow statement**: `find_tables()` folds most rows into
    one header cell, and the remaining rows hold both years in one cell (`(214) (3,068)`). Year
    attribution is lost for those rows. Found on the held-out document and deliberately left unfixed so
    the split stays held out.
  - **Deeply nested datasheet tables** (LM317 "Electrical Characteristics"): most values land in the
    right MIN/TYP/MAX column, but some ripple-rejection values shift by one column, the unit appears on one
    sub-row only, and a spanning text cell can be split ("Internally | limited").
  - A table `find_tables()` does not detect at all becomes prose; its row/column structure is lost.
- **Multi-page table continuation is a heuristic**: a table on the next page, untitled or with the same
  title, whose columns equal the previous table's, joins that table's `table_id` (exercised by the
  Berkshire balance sheet, `tests/test_real_world_ingestion.py`). Anything else stays a separate table.
- **Table titles** come from the nearest all-bold block above the table, which on real filings can be the
  company line ("Apple Inc.") or include a line above the title ("and Subsidiaries CONSOLIDATED BALANCE
  SHEETS").
- **Extraction speed**: 20-28 s per real document on this CPU, dominated by `find_tables()` (the
  word-based rebuild adds about 5%).
- **Heading detection is font-based** (bold, size relative to body text). Documents that mark headings
  differently (numbering only, colour, caps) get a flatter `section_path`.
- **Header/footer removal** only drops margin text repeated on at least half the pages (minimum 2).
  Single-page documents keep their margins.
- **Documents without a repeated running header** (excerpts, datasheets) get their humanized file name
  as the document label ("ti lm317 datasheet").
- **Two small corpora.** Synthetic: four generated 10-Ks of 5 pages each. Real-world: excerpts of four
  public PDFs (two annual reports, one shareholder letter, one datasheet; 34 questions). Neither covers
  scanned documents, non-English filings or very long reports end to end.

## Retrieval
- **Dense embeddings are weak on exact figures and ids.** BM25 compensates, which is why both run.
- **The reranker prefers prose over pipe-formatted table rows, and on real PDFs it hurts.** Measured
  2026-11-29 (`docs/BENCHMARK.md`, paired p4 vs p3): synthetic v3 MRR +0.068 (95% CI [-0.012, +0.161],
  not distinguishable from 0); real-world MRR -0.118 (CI [-0.226, -0.032]), 0 questions better and 5
  worse, all table lookups. In three of those losses the answering row was RRF rank 1 and short (49-97
  tokens), so truncation is not the cause; the cross-encoder ranked other rows or prose above it. The
  reranker is kept because the brief requires it, but on these evals it does not pay for its latency.
- **Reranker latency.** ~2.4–6.6 s P50 per query on this CPU (it varies by run on this laptop) for 20 pairs (bge-reranker-base, 278M
  parameters). It dominates end-to-end latency. A GPU, a smaller reranker, or ONNX/quantization would be
  needed for interactive use.
- **Chunking and RRF parameters are defaults, not tuned optima.** k = 60, 384/480/64 tokens, 20th
  percentile. The reranker input format was chosen after looking at eval v2 (D-016).

## Cache
- **Linear scan** over at most `CACHE_MAX_ENTRIES` (1000) embeddings per scope, one MGET per lookup.
  Beyond low thousands of entries per scope, use a vector index (Redis Stack / RediSearch).
- **Guards are vocabulary-based.** Metric (about 120 phrases mapped to canonical concepts), direction
  (highest/lowest, increase/decrease), measure (level / percent / change / per share), periodicity and
  currency are compared exactly. A financial term outside these tables falls back to embedding similarity
  alone, so a false hit is still possible for, e.g., two segment names that are not capitalized, "first
  half" vs "second half", or a metric the table does not list.
- **False negatives by design**: a generic word and a specific one are different concepts for the cache
  ("earnings" vs "net income" miss each other), and so are idiomatic uses of direction words ("tell me
  more"). A miss only costs latency.
- **Old-version entries are not deleted** on corpus change. They become unreachable (version is in the
  key) and expire by TTL.
- Six integration tests passed against an isolated Redis 8.12.0 server over loopback on 2026-11-30.
  They cover TTL, scope isolation, invalidation, semantic hits, connection recovery and outage behavior.
  The cache quality and warm-hit contention measurements use isolated FakeRedis with real BGE embeddings.

## Verification
- **NLI reduces unsupported claims; it does not guarantee correctness.** `nli-deberta-v3-small` is a small
  MNLI model. It can miss subtle contradictions and is unreliable on numbers, hence the deterministic
  checks.
- **Numeric checks are conservative.** A claim that rescales a value ("$41.2 billion" for "41,238 in
  millions") is rejected, because 41.2 is not in the evidence. Explicit percent, percentage-point and basis-point claims are checked against the unit of the
  cited table value. For derived percentages, the verifier converts the unrounded ratio to percent
  before checking the claim at its displayed precision. It handles simple quotients such as net
  income divided by revenue and relative changes such as (new − old) divided by old. More complex
  formulas can be withheld even when correct. Implicit rates in prose remain a limitation.
- **Sign words are a heuristic.** A value that is negative in the evidence passes only if the claim gives
  it a sign or a loss/decline word within about 60 characters before it. A loss word that refers to
  something else in the same sentence can excuse a sign error.
- **Operand meaning** (since 2026-11-29): each number in a direct table claim and each operand of a derived
  claim must come from a cited row whose metric the claim names, a column whose year the claim names (the
  year before is allowed for change claims), and, across documents, a company the claim names. Simple comparisons also bind the named companies and explicit years on each side to the cited values, negative derived results cannot be claimed as positive without a decline word, and table cells with multiple merged values or blank column headers are flagged `UNSUPPORTED` for year attribution.
  More complex comparative language and the meaning of prose numbers remain limitations. An operand that occurs
  only in a sentence without a financial metric word is flagged UNSUPPORTED, even when the claim is right
  ("revenue per employee"). NLI is not applied to derived claims.
- **Strictness costs coverage.** Claims with an imperfect quote are rejected, not repaired, so a correct
  answer can be withheld. Answer coverage is reported next to every verification metric.

## Serving
- **Single process.** Indexes and models live in memory per process. With multiple uvicorn workers each
  worker loads its own copy of all three models (memory use was not measured).
- **Concurrency** is bounded by `MAX_CONCURRENT_INFERENCE` (default 2). The warm-hit contention run uses one and four concurrent clients with real query embeddings.
  Full HTTP throughput with mixed cache misses, generation and verification remains unmeasured.
- **Static token auth when configured.** Setting `LARP_API_TOKENS` (or `APP_ENV=production`) enforces Bearer / `X-API-Key` authentication, server-side `document_ids` authorization (which also isolates semantic cache keys), and admin permission for `DELETE /cache`. Without `LARP_API_TOKENS` in `development`, endpoints remain open for local demos; there is no user database, JWT/OAuth issuer, or token rotation yet.
- **In-memory Qdrant (default) re-parses and re-embeds on every start.** Use `QDRANT_PATH` or
  `QDRANT_URL` to persist (reload is covered by `test_persistent_qdrant_reloads_without_reembedding`).

## Evaluation
- **Small eval sets** (32 synthetic questions in v3, 34 real-world questions). Differences of one or two
  questions are within noise. Only the reranker comparison carries a bootstrap confidence interval.
- **The real-world dev split is not held out.** Its documents were inspected while fixing the parser, so
  its scores are optimistic. Only the Apple 10-K questions (11) are held out, which is too few for a
  precise estimate.
- **RAGAS uses an LLM judge** (Gemini), with its own errors. The judge and generator are from the same
  model family.
- **Benchmarks depend on API quota.** A run interrupted by rate limits is recorded as such (failed rows
  are excluded and counted), never back-filled.
