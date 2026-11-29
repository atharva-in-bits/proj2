# Known Limitations

Honest boundaries of what is implemented and verified. Each item says what happens today.

## Documents and parsing
- **Scanned PDFs / OCR: not supported.** Extraction uses the PDF text layer. A scanned page yields no
  text and therefore no nodes.
- **Tables are detected by ruling lines** (`page.find_tables()` default strategy). Tables drawn without
  lines, or with merged cells, may be missed or mis-split. A missed table becomes prose, so row/column
  structure is lost.
- **Multi-page table continuation is a heuristic**: an *untitled* table whose columns equal the previous
  table's joins that table's `table_id`. Anything else is kept as a separate, page-specific table. Not
  exercised by the current corpus.
- **Heading detection is font-based** (bold, size relative to body text). Documents that mark headings
  differently (numbering only, colour, caps) get a flatter `section_path`.
- **Header/footer removal** only drops margin text repeated on at least half the pages (minimum 2).
  Single-page documents keep their margins.
- **Corpus is synthetic.** Four generated 10-Ks of 5 pages each (`scripts/generate_sample_pdf.py`). There
  is **no technical-documentation PDF corpus**; identifier handling for technical docs is covered by a
  unit-test fixture only.

## Retrieval
- **Dense embeddings are weak on exact figures and ids.** BM25 compensates, which is why both run.
- **The reranker prefers prose over pipe-formatted table rows.** Observed: for "net income in 2023" the
  MD&A tax paragraph and neighbouring rows outranked the `Net income` row. On eval v2 the reranker
  improved page hit and MRR but did not improve fact recall over hybrid search alone.
- **Reranker latency.** ~2.4–4.5 s per query on this CPU for 20 pairs (bge-reranker-base, 278M
  parameters). It dominates end-to-end latency. A GPU, a smaller reranker, or ONNX/quantization would be
  needed for interactive use.
- **Chunking and RRF parameters are defaults, not tuned optima.** k = 60, 384/480/64 tokens, 20th
  percentile. The reranker input format was chosen after looking at eval v2 (D-016).

## Cache
- **Linear scan** over at most `CACHE_MAX_ENTRIES` (1000) embeddings per scope, one MGET per lookup.
  Beyond low thousands of entries per scope, use a vector index (Redis Stack / RediSearch).
- **False positives remain possible** when two queries share every guard feature and exceed the
  similarity threshold but differ in a way the guards do not encode (e.g. "highest" vs "lowest", or
  "operating" vs "net" income in the same year). Comparatives and metric names are not guarded.
- **False negatives by design**: strict guards miss some valid paraphrases ("EPS" vs "earnings per
  share").
- **Old-version entries are not deleted** on corpus change. They become unreachable (version is in the
  key) and expire by TTL.
- **Real Redis was not exercised on the development machine** (no Redis server available). The real-Redis
  test exists (`tests/test_external.py`) and is skipped unless `REDIS_URL` is set. All cache tests ran on
  FakeRedis.

## Verification
- **NLI reduces unsupported claims; it does not guarantee correctness.** `nli-deberta-v3-small` is a small
  MNLI model. It can miss subtle contradictions and is unreliable on numbers, hence the deterministic
  checks.
- **Numeric checks are conservative.** A claim that rescales a value ("$41.2 billion" for "41,238 in
  millions") is rejected, because 41.2 is not in the evidence. Absolute values are compared, so the
  check does not catch a sign error unless the claim is explicitly negative.
- **Derived claims**: the arithmetic and the operands' presence are verified, but not that an operand
  *means* what the claim says (e.g. that 52,933 is operating income). NLI is not applied to derived claims.
- **Strictness costs coverage.** Claims with an imperfect quote are rejected, not repaired, so a correct
  answer can be withheld. Answer coverage is reported next to every verification metric.

## Serving
- **Single process.** Indexes and models live in memory per process. With multiple uvicorn workers each
  worker loads its own copy of all three models (memory use was not measured).
- **Concurrency** is bounded by `MAX_CONCURRENT_INFERENCE` (default 2). Throughput was not load-tested.
- **No authentication, authorization or multi-tenancy.** Any client can query any indexed document and
  clear the cache. `document_ids` is a retrieval filter, not an access control.
- **In-memory Qdrant (default) re-parses and re-embeds on every start.** Use `QDRANT_PATH` or
  `QDRANT_URL` to persist (reload is covered by `test_persistent_qdrant_reloads_without_reembedding`).

## Evaluation
- **Small eval set** (26 questions in v2, 32 in v3, one synthetic domain). Differences of one or two
  questions are within noise. No confidence intervals are reported.
- **RAGAS uses an LLM judge** (Gemini), with its own errors. The judge and generator are from the same
  model family.
- **Benchmarks depend on API quota.** A run interrupted by rate limits is recorded as such (failed rows
  are excluded and counted), never back-filled.
