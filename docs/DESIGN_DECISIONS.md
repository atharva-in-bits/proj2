# Design Decisions

The structured reference for each major choice. `docs/DECISIONS.md` is the chronological log
(D-000 … D-017) of how the project got here; this file is the "why it is like this now".

Format per decision: **Problem · How it works · Why · Alternatives · Trade-offs · Code**.

---

## 1. LlamaIndex as the data model and pipeline, custom algorithms kept explicit

- **Problem.** The brief requires a RAG framework doing real work, but the retrieval and verification
  algorithms must stay readable and defensible.
- **How.** `Document`/`TextNode` carry every chunk from parsing to the API; metadata exclusion lists decide
  what the embedder and LLM see; an `IngestionPipeline` runs parser → parent store → embedder →
  `QdrantVectorStore`; BM25, RRF and the reranker implement `BaseRetriever` / `BaseNodePostprocessor`.
- **Why.** The framework supplies plumbing that is easy to get subtly wrong: node relationships, payload
  serialization, Qdrant id handling, metadata templating and filters. The algorithms that are the point of
  the project stay in plain Python.
- **Alternatives.** (a) No framework: more glue code, and not compliant. (b) LlamaIndex everywhere
  (`SentenceTransformerRerank`, `SemanticSplitterNodeParser`, `QueryFusionRetriever`): rejected after
  reading their source. The reranker sorts with `-x.score if x.score else 0` (a score of exactly 0 is
  misplaced) and mutates node metadata. The splitter has no token cap, overlap or page tracking.
  (c) LangChain: excluded by the brief. It is installed only as a RAGAS dependency and never imported.
- **Trade-offs.** Two layers to learn. Private-attribute patterns (`PrivateAttr`) appear in the custom
  components.
- **Code.** `rag_core.py`, `phase2_structured_rag.StructureAwareNodeParser`, `ParentNodeStore`,
  `phase3_hybrid_rag.BM25Retriever`, `HybridRRFRetriever`, `phase4_rerank_cache.CrossEncoderReranker`.

## 2. Raw text in `node.text`, context in visible metadata

- **Problem.** Retrieval needs context: a table row with no company name is indistinguishable across four
  10-Ks (D-010). Citations, however, must be checked against the *source* text.
- **How.** `document`, `section`, `table`, `units` are visible metadata, rendered by LlamaIndex into the
  embedding/LLM text (`document: …\nsection: …\n\n<text>`). Bookkeeping keys are excluded. Evidence quotes
  are matched against `node.text` only.
- **Why.** One node gives retrieval its context and keeps the verifier honest. An earlier version pasted
  the label into the text, so a quote could "match" text that is not in the PDF.
- **Alternatives.** A text prefix (old Phase 3); filtering by company (needs entity detection first).
- **Trade-offs.** Every embedding carries ~20–40 header tokens, which counts against the 512-token limit.
  The chunker budgets for it.
- **Code.** `rag_core.make_node`, `VISIBLE_KEYS`, `HIDDEN_KEYS`.

## 3. Tables: Markdown parent + self-contained row children

- **Problem.** Flattened tables detach values from their year column. A whole-table chunk is too coarse
  for "what was X in 2023" and fills the top-k with one table.
- **How.** Each table becomes a canonical Markdown **parent** (title, units, header, all rows; split into
  parts of complete rows with the header repeated if it exceeds the token cap). Each data row becomes a
  **child**: `Net income | Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238`, with
  `parent_id`, `row_cells`, table title and units. Only children are embedded. Parents live in a docstore,
  are served by `GET /chunks/{id}`, and can be parsed back (`parse_markdown_table`).
- **Why.** The row keeps every value adjacent to its column header (the measured failure of naive
  chunking). The parent keeps the original structure for display and reconstruction.
- **Alternatives.** Markdown only (weak per-row retrieval); rows only (structure lost, which the brief
  forbids); both embedded (duplicate evidence in the top 4).
- **Trade-offs.** Questions about a whole table ("list all current assets") need several rows in the
  top 4. Multi-page continuation is a heuristic (untitled table + identical columns).
- **Code.** `phase2_structured_rag.parse_table`, `table_markdown`, `split_table_rows`, `row_text`,
  `StructureAwareNodeParser._table_nodes`.

## 4. Semantic prose chunking with token limits and sentence-aligned overlap

- **Problem.** Fixed windows cut sentences and mix topics. One-block-per-chunk (old Phase 2) has no
  overlap and no size control.
- **How.** Per section: split sentences (abbreviation-aware). Embed sentences with BGE. Break at a
  boundary if (1) the next sentence would exceed the limit, (2) similarity is below the **document's**
  20th-percentile adjacent similarity and the chunk has ≥96 tokens, or (3) the chunk reached the 384-token
  target at a paragraph end. A new chunk starts with up to 64 tokens of the previous chunk's last whole
  sentences. Limit = min(480, 512 − 2 special tokens − header tokens), counted with the real BGE tokenizer.
- **Why a percentile.** Measured on this corpus, BGE adjacent-sentence similarities sit in a narrow band
  (median 0.55). A related pair scored only ~0.07 above an unrelated one, so a fixed cosine threshold
  would be brittle. LlamaIndex's semantic splitter uses the same percentile idea.
- **Alternatives.** Fixed token windows; `SemanticSplitterNodeParser` (no limits or overlap);
  paragraph-only chunks.
- **Trade-offs.** Sentence embedding at ingestion (one extra BGE pass). Values are starting points, not
  tuned optima. Sections in this corpus are short, so most chunks end at a section boundary.
- **Code.** `phase2_structured_rag.ChunkingConfig`, `SemanticChunker`, `split_sentences`.

## 5. Deterministic ids and page-exact provenance

- **How.** `chunk_id = <document_id>:p<first page>:<kind>:<seq>`; Qdrant id = `uuid5(chunk_id)`;
  `page_spans` map character ranges to pages; pages are 1-based everywhere.
- **Why.** Stable ids are needed for citations, caching and re-ingestion. Page spans let the validator
  reject a quote that is real but sits on a *different* page of a multi-page chunk.
- **Code.** `rag_core.stable_uuid`, `make_node`; `phase5_grounded_citations.validate_citation`.

## 6. Hybrid BM25 + dense with RRF (k = 60, 20 per retriever, 20 kept)

- **Problem.** Dense search blurs exact identifiers (`TLF-2030-A` vs `TLF-2031-B`). BM25 misses
  paraphrases.
- **How.** Both retrievers run over the same nodes with the same document filter.
  `RRF(d) = Σ 1/(60 + rank)`, ranks are 1-based, nodes are de-duplicated by id, a list cannot vote twice,
  and ties are broken by id.
- **Why RRF.** It uses ranks only, so BM25's unbounded scores and cosine scores never need calibrating
  against each other. k = 60 is the standard constant from the original paper and was not re-tuned.
- **Tokenizer.** Emits the whole identifier **and** its parts (`tlf-2029-c`, `tlf`, `2029`, `c`); numbers
  are never split (`45,103`).
- **Alternatives.** Weighted score sum (needs normalization and tuning); Qdrant's built-in hybrid (needs
  sparse vectors and does not use rank_bm25).
- **Code.** `phase3_hybrid_rag.tokenize`, `BM25Retriever`, `reciprocal_rank_fusion`, `HybridRRFRetriever`.

## 7. Cross-encoder reranking, 20 → 4, lean passage text

- **How.** One batched `predict` over 20 (query, passage) pairs, sorted by score, top 4. The passage is
  document + table title (or section) + text. The units caption is omitted.
- **Measured (eval v2, retrieval only, D-016).** Versus hybrid alone: page hit 0.913 → 0.957,
  MRR 0.808 → 0.837, fact recall unchanged at 0.884; retrieval P50 rose from ~20 ms to ~4.5 s on CPU.
  Leaving out the units caption raised fact recall 0.841 → 0.884 versus the full header. That choice
  was made after seeing these eval results.
- **Trade-offs.** Latency dominates the request. The model tends to rank fluent prose above pipe-formatted
  rows (KNOWN_LIMITATIONS.md).
- **Code.** `phase4_rerank_cache.rerank_text`, `CrossEncoderReranker`, `RerankedHybridIndex`.

## 8. Semantic cache: scope in the key, guards before similarity, bounded scan

- **Problem.** "FY2023 revenue" and "FY2024 revenue" embed almost identically. A cache must never answer
  one with the other, never serve answers computed over old documents or another document filter, and
  never break the request.
- **How.** The key prefix is `pipeline_version:corpus_version:hash(document_ids)`, so out-of-scope
  entries are unreachable. A **guard signature** (years incl. `FY23`, quarters, numbers, identifiers,
  versions, tickers, entities, negation) must match exactly. Then cosine ≥ 0.94. Only fully verified
  answers are stored, with a TTL and a per-scope sorted-set index capped at 1000 entries. Every Redis
  error degrades to a miss.
- **Why.** Exact-match caching misses paraphrases. Pure similarity caching serves wrong-year answers.
  Guards fail safe: a guard mismatch only costs a miss.
- **Alternatives.** Redis Stack vector search (not needed at this size); exact-key cache (no paraphrase
  hits).
- **Trade-offs.** Linear scan of ≤1000 entries per lookup (one MGET). Strict guards cause some missed
  hits (e.g. "EPS" vs "earnings per share").
- **Code.** `phase4_rerank_cache.extract_guard_signature`, `CacheScope`, `RedisSemanticCache`,
  `connect_cache_backend`.

## 9. Claim-level citations with evidence quotes, validated deterministically

- **How.** The LLM returns `claims[] → citations[{chunk_id, page_number, evidence_quote}]` (Gemini native
  JSON-schema mode; schema-in-prompt for others). The validator checks, in order: chunk supplied, page in
  chunk, quote ≥ 8 chars found verbatim (case, whitespace, curly quotes and dashes normalized), quote
  inside that page's span. Any failure rejects the claim; nothing is repaired. The answer text is built
  from passing claims only, so a rejected claim cannot reach the user.
- **Why.** Ids and pages alone (old Phase 5) can be valid while the claim is invented. A verbatim quote
  turns "is this cited?" into string matching.
- **Code.** `phase5_grounded_citations.GroundedResponse`, `validate_citation`, `normalize_with_map`,
  `build_answer`.

## 10. Independent NLI plus deterministic numeric checks

- **How.** Premise = the validated quote widened to its sentence (prose), or prefixed with its row label
  (tables), plus document/table context. Multi-citation claims use one joint premise. Before NLI, every
  number and scale word in the claim must appear in the evidence, a table value must sit in a column
  whose year matches the claim's year, and an explicit negative must be negative in the source. Derived
  claims must include a `calculation` that is parsed by a whitelist AST evaluator (no `eval`), uses only
  quoted operands, and reproduces the stated result to its precision. Label order is read from the model
  config; the verifier refuses to start without it.
- **Why.** NLI models are unreliable on numbers and arithmetic. The deterministic checks catch the
  financial errors that matter most (wrong year, changed digits) without trusting a model score.
- **Limits.** This reduces unsupported claims; it does not prove correctness. Derived claims verify the
  arithmetic, not that the operands mean what the claim says.
- **Code.** `evidence_window`, `check_numbers`, `check_calculation`, `_eval_expr`, `FaithfulnessVerifier`.

## 11. API concurrency: threadpool handlers + an inference semaphore

- **How.** Plain `def` handlers run in FastAPI's threadpool. Models are process singletons loaded in
  `lifespan`. A `BoundedSemaphore(MAX_CONCURRENT_INFERENCE)` wraps retrieval and verification.
  Per-request state is held in per-request objects.
- **Why.** The work is CPU-bound PyTorch; `async def` would block the event loop. Unbounded threads would
  oversubscribe cores and make every request slower.
- **Alternatives.** A worker queue or separate model servers (unnecessary infrastructure here).
- **Code.** `api.py`, `phase5_grounded_citations.GroundedRAGPipeline`.

## 12. Evaluation integrity

- Same documents, questions and generator model (`gemini-3.5-flash-lite`) across phases. The cache is
  disabled for quality runs. Cold and warm cache latency is a separate run.
- Ground truth comes from the PDF generator's own numbers, never from the pipeline. Data-contract tests
  prove every fact is on its page.
- Every result file records date, commit (and whether the tree was dirty), platform, models and dataset
  size. Results from older code are archived in `results/legacy_47b7704/`, not mixed in.
- **Code.** `phase6_benchmark.py`, `phase1_naive_rag.run_metadata`, `scripts/build_eval_dataset.py`.
- **Real-world set (2026-11-29).** Genuine public PDFs with provenance (`data/real_world/SOURCES.json`),
  ground truth read from the raw text layer, and an explicit split: *dev* documents were inspected while
  fixing the parser, the *held_out* document (Apple 10-K) was first parsed after the parser was frozen.
  Synthetic and real-world scores are reported in separate sections and never pooled.

## 13. Table cells rebuilt from word coordinates (real-PDF repair)

- **Problem.** On real filings PyMuPDF's cell grid is wrong in ways the synthetic corpus never showed:
  `$`, `83,403` and `)` get separate grid columns (so `(67,899)` became `(67,899` and read as positive);
  merged cells put MIN and MAX in one cell; a borderless table collapses 42 rows into one row of 42-line
  cells; labels keep dot leaders.
- **How.** Header rows keep the clipped cell text (spanning captions must stay whole). Body rows are
  rebuilt from `get_text("words")`: each word goes to the grid column under its centre, the label comes
  from the row's own first cell, and values come from a band that ends at the next row's top. A row whose
  label and values have the same number of aligned visual lines is split into that many rows. Then `$`
  joins the value on its right, `)` / `%` the value on its left, and value columns that are empty in every
  row are dropped (their header text joins the neighbouring column).
- **Why.** Words carry exact coordinates; cells are an inference that fails on borderless and merged
  layouts. The repair is local to `parse_table`, so the rest of the parser is unchanged, and the synthetic
  corpus extracts byte-identically (checked by diffing the Markdown of every synthetic PDF, old vs new).
- **Alternatives.** `find_tables(strategy="text")`: tried on the Berkshire letter, it produced 26-56
  columns out of dot leaders. A layout model (e.g. table-transformer): new dependency and GPU-scale
  inference, rejected under "no new major technologies".
- **Trade-offs.** Heuristics with known failures, documented in KNOWN_LIMITATIONS.md, including the
  held-out Apple balance sheet, where table *detection* itself fails.
- **Code.** `phase2_structured_rag._body_cells`, `_split_stacked`, `_merge_fragments`, `_header_rows`,
  `parse_table`; tests in `tests/test_real_world_ingestion.py`.

## 14. Financial-semantics cache guards

- **Problem.** Measured with BGE on "What was Corvane Systems X in 2023?": operating vs net income 0.952,
  revenue vs profit 0.964, gross vs net profit 0.975, all above the 0.94 threshold. A similarity-only cache
  would return one metric's answer for the other.
- **How.** The guard signature gained five exact-match fields: `metrics` (about 120 phrases mapped to
  canonical concepts, longest phrase first, so "net income" is consumed before "income"), `polarity`
  (highest/lowest, increase/decrease), `measure` (percent / change / per share / average), `periodicity`
  and `currency`. Synonyms share a concept ("net earnings" = "net income", "sales" = "revenue"), so
  paraphrases still hit.
- **Why.** The failure is lexical, so the fix is lexical and inspectable. A guard mismatch only causes a
  miss (extra latency), never a wrong answer.
- **Alternatives.** Raising the threshold to 0.98: it would block these pairs, but also the real
  paraphrases measured in the same run ("Tell me the 2023 net income ..." 0.952, revenue vs "sales" 0.909,
  "net income" vs "net earnings" 0.979). True and false pairs overlap in similarity, so no threshold
  separates them. A cross-encoder
  equivalence check on every candidate hit: ~100 ms per check and still not exact on numbers.
- **Trade-offs.** Vocabulary coverage limits both directions (KNOWN_LIMITATIONS.md).
- **Code.** `phase4_rerank_cache._METRIC_SYNONYMS`, `metric_concepts`, `extract_guard_signature`; tests in
  `tests/test_cache.py` (identical embeddings) and `tests/test_integration.py` (real BGE).

## 15. Operand semantics for numeric and derived claims

- **Problem.** "Net margin = 52,933 / 161,075 = 32.9%" passed: the arithmetic is right and both numbers
  are in the cited evidence, but 52,933 is operating income. Signs were checked one way only (a positive
  claim of a negative value passed), and a quote of `22,759` from the cell `$(22,759)` lost its brackets.
- **How.** Table premises are widened to whole cells. Every number in a direct table claim and every
  operand of a calculation is traced to the cited row and column where it occurs; the row's own label (no
  group path, no "(loss)") must name a metric the claim names (a generic word such as "earnings" matches
  its specific family; a derived metric such as "operating margin" admits its operands), the column year
  must be a year the claim names (or the year before, for a change), and across documents the company must
  be named. The sign is checked both ways, in the claim (a minus, brackets or a loss word) and in the
  calculation (a unary minus). The currency named in the claim must match the evidence's.
  A value that demonstrably means something else -> NUMERIC_MISMATCH; a value whose meaning cannot be
  established (prose sentence with no metric word) -> UNSUPPORTED.
- **Why.** These are exactly the errors a small NLI model misses, and they are cheap to check
  deterministically from metadata the parser already records (`row_label`, `row_cells`).
- **Trade-offs.** Correct claims phrased with words outside the vocabulary are rejected, which lowers
  answer coverage; coverage is reported next to every verification metric for that reason.
- **Code.** `phase5_grounded_citations.check_sign_and_currency`, `check_value_semantics`, `check_operands`,
  `DERIVED_FROM`, `GENERIC_FAMILY`; tests in `tests/test_numeric_verification.py`.
