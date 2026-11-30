# LARP — Requirement Compliance Matrix

This file has two parts:

1. **Initial audit (2026-11-29)**: the repository as it was at commit `47b7704`, before the compliance work.
2. **Final compliance (bottom of the file)**: the state after the work, with source references, tests and remaining limitations.

Status vocabulary: **Full** (implemented as specified), **Partial**, **Missing**, **Incorrect**.
"Verified" means a test or a measured run exercised the requirement against the real component. Mocked tests do not count as verified.

---

## Part 1: Initial audit (before changes)

### Baseline facts

- Test suite: `pytest tests/ -q` gave **17 passed** (data-contract tests, Stage-4 verifier with a fake NLI, and an API smoke test with stubs). Nothing tested ingestion, BM25, RRF, the reranker or the cache.
- Execution paths:
  - **Ingestion:** `phase3_hybrid_rag.labelled_corpus_chunks` → `phase2_structured_rag.structured_chunks` → `Chunk` dataclass with an integer `chunk_id` and `pages` list.
  - **Query (`api.py`):** `RedisSemanticCache.lookup` → `RerankedHybridIndex.search` (BM25 + Qdrant via RRF → CrossEncoder) → `generate_structured_answer` → `FaithfulnessVerifier.verify` → `cache.store`.
- **LlamaIndex was not installed and was not imported anywhere.** LangChain is present in the venv only as a transitive dependency of RAGAS. It is not imported by project code.
- No Redis server or Docker on the development machine. The cache silently fell back to FakeRedis.
- Benchmarks (`results/benchmark/p1..p5.json`, 2026-11-28): p1–p3 are complete with RAGAS. p4 has no RAGAS scores, and p5 has no answers, because the Gemini quota was exceeded (see D-015).

### Matrix

| # | Requirement | Current implementation | File / function | Status | Required modification | Acceptance test |
|---|---|---|---|---|---|---|
| 1 | Structure-aware PDF ingestion | PyMuPDF `find_tables()` with clip-based cell text; bold-block headings; header/footer stripped by a fixed 50 pt band | `phase2_structured_rag.structured_chunks`, `table_chunks`, `prose_chunks` | Partial | Bold **lead lines** ("Revenue", "Note 7 - Debt") were merged into body text, so sub-section metadata was lost. Header/footer removal was position-only, not repetition-based. Units caption ("presented in millions…") was not attached to tables. No bounding boxes. | Fixture PDF: headings, section path, bbox, header/footer removal |
| 2 | Markdown table preservation | Tables flattened to one `title \| path \| col: val` string per row. No Markdown, no parent table. | `table_chunks` | **Missing** | Canonical Markdown table node (parent) plus row nodes (children) with the parent id, repeated headers and row-group splitting for large tables | Reconstruct Markdown; year→value mapping |
| 3 | Overlapping semantic chunking | One chunk per PDF text block, split at 900 chars by sentence regex. **No overlap, no semantic breakpoints, no token limit.** | `prose_chunks`, `split_long` | **Missing** | Sentence-level BGE similarity breakpoints, token target/max/overlap measured with the real tokenizer | Controlled-input boundary test, overlap test, token-limit test |
| 4 | Parent-document metadata | `chunk_id` (global int, order-dependent), `doc_id`, `pages`. Section only as a text prefix. | `phase1_naive_rag.Chunk` | Partial | Deterministic string IDs and the full metadata schema (section_path, content_type, parent_id, table_id, bbox, document_version, page spans) | Metadata propagation test |
| 5 | Hybrid BM25 + dense with RRF | Correct RRF (1-based ranks, k=60, dedup by id). Top 20 per retriever. | `phase3_hybrid_rag.HybridIndex.search` | Partial | Tokenizer split `TLF-2029-C`, `ERR_CONNECTION_RESET`, `10-K` into fragments. No document filters. Dense and BM25 not behind a common interface. | Tokenizer test, hand-computed RRF test, filter test |
| 6 | Cross-encoder 20 → 4 | Correct: `bge-reranker-base` scores the 20 fused candidates and keeps 4 | `phase4_rerank_cache.RerankedHybridIndex.search` | Full (untested) | Wrap in a node-postprocessor interface, record latency, add tests | Mocked-score ranking test, 20→4 test |
| 7 | Redis semantic cache | Genuine embedding-cosine lookup (threshold 0.94) with numeric/code guard tokens; TTL; real Redis supported via env | `phase4_rerank_cache.RedisSemanticCache` | Partial | No corpus/pipeline version → **stale hits after document updates**. No document-scope key. No negation or entity guard. Runtime Redis errors **crash the request**. Unbounded `SCAN`. Unverified and partially-rejected answers **were cached**. Silent FakeRedis fallback in every environment. | Cache acceptance tests (§10 of the brief) |
| 8 | Structured claim-level citations | Pydantic `GroundedResponse` with `claims[].citations[] = {chunk_id, page_number}`. Gemini native JSON schema. | `phase5_grounded_citations` | Partial | **No evidence quote**, so a citation could not be checked against text. Invalid JSON became a refusal that looked like a normal answer. | Citation-integrity tests |
| 9 | Independent NLI verification | `nli-deberta-v3-small`, label order read from the model config, sentence windows, contradiction / neutral handling | `FaithfulnessVerifier` | Partial | The premise was the **whole chunk**, not the cited evidence. **No numeric checks** (NLI is weak on numbers). Derived/arithmetic claims not distinguished. A missing label config silently fell back to an assumed order. | NLI + numeric tests |
| 10 | FastAPI endpoints | `/health`, `/query`, `DELETE /cache`; models loaded once in `lifespan`; sync handlers in a threadpool | `api.py` | Partial | Cached any response (including rejected claims); no stage-wise timings beyond 4 stages; no document filter; no verification status | API tests |
| 11 | RAGAS (3 metrics) | Faithfulness, ContextRecall, AnswerRelevancy via `ragas.metrics.collections` (correct names for 0.4.4) | `phase6_benchmark.build_ragas_metrics` | Partial | p4/p5 never graded. No Recall@K, MRR, citation validity, unsupported-claim rate, coverage, cold/warm cache runs, or run metadata. | Benchmark run + metadata |
| 12 | LlamaIndex as the RAG framework | — | — | **Missing** | Documents, TextNodes, relationships, `IngestionPipeline`, `QdrantVectorStore`, `BaseRetriever`, `BaseNodePostprocessor` in the real execution path | LlamaIndex integration tests |

### Specific investigations

| Question | Finding |
|---|---|
| Are Markdown tables genuinely preserved? | **No.** Only denormalized row strings existed. |
| Do overlapping semantic chunks exist? | **No.** Phase 1 has overlapping *character* windows. Phase 2+ has neither overlap nor semantic splitting. |
| Do section headings survive ingestion and retrieval? | Partly. As a text prefix (`[Item 7 ...]`), but not as metadata. Sub-headings were lost. |
| Is LlamaIndex meaningfully integrated? | **No**, not installed. |
| Is the cache genuinely similarity-based? | **Yes**: cosine over normalized BGE query embeddings, plus exact guard tokens. |
| Is production Redis supported? | Yes, through `REDIS_HOST/PORT`. But a connection failure silently became FakeRedis, and failures after startup were not handled. |
| Does the reranker receive 20 fused candidates and return 4? | **Yes** (`RERANK_CANDIDATES=20`, `TOP_K=4`). Not covered by tests. |
| Does every factual claim have a validated citation? | Chunk id and page were validated. The **text** of the evidence was not. |
| Does the NLI model independently check the cited evidence? | It checked the cited **chunk** (whole or sentence windows), not a specific quote. |
| Does RAGAS compute all three metrics? | Code yes. Results only for p1–p3. |
| Are benchmarks reproducible and fair? | Same generator model and dataset across phases (good). But no run metadata, no cache isolation policy, p4/p5 incomplete, and the "company label" change was merged into Phase 3 together with BM25 (D-013). |

### Components that already met the brief and are kept

- RRF formula and k=60 (`HybridIndex.search`).
- Cross-encoder top-20 → top-4 logic.
- Cosine-similarity semantic cache core and guard-token idea.
- NLI label mapping read from `model.config.id2label`.
- Data-contract tests that prove every eval fact exists on the expected page.
- Provider abstraction (`GeminiLLM`, `ClaudeLLM`, `build_llm_client`) and the pinned generator model.

---

The dated tables below preserve the November 29 audit. The November 30 follow-up exercised the six
Redis integration cases and the end-to-end LLM test. Current grading coverage, cache probe results
and reranking diagnostics are recorded in the [benchmark](BENCHMARK.md) and [evaluation notes](EVALUATION.md).

## Part 2: Final compliance (2026-11-29, after stabilization)

Test suite at the end of the work: `pytest -q` → **234 passed, 7 skipped** (6 real-Redis tests: no server;
1 real-LLM test: not enabled). Log: `results/benchmark/logs/pytest_final.log`.
Verification levels used below: **Verified (real)** = exercised against the real component (real models,
real PDFs, real Gemini); **Verified (unit)** = deterministic test with fakes; **Pending** = test exists,
real service unavailable; **Not run** = implemented, no current measurement.

### Execution path (what actually runs)

`api.py` lifespan → `phase5_grounded_citations.make_pipeline` → `build_index` → `RerankedHybridIndex`
(`phase2_structured_rag.build_structured_corpus`: `extract_document` → LlamaIndex `IngestionPipeline`
[`StructureAwareNodeParser` → `ParentNodeStore` → embedder] → `QdrantVectorStore`).
`POST /query` → `GroundedRAGPipeline.answer`: query embedding → `RedisSemanticCache.lookup` (scope key +
guards + cosine) → `HybridRRFRetriever` (BM25 + dense, RRF top 20) → `CrossEncoderReranker` (top 4) →
`generate_structured_answer` → `FaithfulnessVerifier.verify` (citations → numbers/semantics → NLI) →
`build_answer` → `cache.store` (verified answers only). The benchmark (`phase6_benchmark.py`) uses the
same `make_pipeline` for p5.

### Matrix

| # | Requirement | Implementation (source) | Status | Verification | Evidence | Remaining limitations |
|---|---|---|---|---|---|---|
| 1 | Structure-aware PDF ingestion | `phase2_structured_rag.extract_document`, `parse_table` (word-coordinate cells: `_body_cells`, `_split_stacked`, `_merge_fragments`, `_header_rows`), `find_running_margins`, heading levels | Full | Verified (real): 3 dev PDFs + held-out Apple; Verified (unit): fixture | `tests/test_ingestion.py` (19), `tests/test_real_world_ingestion.py` (10); synthetic Markdown byte-identical before/after | Held-out Apple balance sheet / cash flow mis-detected by `find_tables()`; nested datasheet tables partly shifted; no OCR |
| 2 | Markdown table preservation | `table_markdown` parent in the docstore + self-contained row children (`row_text`, `row_cells`), units, label header | Full | Verified (real + unit) | `test_markdown_table_is_reconstructable`, `test_row_keeps_year_to_value_mapping`, `test_fragment_columns_merged_and_parentheses_kept`, `test_collapsed_borderless_table_split_into_one_row_per_year` | Tables not detected at all become prose |
| 3 | Overlapping semantic chunking | `SemanticChunker` (BGE breakpoints at the 20th percentile, 384/480 tokens, 64-token sentence-aligned overlap) | Full | Verified (unit) | `test_semantic_boundary_found_on_topic_change`, `test_adjacent_chunks_overlap_and_respect_limits`, `test_token_limits_respected_including_header_and_special_tokens` | Parameters are defaults, not tuned |
| 4 | Parent-document metadata | `rag_core.make_node` schema: deterministic ids, section_path, content_type, parent_id, table_id, bbox, page spans, document_version | Full | Verified (real): Qdrant round-trip | `test_every_node_has_full_metadata_schema`, `test_metadata_and_relationships_survive_qdrant_roundtrip`, `test_balance_sheet_continues_across_pages_as_one_table` | Continuation is a heuristic |
| 5 | Hybrid BM25 + dense, RRF | `phase3_hybrid_rag.BM25Retriever`, `reciprocal_rank_fusion` (k = 60), `HybridRRFRetriever`; identifier-preserving `tokenize` | Full | Verified (real + unit) | `tests/test_retrieval.py` (RRF hand calculation, identifiers, filters); benchmark p2 → p3: real-world MRR 0.89 → 0.97, v3 answer accuracy 0.70 → 0.86 | - |
| 6 | Cross-encoder 20 → 4 | `phase4_rerank_cache.CrossEncoderReranker` (bge-reranker-base), `RerankedHybridIndex.retrieve_with_trace` | Full (implemented) | Verified (real) | `test_reranker_gets_at_most_20_unique_candidates_and_returns_4`; reranker study in `docs/BENCHMARK.md` | **Does not justify its latency on these evals**: v3 MRR +0.068 (CI includes 0) at +6.6 s; real-world MRR -0.118 (CI excludes 0) at +3.8 s |
| 7 | Redis semantic cache | `RedisSemanticCache` (scope in the key, guard signature incl. metric / polarity / measure / periodicity / currency, cosine ≥ 0.94, TTL, bounded index, graceful degradation), `connect_cache_backend` | Full (implemented) | Verified (unit, FakeRedis) + real BGE embeddings; **real Redis: Pending** | `tests/test_cache.py` (17 incompatible-metric pairs miss at similarity 1.0, 8 paraphrases hit), `test_bge_similarity_alone_cannot_separate_incompatible_queries`; cache-layer run: cold P50 3,525 ms, warm 19 ms (FakeRedis) | Real-Redis suite `tests/test_external.py` (6 tests) not run; guards are vocabulary-based |
| 8 | Structured claim-level citations | `Citation` / `Claim` / `GroundedResponse` (Pydantic, Gemini JSON schema), `validate_citation` (supplied chunk, page, verbatim quote on that page) | Full | Verified (real): v3 p5 citation validity 1.00 | `tests/test_stage4_grounded_citations.py` (27) | - |
| 9 | Independent verification (NLI + numbers) | `FaithfulnessVerifier.verify`: `check_numbers`, `check_sign_and_currency`, `check_value_semantics`, `check_operands`, `check_calculation`, then DeBERTa NLI on the evidence window | Full | Verified (unit, adversarial) + real NLI | `tests/test_numeric_verification.py` (31), `test_real_nli_rejects_wrong_value_and_unsupported_claim`; v3 p5 unsupported-claim rate 0.03, no correct claim rejected by the new checks | Comparison direction not checked; sign words are a heuristic; rescaled values are rejected |
| 10 | FastAPI endpoints | `api.py`: `/health`, `/query` (document filter, use_cache), `/chunks/{id}`, `DELETE /cache`; models loaded in lifespan; threadpool + inference semaphore | Full | Verified (unit, stubbed models) | `tests/test_api.py` (4) | No auth; single process; not load-tested |
| 11 | RAGAS (faithfulness, context recall, answer relevancy) | `phase6_benchmark.build_ragas_metrics`, `grade_row`, `grade_phase` | Implemented | **Not run** for the current code | Earlier gradings of old code are archived, not reported | Gemini free-tier daily quota (500 requests) exhausted; run after reset |
| 12 | LlamaIndex as the framework | Documents, TextNodes, relationships, `IngestionPipeline`, `QdrantVectorStore`, `BaseRetriever`, `BaseNodePostprocessor`, `SimpleDocumentStore` in the execution path above | Full | Verified (real) | `tests/test_integration.py` | - |
| 13 | Real-world validation corpus | `data/real_world/SOURCES.json`, `scripts/fetch_real_world_corpus.py`, `data/eval_real_world.json` (34 questions, dev / held_out) | Full | Verified (real) | `tests/test_eval_real_world.py` (48 checks on raw text) | Small (4 excerpts); dev split optimistic; PDFs fetched, not committed |
| 14 | Benchmarks p1–p5 with identical configuration | `phase6_benchmark.py` (`--eval v3` / `rw`, `--retrieval-only`, paired bootstrap reranker study) | Partial | Verified (real) | `docs/BENCHMARK.md`, `results/benchmark/v3/`, `results/benchmark/rw/` | v3 complete except RAGAS; real-world retrieval-only; full-pipeline cache run not done |
| 15 | Clean-environment install | `requirements.txt` (direct pins) + `requirements-lock.txt` (every package, frozen from the tested environment) | Full | Verified: fresh venv, `pip install -r requirements-lock.txt` exit 0, then `pytest -m "not integration and not external"` → 220 passed | Fresh-venv resolution of `requirements.txt`: 171 packages, 20 transitive versions differ from the tested env (reason for the lock file) | Tested on Windows 11 + Python 3.13 only |

### Measured vs not measured

| Measurement | Synthetic v3 | Real-world rw |
|---|---|---|
| Recall@4, MRR@4, page hit, fact recall, retrieval P50/P95 (p1–p5) | Measured | Measured |
| Answer accuracy, coverage, abstention, false refusals, distractors (p1–p5) | Measured | **Not measured** (quota) |
| Citation validity, unsupported-claim rate (p5) | Measured | **Not measured** (quota) |
| RAGAS faithfulness / context recall / answer relevancy | **Not measured** (quota) | **Not measured** (quota) |
| Cache cold vs warm | Cache layer measured (FakeRedis, no LLM); full pipeline **not measured** | - |
| Real Redis | **Pending** (no server) | - |

### Commands to complete the pending items

```powershell
# after the Gemini quota resets (free tier: 500 requests/day for gemini-3.5-flash-lite)
.\.venv\Scripts\python.exe phase6_benchmark.py --eval rw --run --llm-delay 1
.\.venv\Scripts\python.exe phase6_benchmark.py --eval v3 --ragas --concurrency 2
.\.venv\Scripts\python.exe phase6_benchmark.py --eval rw --ragas --concurrency 2
.\.venv\Scripts\python.exe phase6_benchmark.py --eval v3 --cache-run --llm-delay 1
.\.venv\Scripts\python.exe phase6_benchmark.py

# real Redis: any Redis 6+, e.g. Docker Desktop, or WSL (wsl --install -d Ubuntu; sudo apt install redis-server)
docker run -d --name larp-redis -p 6379:6379 redis:7-alpine
$env:REDIS_URL = "redis://localhost:6379/15"
.\.venv\Scripts\python.exe -m pytest -m external -v
# full-pipeline cache benchmark on real Redis
$env:CACHE_BACKEND = "redis"; .\.venv\Scripts\python.exe phase6_benchmark.py --eval v3 --cache-run --llm-delay 1
```

The answer run, both RAGAS gradings and the cache run together need several hundred to over a thousand
Gemini requests (RAGAS makes several judge calls per metric), so on the free tier they may need to be
split across days.

### Clean environment

A new virtual environment (CPython 3.13.9, Windows 11, empty apart from pip) was created outside the
project. `pip install -r requirements-lock.txt` completed with exit code 0, and the unit tier
(`pytest -m "not integration and not external"`) gave **220 passed**. The integration tier needs the
three Hugging Face models; it was run in the development environment (part of the 234 passed above), not
in the clean one, to avoid re-downloading about 1.5 GB of weights.
