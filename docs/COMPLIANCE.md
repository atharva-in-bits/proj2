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
