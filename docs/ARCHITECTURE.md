# LARP Architecture

LARP answers questions over financial and technical PDFs with claim-level citations that are
checked before they are shown. This page describes the code as it is, with file and function names.

## 1. Ingestion workflow

```text
PDF file
  │  phase2_structured_rag.extract_document()                       (PyMuPDF)
  │    • find_running_margins(): text in the top/bottom 50 pt band that REPEATS on most pages
  │      is a running header/footer → dropped; the top header becomes the document label
  │    • page.find_tables() → parse_table(): header rows from clipped cells; body cells rebuilt
  │      from word coordinates ($ / ) fragments merged, stacked borderless rows split, dot leaders)
  │    • bold blocks → headings (level 1 if ≥1.15 × body font, else 2); bold first line → level 3
  │    • remaining blocks → paragraphs (with bounding boxes, 1-based page numbers)
  ▼
LlamaIndex Document  (one per PDF; id = document_id; metadata["layout"] = ordered elements)
  │
  │  DenseIndex.build() runs a LlamaIndex IngestionPipeline:
  │    [ StructureAwareNodeParser, ParentNodeStore, HuggingFaceEmbedding ] → QdrantVectorStore
  ▼
StructureAwareNodeParser (custom TransformComponent)
  ├─ table      Markdown table (title, units, header, all rows)        → PARENT node
  │             split into parts of complete rows (header repeated) if > max tokens
  ├─ table_row  "Net income | Years ended Dec 31, 2023: 41,238 | …"   → CHILD of its table part
  └─ text       SemanticChunker: sentences → BGE similarity breakpoints, token limits, overlap
  ▼
ParentNodeStore (custom TransformComponent): table parents → SimpleDocumentStore (not embedded)
  ▼
HuggingFaceEmbedding (BAAI/bge-small-en-v1.5, 384-d, normalized) → QdrantVectorStore (cosine)
  ▼
Corpus(documents, nodes, docstore, version)  ── also feeds BM25Retriever over the same nodes
```

## 2. Query workflow (`POST /query` → `GroundedRAGPipeline.answer`)

```text
HTTP request ─ Pydantic QueryRequest (3–500 chars, optional document_ids)      api.query
  ▼
query embedding (BGE, with the BGE query instruction) — computed ONCE, reused below
  ▼
semantic cache lookup                                    phase4.RedisSemanticCache.lookup
  key prefix = pipeline version : corpus version : document-filter hash
  hit ⇔ guard signature equal (years, quarters, numbers, ids, entities, negation, metric,
        direction, measure, periodicity, currency)  AND  cosine ≥ 0.94  AND  not expired
  ├─ hit  → stored verified response (no retrieval, no LLM)
  └─ miss ▼
BM25Retriever (20)   ║   VectorIndexRetriever over Qdrant (20)       phase3.HybridRRFRetriever
  same nodes, same document filter
  ▼
reciprocal_rank_fusion: Σ 1/(60 + rank), dedup by node id → top 20     phase3
  ▼
CrossEncoderReranker (bge-reranker-base), one batch of 20 pairs → top 4  phase4
  ▼
generate_structured_answer → GroundedResponse JSON (claims[], citations[], calculation)   phase5
  ▼
FaithfulnessVerifier.verify, per claim:
  1. validate_citation: chunk supplied? page ∈ chunk pages? quote found verbatim on that page?
  2. check_numbers / check_calculation / check_operands: numbers, scale words, sign (both ways),
     currency, row metric + year column + company of every number and operand, arithmetic
  3. NLI (nli-deberta-v3-small): premise = evidence window(s), hypothesis = claim
  ▼
build_answer: answer text assembled ONLY from SUPPORTED / DERIVED claims, numbered references
  ▼
cache store (only if every claim passed)  →  QueryResponse (claims, references, sources,
                                              verification_status, cache info, stage timings)
```

Stage timings returned per request: `query_embedding, cache_lookup, bm25, dense, rrf, rerank,
generation, citation_validation, nli, cache_store, total` (ms).

## 3. What LlamaIndex manages, and what stays custom

| Concern | LlamaIndex | Custom (explicit code) |
|---|---|---|
| Source documents | `Document` (one per PDF, id = `document_id`) | PyMuPDF layout extraction |
| Chunks | `TextNode` with metadata and `NodeRelationship` SOURCE / PARENT / CHILD / PREVIOUS / NEXT | Table/row/prose rules, semantic chunker |
| What the embedder and LLM see | `excluded_embed_metadata_keys` / `excluded_llm_metadata_keys`, `metadata_template` | Which keys are visible (`rag_core.VISIBLE_KEYS`) |
| Ingestion | `IngestionPipeline` with `TransformComponent`s | `StructureAwareNodeParser`, `ParentNodeStore` |
| Embeddings | `HuggingFaceEmbedding` (query instruction passed explicitly) | — |
| Vector DB | `QdrantVectorStore`, `VectorStoreIndex.as_retriever`, `MetadataFilters` | Collection lifecycle, persistence manifest |
| Parent tables | `SimpleDocumentStore` | — |
| Sparse retrieval | `BaseRetriever` interface | `BM25Retriever` (rank_bm25) + tokenizer |
| Fusion | `BaseRetriever` interface | `reciprocal_rank_fusion` |
| Reranking | `BaseNodePostprocessor` interface | `CrossEncoderReranker` scoring logic |
| Cache, citations, NLI, numeric checks, API | — | all custom (no LlamaIndex) |

LlamaIndex's `SentenceTransformerRerank` and `SemanticSplitterNodeParser` were **not** used: the
first sorts with `-score if score else 0` (a score of exactly 0 sorts wrongly) and writes into node
metadata; the second has no token cap, overlap or page tracking. See DESIGN_DECISIONS.md.

## 4. Node schema (`rag_core.make_node`)

| Key | Visible to embedder/LLM | Meaning |
|---|---|---|
| `document` | yes | Running-header label, e.g. `Corvane Systems, Inc. (CRVN) \| Form 10-K \| …` |
| `section` | yes | Heading path joined with ` > ` |
| `table`, `units` | yes (rows only) | Table title and units caption |
| `chunk_id` | no | Deterministic readable id, e.g. `corvane_systems_CRVN_10k:p3:table:01:row:12` |
| `document_id`, `source_filename`, `document_version` | no | File stem, file name, SHA-256 of the file (12 hex) |
| `page_number`, `page_numbers` | no | **1-based** physical pages; first page and all pages |
| `page_spans` | no | `[page, start, end]` char ranges in `text` → page-exact citations |
| `section_path`, `content_type` | no | Heading list; `text` / `table_row` / `table` / `naive` |
| `parent_id`, `table_id` | no | Row → its table part; all parts of one table share `table_id` |
| `chunk_index`, `bounding_box` | no | Order within the document; `[[page, x0, y0, x1, y1], …]` |
| `row_label`, `row_cells` | no | Row path and `[[column, value], …]` (used by the year-column check) |

Qdrant point id = `uuid5(chunk_id)` (Qdrant only accepts UUIDs/ints). `Document.id_ == document_id`
because LlamaIndex writes `ref_doc_id` into the payload's `document_id` field.

## 5. Module map

| File | Role |
|---|---|
| `rag_core.py` | Node schema, BGE embedder/tokenizer, Qdrant client, `DenseIndex` (IngestionPipeline + retriever) |
| `phase1_naive_rag.py` | Baseline 500/50-char chunks; LLM adapters; shared evaluation (`retrieval_metrics`) |
| `phase2_structured_rag.py` | Layout extraction, Markdown tables, semantic chunker, node parser, `Corpus` |
| `phase3_hybrid_rag.py` | Tokenizer, `BM25Retriever`, `reciprocal_rank_fusion`, `HybridRRFRetriever`, `HybridIndex` |
| `phase4_rerank_cache.py` | `CrossEncoderReranker`, `RerankedHybridIndex`, guard signature, `RedisSemanticCache` |
| `phase5_grounded_citations.py` | Schema, generation, citation/numeric/NLI verification, `GroundedRAGPipeline`, `build_index` |
| `phase6_benchmark.py` | Phase ladder benchmark, RAGAS, cold/warm cache run, `docs/BENCHMARK.md` |
| `api.py` | FastAPI: `/health`, `/query`, `/chunks/{chunk_id}`, `/cache` |

Each phase file is runnable on its own and adds one layer to the previous one; the API uses the
Phase 5 pipeline.

## 6. Serving model

- Models load once at startup (`lifespan` → `make_pipeline`); `functools.lru_cache` makes each model a
  process-wide singleton.
- Handlers are plain `def`: FastAPI runs them in its threadpool, so the event loop is never blocked by
  CPU-bound inference. `MAX_CONCURRENT_INFERENCE` (default 2) bounds how many requests run models at
  once, to avoid oversubscribing CPU cores; query embedding takes the same semaphore on hits and misses. Redis I/O runs outside it.
- Per-request state (filters, timings) lives in objects created per request (`HybridRRFRetriever`,
  `BM25Retriever.with_filter`), so concurrent requests never share mutable state.
- Persistence: with `QDRANT_PATH` or `QDRANT_URL`, `build_index` writes a docstore + manifest to
  `LARP_STORAGE_DIR`; a restart with the same corpus version reloads instead of re-embedding.
