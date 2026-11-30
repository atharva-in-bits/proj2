# LARP — Verified RAG for Financial and Technical PDFs

Standard RAG breaks on financial filings in three ways:

1. Naive chunking separates a number from its year and metric.
2. Dense search blurs exact identifiers like `TLF-2030-A`.
3. LLMs cite sources that don't say what the answer claims.

LARP fixes each with a multi-stage pipeline built on **LlamaIndex**:

- structure-aware PyMuPDF ingestion with Markdown tables
- hybrid BM25 + Qdrant retrieval fused with RRF
- cross-encoder reranking
- a guarded Redis semantic cache
- claim-level citations that are checked deterministically and by an independent NLI model before they
  are shown

```text
PDF ─ PyMuPDF layout ─► LlamaIndex Document ─► StructureAwareNodeParser ─► TextNodes
                                               (Markdown table parents, row children, semantic prose)
                                                          │
                                   ┌──────────────────────┴──────────────────────┐
                              BM25 (rank_bm25)                         Qdrant (bge-small, cosine)
                                   └──────────── RRF k=60, top 20 ───────────────┘
                                                          │
                                      bge-reranker-base cross-encoder → top 4
                                                          │
                        Gemini structured JSON: claims → citations {chunk_id, page, evidence_quote}
                                                          │
                     citation validation → numeric/arithmetic checks → NLI (deberta-v3) → answer
                                                          │
                                     Redis semantic cache (verified answers only) → FastAPI
```

Documentation:
[Architecture](docs/ARCHITECTURE.md) ·
[Design decisions](docs/DESIGN_DECISIONS.md) ·
[Evaluation method](docs/EVALUATION.md) ·
[Benchmark results](docs/BENCHMARK.md) ·
[Compliance matrix](docs/COMPLIANCE.md) ·
[Known limitations](docs/KNOWN_LIMITATIONS.md) ·
[Decision log](docs/DECISIONS.md)

## Phases

Each phase is runnable on its own and adds one layer on top of the previous one.

| File | Adds |
|---|---|
| `phase1_naive_rag.py` | Baseline: 500/50-char windows → TextNodes → Qdrant dense search. Also shared LLM adapters and evaluation |
| `phase2_structured_rag.py` | Layout extraction, Markdown table parents + self-contained row children, overlapping semantic prose chunks, full metadata |
| `phase3_hybrid_rag.py` | Identifier-preserving BM25 + dense via RRF (LlamaIndex retrievers) |
| `phase4_rerank_cache.py` | Cross-encoder 20 → 4 (LlamaIndex node postprocessor); Redis semantic cache with version/scope keys and guards |
| `phase5_grounded_citations.py` | Evidence-quote citations, citation/numeric/NLI verification, the end-to-end `GroundedRAGPipeline` |
| `phase6_benchmark.py` | Phase ladder benchmark, RAGAS (faithfulness, context recall, answer relevancy), cold/warm cache run |
| `api.py` | FastAPI service over the Phase 5 pipeline |
| `rag_core.py` | Shared node schema, embedder, tokenizer, Qdrant `DenseIndex` |

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt     # exact tested environment (or requirements.txt: direct pins only)
copy .env.example .env                   # then set GEMINI_API_KEY
python verify_setup.py
```

The three models download from Hugging Face on first use:

- `BAAI/bge-small-en-v1.5`
- `BAAI/bge-reranker-base`
- `cross-encoder/nli-deberta-v3-small`

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | – | Generator. Without a key the API runs retrieval-only |
| `GEMINI_MODEL` | `gemini-3.8-flash` if unset | Generator model. Benchmarks pin `gemini-3.5-flash-lite`; keep it fixed across phase comparisons |
| `QDRANT_LOCATION` / `QDRANT_PATH` / `QDRANT_URL` | `:memory:` | In-memory, embedded on-disk, or a server. Persistent modes reload instead of re-embedding |
| `CACHE_BACKEND` | `auto` | `redis`, `fakeredis` (local demo), `disabled`, or `auto` (Redis if reachable; FakeRedis in development; disabled when `APP_ENV=production`) |
| `REDIS_URL` | `redis://localhost:6379/0` | Real Redis |
| `CACHE_THRESHOLD` / `CACHE_TTL_SECONDS` / `CACHE_MAX_ENTRIES` | 0.94 / 3600 / 1000 | Semantic cache |
| `CHUNK_*` | 384 / 480 / 64 / 96 / 20 | Target, max, overlap and min tokens; breakpoint percentile |
| `NLI_ENTAILMENT_THRESHOLD` | 0.50 | Minimum entailment probability |
| `MAX_CONCURRENT_INFERENCE` | 2 | Requests allowed to run models at once |
| `RERANK_ENABLED` | `true` | `false` skips the cross-encoder and serves fused RRF results directly |
| `LARP_AUTH_ENABLED` / `LARP_API_TOKENS` | `auto` / – | Token-to-document access control (`Bearer` / `X-API-Key`); `auto` enables auth when tokens are set or `APP_ENV=production` |

## Run

```powershell
# Redis (optional; any Redis 6+). For example with Docker:
docker run -d -p 6379:6379 redis:7
# Qdrant server (optional; the default is in-process):
docker run -d -p 6333:6333 qdrant/qdrant      # then QDRANT_URL=http://localhost:6333

uvicorn api:app --port 8000                   # Swagger UI at http://127.0.0.1:8000/docs
```

Example request:

```powershell
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" `
     -d '{"question": "What was Corvane Systems'' net income for fiscal year 2023?"}'
```

Shape of the response (abridged; the numbers are illustrative, not measurements):

```json
{
  "answered": true,
  "verification_status": "verified",
  "insufficient_evidence": false,
  "answer": "Corvane Systems' net income for fiscal 2023 was $41,238 million. [1]",
  "claims": [{"sentence": "...", "status": "SUPPORTED", "reason": "NLI entailment 0.99",
              "citations": [{"chunk_id": "corvane_systems_CRVN_10k:p3:table:01:row:12", "page_number": 3,
                             "evidence_quote": "Years ended Dec 31, 2023: 41,238"}]}],
  "references": [{"ref": 1, "chunk_id": "...", "page_number": 3, "evidence_quote": "..."}],
  "sources": [{"chunk_id": "...", "content_type": "table_row", "parent_id": "...:p3:table:01", "score": 0.98}],
  "cache": {"hit": false, "backend": "redis redis://localhost:6379/0"},
  "timings_ms": {"query_embedding": 24, "bm25": 1, "dense": 8, "rrf": 0, "rerank": 2400,
                 "generation": 1500, "citation_validation": 1, "nli": 60, "total": 4000}
}
```

Other endpoints:

- `GET /health`: corpus version, documents, cache backend
- `GET /chunks/{chunk_id}`: a cited chunk with its metadata and parent Markdown table
- `DELETE /cache`

Status codes:

- `401`: missing or invalid API token (when auth is enabled)
- `403`: caller lacks permission for a requested document, chunk, or `DELETE /cache`
- `422`: invalid input or an unknown `document_ids` entry
- `503`: LLM unavailable (or auth misconfigured)
- `502`: the LLM returned invalid structured output

## Tests

```powershell
python scripts/fetch_real_world_corpus.py   # once: real-world PDFs (otherwise their tests are skipped)
python -m pytest -q                         # unit + integration (local models, in-memory Qdrant, FakeRedis)
python -m pytest -q -m "not integration"    # fast unit tier only
$env:REDIS_URL="redis://localhost:6379/15"; python -m pytest -q -m external     # real Redis (only these touch a server)
$env:RUN_LLM_TESTS="1"; python -m pytest -q -m external                         # real Gemini
```

The 2026-11-30 full test run exercised the local models, a live Gemini request and all six Redis
integration tests against an isolated Redis 8.12.0 server. [Test output](results/benchmark/logs/pytest_quick_wins.log)

## Benchmark

Two separate eval sets, never pooled: `v3` (32 questions over 4 synthetic 10-Ks) and `rw` (34 questions
over 4 public PDFs, split into dev and held-out; sources in `data/real_world/SOURCES.json`).

```powershell
python phase6_benchmark.py --eval v3 --run --llm-delay 1   # answers for p1..p5 (Gemini)
python phase6_benchmark.py --eval rw --run --llm-delay 1
python phase6_benchmark.py --eval rw --run --retrieval-only  # retrieval metrics without an LLM
python phase6_benchmark.py --eval v3 --ragas                 # RAGAS: faithfulness, context recall, answer relevancy
python phase6_benchmark.py --eval v3 --cache-run             # cold vs warm latency with the semantic cache
python phase6_benchmark.py                                   # rebuild docs/BENCHMARK.md from saved results
```

Results: [docs/BENCHMARK.md](docs/BENCHMARK.md). Only measured values appear there; anything not measured
is shown as `-` and explained in the provenance lines. Older results are archived in
`results/legacy_47b7704/` and `results/archive_pre_stabilization/`.

Headline (2026-11-29): hybrid BM25 + dense (p3) carries retrieval quality on both sets. The cross-encoder
(p4) did not pay for its latency: +0.068 MRR on the synthetic set (95% CI includes 0) and -0.118 MRR on
the real PDFs (CI excludes 0), at +3.8 to +6.6 s per query on CPU. The real-world run measures retrieval. The v3 benchmark report records external judge coverage and failures per phase.

Set `RERANK_ENABLED=false` before starting the API to serve fused results directly. The default is
`true`. Both modes have separate answer-cache scopes. The Phase 4 CLI accepts `--no-rerank` and
`--diagnose` for individual evaluation questions. [Commands and interpretation](docs/EVALUATION.md#reproducing-the-reliability-checks)

## Limitations (short)

- No OCR.
- Tables come from PyMuPDF's detector, repaired at the word level; some real layouts (the held-out Apple
  balance sheet) are still mis-detected.
- Small eval sets; the real-world dev split was used while fixing the parser.
- The reranker is slow on CPU and, on these evals, does not improve retrieval.
- Cache guards and numeric checks are vocabulary-based.
- NLI reduces, but does not eliminate, unsupported claims.
- No authentication.

Full list: [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).
