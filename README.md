# LARP — Multi-Stage Financial RAG Pipeline

A multi-stage Retrieval-Augmented Generation (RAG) and verification pipeline for 10-K financial filings, built incrementally with phase-by-phase evaluations and RAGAS benchmarks.

## Architecture

```text
PDFs
 └─► Structure-aware ingestion (PyMuPDF table rows + heading-prefixed prose + doc headers)
      └─► Hybrid retrieval (Qdrant dense bge-small-en-v1.5 + BM25, fused with RRF k=60)
           └─► Cross-encoder reranker (BAAI/bge-reranker-base: top-20 -> top-4)
                ├─► Redis semantic cache (cosine threshold + numeric/code guard tokens)
                └─► Structured LLM output (Pydantic JSON) -> Citation + NLI verifier (DeBERTa-v3)
```

- **Phase 1 ([phase1_naive_rag.py](phase1_naive_rag.py)):** Baseline 500/50-char sliding window chunker and dense vector search in Qdrant.
- **Phase 2 ([phase2_structured_rag.py](phase2_structured_rag.py)):** Structure-aware PDF ingestion (`find_tables()` bounding-box cell extraction, denormalized table rows, heading-prefixed prose).
- **Phase 3 ([phase3_hybrid_rag.py](phase3_hybrid_rag.py)):** Document-level running-header labels and hybrid retrieval combining BM25 and dense search via Reciprocal Rank Fusion (RRF).
- **Phase 4 ([phase4_rerank_cache.py](phase4_rerank_cache.py)):** Cross-encoder reranking (`BAAI/bge-reranker-base`) and Redis semantic cache (with `FakeRedis` fallback and exact-token guards).
- **Phase 5 ([phase5_grounded_citations.py](phase5_grounded_citations.py)):** Structured `GroundedResponse` JSON generation with `[chunk_id, page_number]` citations and two-layer verification (structural citation check + `cross-encoder/nli-deberta-v3-small` entailment).
- **Phase 6 ([phase6_benchmark.py](phase6_benchmark.py)):** Side-by-side benchmark runner and RAGAS evaluation (`docs/BENCHMARK.md`).
- **API ([api.py](api.py)):** FastAPI service (`GET /health`, `POST /query`, `DELETE /cache`).

## Benchmark Summary (Eval v2 — 26 questions, 4-company corpus)

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the full comparison table and [docs/DECISIONS.md](docs/DECISIONS.md) for architectural notes.

| Phase | Pipeline | Page Hit | Fact Recall | Answer Acc | RAGAS Faithfulness | Retrieval P50 |
|---|---|---:|---:|---:|---:|---:|
| `p1` | Naive 500-char chunks, dense search | 0.87 | 0.45 | 0.52 | 0.89 | 41 ms |
| `p2` | + Structure-aware chunks | 0.70 | 0.54 | 0.62 | 0.74 | 41 ms |
| `p3` | + Company labels, hybrid BM25+dense (RRF) | 0.96 | 0.93 | 0.94 | 0.96 | 44 ms |
| `p4` | + Cross-encoder reranker | 0.96 | 0.93 | 0.94 | — | 2502 ms |
| `p5` | + Cited JSON answers, NLI fact-check | 0.96 | 0.93 | — | — | 2899 ms |

## Setup & Usage

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure environment
copy .env.example .env
# Set GEMINI_API_KEY or ANTHROPIC_API_KEY in .env

# 3. Verify environment and run tests
python verify_setup.py
python -m pytest tests/ -v
```

### Running the FastAPI Service

```powershell
uvicorn api:app --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### Running CLI Phases & Benchmarks

```powershell
python phase3_hybrid_rag.py --retrieval-only
python phase4_rerank_cache.py --demo-cache
python phase5_grounded_citations.py --demo-verify
python phase6_benchmark.py --run --ragas
```
