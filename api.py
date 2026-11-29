"""
FastAPI service exposing the full pipeline (phase5_grounded_citations.GroundedRAGPipeline).

POST /query lifecycle:
  request validation -> semantic cache lookup -> (miss) BM25 + dense -> RRF top-20
  -> cross-encoder top-4 -> structured LLM generation -> citation validation -> NLI
  -> answer built from verified claims -> cache store (fully verified answers only)

Endpoints: GET /health, POST /query, GET /chunks/{chunk_id}, DELETE /cache.
Models and indexes load once at startup (lifespan). Handlers are plain `def`, so FastAPI runs
them in its threadpool; the CPU-bound model calls are additionally limited by a semaphore
inside the pipeline (MAX_CONCURRENT_INFERENCE).

Run:
  uvicorn api:app --port 8000
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from phase1_naive_rag import ROOT, build_llm_client
from phase5_grounded_citations import PASSING, PipelineResult, make_pipeline
from rag_core import PAGE_NUMBERING, chunk_id, doc_id, node_pages, stable_uuid

log = logging.getLogger("larp.api")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    use_cache: bool = True
    document_ids: list[str] | None = Field(default=None, max_length=50,
                                           description="Restrict retrieval to these documents (see /health)")


class Citation(BaseModel):
    chunk_id: str
    page_number: int = Field(..., description=f"{PAGE_NUMBERING} physical PDF page")
    evidence_quote: str


class Claim(BaseModel):
    sentence: str
    status: str = Field(..., description="SUPPORTED | DERIVED pass; UNCITED | INVALID_CITATION | "
                                         "NUMERIC_MISMATCH | CONTRADICTED | UNSUPPORTED are rejected")
    reason: str
    citations: list[Citation]
    entailment: float | None = None
    calculation: str | None = None


class Reference(BaseModel):
    ref: int
    chunk_id: str
    page_number: int
    evidence_quote: str


class Source(BaseModel):
    chunk_id: str
    doc_id: str
    pages: list[int]
    content_type: str
    section: str | None
    parent_id: str | None
    score: float
    preview: str


class CacheInfo(BaseModel):
    hit: bool
    similarity: float | None = None
    matched_query: str | None = None
    backend: str | None = None


class QueryResponse(BaseModel):
    question: str
    answered: bool
    verification_status: str = Field(..., description="verified | partial | rejected | abstained | retrieval_only")
    insufficient_evidence: bool
    answer: str | None = Field(..., description="Built only from verified claims; [n] -> references")
    faithfulness: float | None = Field(..., description="Share of generated claims that passed verification")
    claims: list[Claim]
    references: list[Reference]
    sources: list[Source]
    cache: CacheInfo
    timings_ms: dict[str, float]
    llm_model: str | None


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    corpus_dir = Path(os.getenv("LARP_CORPUS_DIR", ROOT / "data" / "corpus"))
    pdfs = sorted(corpus_dir.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"no PDFs found in {corpus_dir}")
    pipeline = make_pipeline(pdfs, build_llm_client())
    state.update(pipeline=pipeline, startup_ms=(time.perf_counter() - t0) * 1000)
    log.info("ready: %d nodes, corpus=%s, cache=%s, llm=%s, startup=%.0f ms", len(pipeline.index.corpus.nodes),
             pipeline.index.corpus.version, pipeline.cache.backend_label if pipeline.cache else None,
             getattr(pipeline.llm, "model", None), state["startup_ms"])
    yield
    state.clear()


app = FastAPI(title="LARP Financial RAG", version="2.0", lifespan=lifespan)


def _pipeline():
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="service is starting")
    return state["pipeline"]


@app.get("/health")
def health() -> dict:
    p = _pipeline()
    corpus = p.index.corpus
    return {
        "status": "ok",
        "chunks_indexed": len(corpus.nodes),
        "documents": sorted({doc_id(n) for n in corpus.nodes}),
        "corpus_version": corpus.version,
        "cache_backend": p.cache.backend_label if p.cache else "disabled",
        "cache_errors": p.cache.errors if p.cache else 0,
        "llm_model": getattr(p.llm, "model", None),
        "startup_ms": round(state["startup_ms"]),
    }


def to_response(r: PipelineResult, llm_model: str | None, backend: str | None) -> QueryResponse:
    claims = [Claim(sentence=v.text, status=v.status, reason=v.reason, entailment=v.entailment,
                    calculation=v.calculation, citations=[Citation(**c.model_dump()) for c in v.citations])
              for v in r.claims]
    passed = sum(v.status in PASSING for v in r.claims)
    return QueryResponse(
        question=r.question, answered=r.answered, verification_status=r.status,
        insufficient_evidence=r.insufficient_evidence, answer=r.answer,
        faithfulness=(passed / len(r.claims)) if r.claims else None,
        claims=claims, references=[Reference(**x) for x in r.references],
        sources=[Source(chunk_id=chunk_id(n.node), doc_id=doc_id(n.node), pages=node_pages(n.node),
                        content_type=n.node.metadata.get("content_type", ""),
                        section=n.node.metadata.get("section"), parent_id=n.node.metadata.get("parent_id"),
                        score=float(n.score or 0.0), preview=n.node.text[:200]) for n in r.sources],
        cache=CacheInfo(hit=r.cache_hit, similarity=r.cache_similarity, matched_query=r.cache_matched_query,
                        backend=backend),
        timings_ms={k: round(v, 2) for k, v in r.timings_ms.items()},
        llm_model=llm_model,
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    p = _pipeline()
    if req.document_ids:
        unknown = set(req.document_ids) - {doc_id(n) for n in p.index.corpus.nodes}
        if unknown:
            raise HTTPException(status_code=422, detail=f"unknown document_ids: {sorted(unknown)}")
    try:
        result = p.answer(req.question, document_ids=req.document_ids, use_cache=req.use_cache)
    except SystemExit as e:
        # Provider adapters raise SystemExit for rejected keys / malformed requests.
        raise HTTPException(status_code=502, detail=str(e))
    if result.status == "generation_failed":
        if result.error_kind == "unavailable":
            raise HTTPException(status_code=503, detail=f"LLM unavailable: {result.error}")
        raise HTTPException(status_code=502, detail=f"LLM returned invalid structured output: {result.error}")
    return to_response(result, getattr(p.llm, "model", None), p.cache.backend_label if p.cache else None)


@app.get("/chunks/{chunk_id:path}")
def get_chunk(chunk_id: str) -> dict:
    """Inspect a cited chunk: its text, metadata and (for table rows) the parent Markdown table."""
    corpus = _pipeline().index.corpus
    node = corpus.docstore.get_node(stable_uuid(chunk_id), raise_error=False)
    if node is None:
        raise HTTPException(status_code=404, detail="unknown chunk_id")
    parent = corpus.parent_of(node)
    hidden = {"row_cells", "columns"}
    return {"chunk_id": chunk_id, "text": node.text,
            "metadata": {k: v for k, v in node.metadata.items() if k not in hidden},
            "parent_markdown": parent.text if parent is not None else None}


@app.delete("/cache")
def clear_cache() -> dict:
    p = _pipeline()
    return {"cleared": p.cache.clear() if p.cache else 0}
