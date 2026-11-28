"""
FastAPI service exposing the multi-stage RAG pipeline.

Request lifecycle for POST /query:
  1. Semantic cache lookup (Redis / FakeRedis)
  2. Hybrid retrieval + cross-encoder reranking
  3. Structured JSON generation with per-claim citations
  4. Citation integrity and NLI faithfulness verification
  5. Cache persistence for verified responses

Run:
  uvicorn api:app --port 8000
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from phase1_naive_rag import EVAL_SETS, build_llm_client
from phase3_hybrid_rag import labelled_corpus_chunks
from phase4_rerank_cache import RerankedHybridIndex, RedisSemanticCache
from phase5_grounded_citations import FaithfulnessVerifier, generate_structured_answer


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    use_cache: bool = True


class Citation(BaseModel):
    chunk_id: int
    page_number: int


class Claim(BaseModel):
    sentence: str
    status: str                 # SUPPORTED | CONTRADICTED | UNSUPPORTED | UNGROUNDED_CITATION
    reason: str
    citations: list[Citation]


class Source(BaseModel):
    chunk_id: int
    doc_id: str
    pages: list[int]
    score: float
    preview: str


class CacheInfo(BaseModel):
    hit: bool
    similarity: float | None = None
    matched_query: str | None = None


class QueryResponse(BaseModel):
    question: str
    answered: bool
    answer: str | None          # Concatenated SUPPORTED claims with [chunk, page] tags
    faithfulness: float | None  # Ratio of supported claims to total claims
    claims: list[Claim]
    sources: list[Source]
    cache: CacheInfo
    timings_ms: dict[str, float]
    llm_model: str | None


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    _, pdfs = EVAL_SETS["v2"]
    chunks = labelled_corpus_chunks(pdfs)
    index = RerankedHybridIndex()
    index.build(chunks)
    state.update(
        index=index,
        num_chunks=len(chunks),
        cache=RedisSemanticCache(embedder=index.embedder),
        verifier=FaithfulnessVerifier(),
        llm=build_llm_client(),
        startup_ms=(time.perf_counter() - t0) * 1000,
    )
    print(f"[api] ready: {len(chunks)} chunks, cache={state['cache'].backend_label}, "
          f"llm={getattr(state['llm'], 'model', None)}, startup={state['startup_ms']:.0f} ms")
    yield
    state.clear()


app = FastAPI(title="LARP Financial RAG", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks_indexed": state["num_chunks"],
        "cache_backend": state["cache"].backend_label,
        "llm_model": getattr(state["llm"], "model", None),
        "startup_ms": round(state["startup_ms"]),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    # Sync handler runs in FastAPI's worker threadpool because embedding, reranking, and NLI are CPU-bound.
    index, cache, verifier, llm = state["index"], state["cache"], state["verifier"], state["llm"]
    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    t = time.perf_counter()
    qvec = cache.embed_query(req.question)
    hit = cache.lookup(req.question, query_vec=qvec) if req.use_cache else None
    timings["cache_lookup"] = (time.perf_counter() - t) * 1000
    cached = None
    if hit is not None and hit.answer:
        try:
            cached = json.loads(hit.answer)
        except json.JSONDecodeError:
            # Ignore plain-text cache entries written by the Phase 4 CLI.
            cached = None
    if cached is not None:
        cached["question"] = req.question
        cached["cache"] = CacheInfo(hit=True, similarity=hit.similarity, matched_query=hit.matched_query)
        timings["total"] = (time.perf_counter() - t_total) * 1000
        cached["timings_ms"] = timings
        return QueryResponse(**cached)

    t = time.perf_counter()
    retrieved = index.search(req.question)
    timings["retrieval"] = (time.perf_counter() - t) * 1000
    sources = [Source(chunk_id=c.chunk_id, doc_id=c.doc_id, pages=c.pages, score=s, preview=c.text[:160])
               for c, s in retrieved]

    response = QueryResponse(
        question=req.question, answered=False, answer=None, faithfulness=None, claims=[],
        sources=sources, cache=CacheInfo(hit=False), timings_ms=timings,
        llm_model=getattr(llm, "model", None),
    )
    if llm is None:
        # Operate in retrieval-only mode when no LLM API key is configured.
        timings["total"] = (time.perf_counter() - t_total) * 1000
        response.timings_ms = timings
        return response

    try:
        raw, llm_ms, error = generate_structured_answer(llm, req.question, retrieved)
    except SystemExit as e:
        # Phase 1 adapters raise SystemExit on invalid API keys or malformed 4xx requests.
        raise HTTPException(status_code=502, detail=str(e))
    timings["llm"] = llm_ms
    if error:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {error}")

    t = time.perf_counter()
    verified = verifier.verify(raw, retrieved)
    timings["verify"] = (time.perf_counter() - t) * 1000

    response.answered = verified.answered
    response.answer = verified.verified_text
    response.faithfulness = verified.faithfulness_score
    response.claims = [
        Claim(sentence=c.sentence, status=c.status, reason=c.reason,
              citations=[Citation(chunk_id=s.chunk_id, page_number=s.page_number) for s in c.citations])
        for c in verified.claims
    ]

    if req.use_cache:
        cache.store(req.question, retrieved, response.model_dump_json(), query_vec=qvec)

    timings["total"] = (time.perf_counter() - t_total) * 1000
    # Reassign so Pydantic reflects timings mutated after QueryResponse instantiation.
    response.timings_ms = timings
    return response


@app.delete("/cache")
def clear_cache() -> dict:
    return {"cleared": state["cache"].clear()}
