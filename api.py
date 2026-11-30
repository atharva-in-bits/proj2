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

import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from phase1_naive_rag import ROOT, build_llm_client
from phase5_grounded_citations import PASSING, PipelineResult, make_pipeline
from rag_core import PAGE_NUMBERING, chunk_id, doc_id, node_pages, stable_uuid

log = logging.getLogger("larp.api")


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller and the server-enforced document scope they may access."""
    subject: str
    allowed_documents: frozenset[str] | None   # None = wildcard access to all corpus documents
    can_clear_cache: bool = False


def load_auth_policy() -> tuple[bool, dict[str, AuthPrincipal]]:
    """Load token policies from LARP_API_TOKENS and determine whether auth is active.

    In development with no LARP_API_TOKENS configured, LARP_AUTH_ENABLED=auto allows anonymous
    local exploration. In production (APP_ENV=production) or when tokens are configured, auth is
    enforced server-side and document_ids are bounded by the caller's policy.
    """
    mode = os.getenv("LARP_AUTH_ENABLED", "auto").strip().lower()
    if mode not in {"auto", "true", "false"}:
        raise ValueError("LARP_AUTH_ENABLED must be auto, true, or false")
    raw = os.getenv("LARP_API_TOKENS", "").strip()
    tokens: dict[str, AuthPrincipal] = {}
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("LARP_API_TOKENS must be a JSON object mapping tokens to policies")
        for token, spec in parsed.items():
            if not isinstance(token, str) or not token:
                raise ValueError("LARP_API_TOKENS keys must be non-empty strings")
            if spec == "*" or (isinstance(spec, dict) and spec.get("documents") == "*"):
                allowed = None
            elif isinstance(spec, list):
                allowed = frozenset(str(d) for d in spec)
            elif isinstance(spec, dict) and isinstance(spec.get("documents"), list):
                allowed = frozenset(str(d) for d in spec["documents"])
            else:
                raise ValueError(f"invalid policy for token {token!r}")
            can_clear = bool(spec.get("can_clear_cache", False)) if isinstance(spec, dict) else False
            subject = str(spec.get("subject", f"token:{token[:4]}")) if isinstance(spec, dict) else f"token:{token[:4]}"
            tokens[token] = AuthPrincipal(subject=subject, allowed_documents=allowed, can_clear_cache=can_clear)
    is_prod = os.getenv("APP_ENV", "development").strip().lower() == "production"
    enabled = (mode == "true") or (mode == "auto" and (bool(tokens) or is_prod))
    return enabled, tokens


def _extract_token(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization:
        scheme, _, creds = authorization.partition(" ")
        if scheme.lower() == "bearer" and creds.strip():
            return creds.strip()
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return None


def _match_token(candidate: str | None, tokens: dict[str, AuthPrincipal]) -> AuthPrincipal | None:
    if not candidate:
        return None
    matched: AuthPrincipal | None = None
    for secret, principal in tokens.items():
        if hmac.compare_digest(candidate, secret):
            matched = principal
    return matched


def require_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> AuthPrincipal:
    enabled, tokens = load_auth_policy()
    if not enabled:
        return AuthPrincipal(subject="anonymous-dev", allowed_documents=None, can_clear_cache=True)
    if not tokens:
        raise HTTPException(status_code=503, detail="authentication enabled but LARP_API_TOKENS is not configured")
    principal = _match_token(_extract_token(authorization, x_api_key), tokens)
    if principal is None:
        raise HTTPException(status_code=401, detail="invalid or missing API token",
                            headers={"WWW-Authenticate": "Bearer"})
    return principal


def optional_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> AuthPrincipal | None:
    enabled, tokens = load_auth_policy()
    if not enabled:
        return AuthPrincipal(subject="anonymous-dev", allowed_documents=None, can_clear_cache=True)
    return _match_token(_extract_token(authorization, x_api_key), tokens)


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
    enabled, tokens = load_auth_policy()
    if enabled and not tokens and os.getenv("APP_ENV", "development").strip().lower() == "production":
        raise RuntimeError("LARP_API_TOKENS must be configured when APP_ENV=production")
    t0 = time.perf_counter()
    corpus_dir = Path(os.getenv("LARP_CORPUS_DIR", ROOT / "data" / "corpus"))
    pdfs = sorted(corpus_dir.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"no PDFs found in {corpus_dir}")
    pipeline = make_pipeline(pdfs, build_llm_client())
    state.update(pipeline=pipeline, startup_ms=(time.perf_counter() - t0) * 1000)
    log.info("ready: %d nodes, corpus=%s, cache=%s, llm=%s, auth=%s, startup=%.0f ms",
             len(pipeline.index.corpus.nodes), pipeline.index.corpus.version,
             pipeline.cache.backend_label if pipeline.cache else None,
             getattr(pipeline.llm, "model", None), enabled, state["startup_ms"])
    yield
    state.clear()


app = FastAPI(title="LARP Financial RAG", version="2.0", lifespan=lifespan)


def _pipeline():
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="service is starting")
    return state["pipeline"]


def _authorize_query_documents(requested: list[str] | None, corpus_docs: set[str],
                               principal: AuthPrincipal) -> list[str] | None:
    """Resolve effective retrieval scope from server-side permissions, never trusting raw filters."""
    if principal.allowed_documents is None:
        if requested:
            unknown = set(requested) - corpus_docs
            if unknown:
                raise HTTPException(status_code=422, detail=f"unknown document_ids: {sorted(unknown)}")
        return requested
    if requested:
        forbidden = set(requested) - principal.allowed_documents
        if forbidden:
            raise HTTPException(status_code=403, detail=f"forbidden document_ids: {sorted(forbidden)}")
        unknown = set(requested) - corpus_docs
        if unknown:
            raise HTTPException(status_code=422, detail=f"unknown document_ids: {sorted(unknown)}")
        return requested
    allowed_in_corpus = sorted(principal.allowed_documents & corpus_docs)
    if not allowed_in_corpus:
        raise HTTPException(status_code=403, detail="no authorized documents available")
    return allowed_in_corpus


@app.get("/health")
def health(principal: AuthPrincipal | None = Depends(optional_principal)) -> dict:
    p = _pipeline()
    corpus = p.index.corpus
    enabled, _ = load_auth_policy()
    if enabled and principal is None:
        return {"status": "ok", "auth_enabled": True}
    all_docs = sorted({doc_id(n) for n in corpus.nodes})
    visible_docs = all_docs if (principal is None or principal.allowed_documents is None) \
        else [d for d in all_docs if d in principal.allowed_documents]
    return {
        "status": "ok",
        "auth_enabled": enabled,
        "chunks_indexed": len(corpus.nodes),
        "documents": visible_docs,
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
def query(req: QueryRequest, principal: AuthPrincipal = Depends(require_principal)) -> QueryResponse:
    p = _pipeline()
    corpus_docs = {doc_id(n) for n in p.index.corpus.nodes}
    effective_docs = _authorize_query_documents(req.document_ids, corpus_docs, principal)
    try:
        result = p.answer(req.question, document_ids=effective_docs, use_cache=req.use_cache)
    except SystemExit as e:
        # Provider adapters raise SystemExit for rejected keys / malformed requests.
        raise HTTPException(status_code=502, detail=str(e))
    if result.status == "generation_failed":
        if result.error_kind == "unavailable":
            raise HTTPException(status_code=503, detail=f"LLM unavailable: {result.error}")
        raise HTTPException(status_code=502, detail=f"LLM returned invalid structured output: {result.error}")
    return to_response(result, getattr(p.llm, "model", None), p.cache.backend_label if p.cache else None)


@app.get("/chunks/{chunk_id:path}")
def get_chunk(chunk_id: str, principal: AuthPrincipal = Depends(require_principal)) -> dict:
    """Inspect a cited chunk: its text, metadata and (for table rows) the parent Markdown table."""
    corpus = _pipeline().index.corpus
    node = corpus.docstore.get_node(stable_uuid(chunk_id), raise_error=False)
    if node is None:
        raise HTTPException(status_code=404, detail="unknown chunk_id")
    if principal.allowed_documents is not None and doc_id(node) not in principal.allowed_documents:
        raise HTTPException(status_code=403, detail="forbidden chunk")
    parent = corpus.parent_of(node)
    hidden = {"row_cells", "columns"}
    return {"chunk_id": chunk_id, "text": node.text,
            "metadata": {k: v for k, v in node.metadata.items() if k not in hidden},
            "parent_markdown": parent.text if parent is not None else None}


@app.delete("/cache")
def clear_cache(principal: AuthPrincipal = Depends(require_principal)) -> dict:
    if not principal.can_clear_cache:
        raise HTTPException(status_code=403, detail="cache clear requires admin permission")
    p = _pipeline()
    return {"cleared": p.cache.clear() if p.cache else 0}
