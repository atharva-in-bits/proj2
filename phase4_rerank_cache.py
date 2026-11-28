"""
Phase 4: Cross-encoder reranking and Redis semantic cache.

Re-scores top-20 hybrid RRF candidates using `BAAI/bge-reranker-base` to select the
final top-4 chunks, and caches verified query results in Redis (with `FakeRedis`
fallback) keyed by embedding similarity and exact-token guards.

Run:
  python phase4_rerank_cache.py --demo-cache
  python phase4_rerank_cache.py --retrieval-only
  python phase4_rerank_cache.py --ask "What was Corvane's net income in 2023?" --show-chunks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import redis
from sentence_transformers import CrossEncoder

from phase1_naive_rag import (
    BGE_QUERY_PREFIX, EMBED_MODEL, EVAL_SETS, RESULTS_DIR, ROOT, TOP_K,
    Chunk, add_common_args, build_llm_client, evaluate, generate_answer,
    print_report, save_results,
)
from phase3_hybrid_rag import HybridIndex, labelled_corpus_chunks

RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 20
CACHE_NAMESPACE = "larp:semcache:v1:"
DEFAULT_CACHE_TTL = int(os.getenv("REDIS_TTL_SECONDS", "3600"))
DEFAULT_CACHE_THRESHOLD = float(os.getenv("CACHE_THRESHOLD", "0.94"))

# Guard tokens prevent false semantic hits across distinct years, amounts, or hyphenated IDs.
GUARD_TOKEN_RE = re.compile(r"\b\d+(?:[.,/]\d+)*\b|\b[A-Z0-9]+(?:-[A-Z0-9]+)+\b")


class RerankedHybridIndex:
    """Two-stage retriever: hybrid RRF candidate generation followed by cross-encoder reranking."""

    def __init__(self, rerank_model: str = RERANK_MODEL, candidates: int = RERANK_CANDIDATES) -> None:
        self.hybrid = HybridIndex()
        self.reranker = CrossEncoder(rerank_model)
        self.rerank_model = rerank_model
        self.candidates = candidates

    @property
    def embedder(self):
        return self.hybrid.dense.embedder

    def build(self, chunks: list[Chunk]) -> float:
        return self.hybrid.build(chunks)

    def search(self, question: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        pool = [c for c, _ in self.hybrid.search(question, k=self.candidates)]
        if not pool:
            return []
        pairs = [(question, c.text) for c in pool]
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(pool, scores), key=lambda x: float(x[1]), reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:k]]


@dataclass
class CacheResult:
    hit: bool
    chunks: list[tuple[Chunk, float]]
    answer: str | None = None
    similarity: float = 0.0
    matched_query: str | None = None
    latency_ms: float = 0.0


def extract_guard_tokens(query: str) -> list[str]:
    """
    Extract exact years, numbers, tickers, and product/filing codes from a query.
    Prevents '2024 net income' from falsely hitting a cached '2023 net income' entry.
    """
    return sorted(set(GUARD_TOKEN_RE.findall(query)))


def _connect_redis() -> tuple[redis.Redis, str]:
    """
    Create a Redis client backed by a ConnectionPool.
    Falls back to in-memory FakeRedis if REDIS_MODE=memory or localhost:6379 is offline.
    """
    mode = os.getenv("REDIS_MODE", "auto").lower()
    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", "6379"))
    db = int(os.getenv("REDIS_DB", "0"))

    if mode != "memory":
        try:
            pool = redis.ConnectionPool(
                host=host, port=port, db=db,
                socket_connect_timeout=1.0, socket_timeout=1.0,
                max_connections=16, decode_responses=True,
            )
            client = redis.Redis(connection_pool=pool)
            client.ping()
            return client, f"redis://{host}:{port}/{db}"
        except (redis.ConnectionError, redis.TimeoutError):
            if mode == "redis":
                raise

    import fakeredis
    return fakeredis.FakeRedis(decode_responses=True), "fakeredis://memory"


class RedisSemanticCache:
    """
    Caches (chunks, answer) in Redis keyed by normalized query embedding + guard tokens.
    """

    def __init__(
        self,
        embedder,
        threshold: float = DEFAULT_CACHE_THRESHOLD,
        ttl_seconds: int = DEFAULT_CACHE_TTL,
        namespace: str = CACHE_NAMESPACE,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.namespace = namespace
        self.client, self.backend_label = _connect_redis()

    def embed_query(self, query: str) -> np.ndarray:
        vec = self.embedder.encode(BGE_QUERY_PREFIX + query, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def _cache_key(self, query: str) -> str:
        digest = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:16]
        return f"{self.namespace}{digest}"

    def lookup(self, query: str, query_vec: np.ndarray | None = None) -> CacheResult | None:
        if query_vec is None:
            query_vec = self.embed_query(query)
        incoming_guards = extract_guard_tokens(query)

        keys = list(self.client.scan_iter(match=f"{self.namespace}*", count=100))
        if not keys:
            return None

        raw_entries = self.client.mget(keys)
        best_sim = -1.0
        best_entry: dict[str, Any] | None = None

        for raw in raw_entries:
            if not raw:
                continue
            entry = json.loads(raw)
            if entry.get("guard_tokens", []) != incoming_guards:
                continue
            cached_vec = np.asarray(entry["embedding"], dtype=np.float32)
            # Vectors are L2-normalized, so dot product equals cosine similarity.
            sim = float(np.dot(query_vec, cached_vec))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            chunks = [(Chunk(**item["chunk"]), float(item["score"])) for item in best_entry["chunks"]]
            return CacheResult(
                hit=True,
                chunks=chunks,
                answer=best_entry.get("answer"),
                similarity=best_sim,
                matched_query=best_entry["query"],
            )
        return None

    def store(
        self,
        query: str,
        chunks: list[tuple[Chunk, float]],
        answer: str | None = None,
        query_vec: np.ndarray | None = None,
    ) -> str:
        if query_vec is None:
            query_vec = self.embed_query(query)
        key = self._cache_key(query)
        payload = {
            "query": query,
            "embedding": query_vec.tolist(),
            "guard_tokens": extract_guard_tokens(query),
            "chunks": [{"chunk": asdict(c), "score": float(score)} for c, score in chunks],
            "answer": answer,
            "created_at": time.time(),
        }
        self.client.set(key, json.dumps(payload), ex=self.ttl_seconds)
        return key

    def clear(self) -> int:
        keys = list(self.client.scan_iter(match=f"{self.namespace}*", count=100))
        return int(self.client.delete(*keys)) if keys else 0


class CachedRAGPipeline:
    """Executes queries through SemanticCache first, falling back to RerankedHybridIndex."""

    def __init__(self, index: RerankedHybridIndex, cache: RedisSemanticCache, llm=None) -> None:
        self.index = index
        self.cache = cache
        self.llm = llm

    def query(self, question: str) -> CacheResult:
        t0 = time.perf_counter()
        qvec = self.cache.embed_query(question)

        cached = self.cache.lookup(question, query_vec=qvec)
        if cached is not None:
            # Populate answer on cache entries originally written in retrieval-only mode.
            if self.llm is not None and cached.answer is None:
                answer, _, _ = generate_answer(self.llm, question, cached.chunks)
                cached.answer = answer
                self.cache.store(question, cached.chunks, answer, query_vec=qvec)
            cached.latency_ms = (time.perf_counter() - t0) * 1000
            return cached

        chunks = self.index.search(question)
        answer = None
        if self.llm is not None:
            answer, _, error = generate_answer(self.llm, question, chunks)
            if error is None:
                self.cache.store(question, chunks, answer, query_vec=qvec)
        else:
            self.cache.store(question, chunks, None, query_vec=qvec)

        return CacheResult(
            hit=False,
            chunks=chunks,
            answer=answer,
            similarity=0.0,
            matched_query=None,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


def print_delta_vs_phase3(report: dict, config: dict) -> None:
    suffix = "" if config["llm_model"] else "_retrieval"
    p3_path = RESULTS_DIR / f"phase3_hybrid_{config['eval']}{suffix}.json"
    if not p3_path.exists():
        print(f"(no Phase 3 baseline at {p3_path.relative_to(ROOT)} -- skipping delta)")
        return
    base = json.loads(p3_path.read_text(encoding="utf-8"))["summary"]
    cur = report["summary"]
    print(f"\nDELTA vs PHASE 3   [eval {config['eval']}]")
    print(f"  {'metric':<26}{'phase3':>10}{'phase4':>10}{'delta':>10}")
    for k in ("page_hit@k", "fact_recall@k", "answer_accuracy", "retrieval_p50_ms", "retrieval_p95_ms"):
        if isinstance(base.get(k), (int, float)) and isinstance(cur.get(k), (int, float)):
            print(f"  {k:<26}{base[k]:>10.3f}{cur[k]:>10.3f}{cur[k] - base[k]:>+10.3f}")


def run_cache_demo(pipeline: CachedRAGPipeline) -> None:
    """Controlled demo: cold miss -> exact hit -> paraphrase hit -> year-guard miss -> company miss."""
    pipeline.cache.clear()
    probes = [
        ("Cold miss", "What was Corvane Systems' net income in fiscal 2023?"),
        ("Exact repeat (hit)", "What was Corvane Systems' net income in fiscal 2023?"),
        ("Paraphrase (hit)", "Tell me the 2023 net income for Corvane Systems"),
        ("Year-guard check (miss)", "What was Corvane Systems' net income in fiscal 2024?"),
        ("Company check (miss)", "What was Nimbus Dynamics' net income in fiscal 2023?"),
    ]
    print(f"\nSEMANTIC CACHE DEMO   [backend={pipeline.cache.backend_label}, threshold={pipeline.cache.threshold}]")
    print("-" * 96)
    for label, q in probes:
        res = pipeline.query(q)
        status = f"HIT (sim={res.similarity:.4f}, matched='{res.matched_query}')" if res.hit else "MISS (ran hybrid + reranker)"
        top_chunk = res.chunks[0][0].doc_id if res.chunks else "-"
        print(f"  [{label:<24}] {res.latency_ms:6.1f} ms | {status} | top={top_chunk}")
    print("-" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 (Stage 3): cross-encoder reranking + Redis semantic cache")
    add_common_args(parser)
    parser.set_defaults(repeats=3)
    parser.add_argument("--demo-cache", action="store_true", help="run the semantic cache hit/miss demo and exit")
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    print(f"[1/4] Structured parsing + company labels for {len(pdfs)} document(s) ...")
    chunks = labelled_corpus_chunks(pdfs)

    print(f"[2/4] Building HybridIndex + loading CrossEncoder ({RERANK_MODEL}) ...")
    index = RerankedHybridIndex()
    build_ms = index.build(chunks)

    print("[3/4] Connecting Redis Semantic Cache ...")
    cache = RedisSemanticCache(embedder=index.embedder)
    print(f"      cache backend: {cache.backend_label} (ttl={cache.ttl_seconds}s, threshold={cache.threshold})")

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"retrieval+LLM ({llm.model})" if llm else "retrieval-only"

    if args.demo_cache:
        run_cache_demo(CachedRAGPipeline(index, cache, llm=None))
        return

    if args.ask:
        pipeline = CachedRAGPipeline(index, cache, llm=llm)
        res = pipeline.query(args.ask)
        tag = f"CACHE HIT (sim={res.similarity:.4f})" if res.hit else "CACHE MISS"
        print(f"\n[{tag} | {res.latency_ms:.1f} ms]")
        for c, score in res.chunks:
            print(f"  chunk {c.chunk_id:>3}  {c.doc_id}  pages={c.pages}  rerank_score={score:.4f}")
            if args.show_chunks:
                print("    | " + c.text.replace("\n", "\n    | "))
        if res.answer is not None:
            print(f"\nAnswer: {res.answer}")
        return

    print(f"[4/4] Evaluating reranker against {eval_path.name} ({mode}, repeats={args.repeats}) ...")
    report = evaluate(index, llm, args.repeats, eval_path, args.llm_delay)
    config = {
        "eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(chunks),
        "index_build_ms": build_ms, "mode": mode,
        "chunking": "structured + company label",
        "retrieval": f"hybrid BM25+dense (RRF top {RERANK_CANDIDATES}) -> {RERANK_MODEL} top {TOP_K}",
        "cache_backend": cache.backend_label,
        "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None,
    }
    print_report(report, config, title="PHASE 4 (STAGE 3) -- CROSS-ENCODER RERANKING + SEMANTIC CACHE")
    print_delta_vs_phase3(report, config)
    print(f"\nSaved -> {save_results('phase4_rerank', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
