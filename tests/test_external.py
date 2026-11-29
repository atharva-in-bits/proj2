"""External-service tests. Skipped unless the service is configured.

  Real Redis : set REDIS_URL (e.g. redis://localhost:6379/15) -- uses a private namespace
  Real LLM   : set RUN_LLM_TESTS=1 and GEMINI_API_KEY (or ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import os
import uuid

import numpy as np
import pytest

pytestmark = pytest.mark.external


def _redis_or_skip():
    import redis
    url = os.getenv("REDIS_URL")
    if not url:
        pytest.skip("REDIS_URL not set")
    client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1)
    try:
        client.ping()
    except redis.RedisError as e:
        pytest.skip(f"Redis at REDIS_URL unreachable: {e}")
    return client


def test_real_redis_semantic_cache_roundtrip():
    from phase4_rerank_cache import CacheScope, RedisSemanticCache
    client = _redis_or_skip()
    cache = RedisSemanticCache(client=client, backend_label="redis", namespace=f"larp:test:{uuid.uuid4().hex}:",
                               ttl_seconds=30)
    scope = CacheScope("p", "c")
    vec = np.asarray([1.0, 0.0], dtype=np.float32)
    try:
        assert cache.store("What was revenue in 2023?", vec, scope, {"answer": "x"})
        assert cache.lookup("What was revenue in 2023?", vec, scope).payload == {"answer": "x"}
        assert cache.lookup("What was revenue in 2024?", vec, scope) is None
        assert 0 < client.ttl(cache._entry_key(scope, "What was revenue in 2023?")) <= 30
    finally:
        cache.clear()


@pytest.mark.integration
def test_real_llm_end_to_end_on_corpus():
    if os.getenv("RUN_LLM_TESTS") != "1":
        pytest.skip("set RUN_LLM_TESTS=1 to call the real LLM")
    from phase1_naive_rag import EVAL_SETS, build_llm_client
    from phase5_grounded_citations import make_pipeline
    llm = build_llm_client()
    if llm is None:
        pytest.skip("no LLM API key configured")
    _, pdfs = EVAL_SETS["v2"]
    pipe = make_pipeline(pdfs, llm, use_cache=False)
    res = pipe.answer("What was Corvane Systems' net income for fiscal year 2023?")
    assert res.status in ("verified", "partial", "rejected", "abstained")
    if res.answered:
        assert "41,238" in res.answer
        assert all(r["chunk_id"] in {n.metadata["chunk_id"] for n in res.sources} for r in res.references)
