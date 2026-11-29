"""External-service tests. Skipped unless the service is configured.

  Real Redis : set REDIS_URL (e.g. redis://localhost:6379/15) -- every test uses a private namespace
               and deletes its keys afterwards. These are the ONLY tests that talk to a real Redis
               server; everything in tests/test_cache.py runs on FakeRedis.
  Real LLM   : set RUN_LLM_TESTS=1 and GEMINI_API_KEY (or ANTHROPIC_API_KEY)

  docker run -d --name larp-redis -p 6379:6379 redis:7-alpine
  REDIS_URL=redis://localhost:6379/15 pytest -m external -v
"""
from __future__ import annotations

import os
import time
import uuid

import numpy as np
import pytest

pytestmark = pytest.mark.external


def _redis_or_skip():
    import redis
    url = os.getenv("REDIS_URL")
    if not url:
        pytest.skip("REDIS_URL not set")
    client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1, socket_timeout=2)
    try:
        client.ping()
    except redis.RedisError as e:
        pytest.skip(f"Redis at REDIS_URL unreachable: {e}")
    return client


@pytest.fixture
def real_cache():
    from phase4_rerank_cache import RedisSemanticCache
    client = _redis_or_skip()
    assert type(client).__module__.startswith("redis"), "must be redis-py, not FakeRedis"
    info = client.info("server")
    assert "redis_version" in info               # a real server answered INFO
    cache = RedisSemanticCache(client=client, backend_label="redis", namespace=f"larp:test:{uuid.uuid4().hex}:",
                               ttl_seconds=30, threshold=0.94)
    yield cache
    cache.clear()


def unit(*xs):
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_real_redis_semantic_hit_and_guard_miss(real_cache):
    from phase4_rerank_cache import CacheScope
    scope = CacheScope("p", "c")
    assert real_cache.store("What was Corvane's revenue in 2023?", unit(1, 0, 0), scope, {"answer": "x"})
    exact = real_cache.lookup("What was Corvane's revenue in 2023?", unit(1, 0, 0), scope)
    paraphrase = real_cache.lookup("How much revenue did Corvane report in 2023?", unit(1, 0.1, 0), scope)
    assert exact.payload == {"answer": "x"} and paraphrase is not None and paraphrase.similarity < 1.0
    assert real_cache.lookup("What was Corvane's revenue in 2024?", unit(1, 0, 0), scope) is None      # year
    assert real_cache.lookup("What was Corvane's profit in 2023?", unit(1, 0, 0), scope) is None       # metric
    assert real_cache.lookup("What was Corvane's revenue in 2023?", unit(0, 1, 0), scope) is None      # similarity


def test_real_redis_ttl_is_set_and_entries_expire(real_cache):
    from phase4_rerank_cache import CacheScope
    scope = CacheScope("p", "c")
    real_cache.ttl_seconds = 1
    real_cache.store("What was revenue in 2023?", unit(1, 0, 0), scope, {"a": 1})
    key = real_cache._entry_key(scope, "What was revenue in 2023?")
    assert 0 < real_cache.client.pttl(key) <= 1000                 # Redis itself enforces the TTL
    time.sleep(1.5)
    assert real_cache.client.exists(key) == 0
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), scope) is None
    assert real_cache.client.zcard(real_cache._index_key(scope)) == 0   # stale index member pruned


def test_real_redis_document_scope_isolation(real_cache):
    from phase4_rerank_cache import CacheScope
    a, b = CacheScope("p", "c", ("docA",)), CacheScope("p", "c", ("docB",))
    real_cache.store("What was revenue in 2023?", unit(1, 0, 0), a, {"doc": "A"})
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), b) is None
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("p", "c")) is None
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), a).payload == {"doc": "A"}
    keys = list(real_cache.client.scan_iter(match=f"{real_cache.namespace}*"))
    assert keys and all(k.startswith(a.prefix(real_cache.namespace)) for k in keys)   # scope is IN the key


def test_real_redis_corpus_and_pipeline_version_invalidation(real_cache):
    from phase4_rerank_cache import CacheScope
    real_cache.store("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v1", "corpus-v1"), {"a": 1})
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v1", "corpus-v2")) is None
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v2", "corpus-v1")) is None
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v1", "corpus-v1")) is not None


def test_real_redis_recovers_after_server_side_disconnect(real_cache):
    """The server drops our connections (CLIENT KILL); the cache must not raise, and must work again."""
    from phase4_rerank_cache import CacheScope
    scope = CacheScope("p", "c")
    real_cache.store("What was revenue in 2023?", unit(1, 0, 0), scope, {"a": 1})
    import redis
    admin = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    my_id = real_cache.client.client_id()
    admin.client_kill_filter(_id=my_id)
    first = real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), scope)   # may miss, must not raise
    assert first is None or first.payload == {"a": 1}
    assert real_cache.lookup("What was revenue in 2023?", unit(1, 0, 0), scope).payload == {"a": 1}


def test_real_redis_outage_degrades_to_miss_without_raising():
    """A Redis client pointed at a port nobody listens on: lookups miss, stores fail, nothing raises."""
    _redis_or_skip()                                         # only meaningful in the real-Redis tier
    import redis

    from phase4_rerank_cache import CacheScope, RedisSemanticCache
    dead = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.2, socket_timeout=0.2)
    cache = RedisSemanticCache(client=dead, backend_label="redis (dead)")
    assert cache.lookup("q?", unit(1, 0, 0), CacheScope("p", "c")) is None
    assert cache.store("q?", unit(1, 0, 0), CacheScope("p", "c"), {"a": 1}) is False
    assert cache.errors == 2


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
