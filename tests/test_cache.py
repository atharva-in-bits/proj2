"""Semantic cache: similarity, guards, scope/version isolation, TTL, bounds, Redis failure, cache policy."""
from __future__ import annotations

import time
from types import SimpleNamespace

import fakeredis
import numpy as np
import pytest
import redis
from llama_index.core.schema import NodeWithScore

import phase5_grounded_citations as p5
from phase4_rerank_cache import CacheScope, RedisSemanticCache, RetrievalTrace, extract_guard_signature
from rag_core import make_node

SCOPE = CacheScope("pipe-v1", "corpus-v1")


def unit(*xs):
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def make_cache(**kw):
    return RedisSemanticCache(client=fakeredis.FakeRedis(decode_responses=True), backend_label="fake",
                              threshold=0.94, **kw)


def test_exact_repeat_hits():
    c = make_cache()
    c.store("What was Apple's FY2023 revenue?", unit(1, 0, 0), SCOPE, {"answer": "A"})
    hit = c.lookup("What was Apple's FY2023 revenue?", unit(1, 0, 0), SCOPE)
    assert hit and hit.payload == {"answer": "A"} and hit.similarity == pytest.approx(1.0)


def test_safe_paraphrase_is_semantic_hit():
    c = make_cache()
    c.store("What was Apple's FY2023 revenue?", unit(1, 0.05, 0), SCOPE, {"answer": "A"})
    hit = c.lookup("How much revenue did Apple generate in FY2023?", unit(1, 0.10, 0), SCOPE)
    assert hit is not None and 0.94 <= hit.similarity < 1.0


def test_below_threshold_misses():
    c = make_cache()
    c.store("What was Apple's FY2023 revenue?", unit(1, 0, 0), SCOPE, {"answer": "A"})
    assert c.lookup("What was Apple's FY2023 revenue?", unit(1, 1, 0), SCOPE) is None


@pytest.mark.parametrize("cached, incoming", [
    ("What was Apple's FY2023 revenue?", "What was Apple's FY2024 revenue?"),          # different year
    ("What was Apple's Q3 FY2023 revenue?", "What was Apple's Q4 FY2023 revenue?"),    # different quarter
    ("Which facility is TLF-2029-C?", "Which facility is TLF-2030-A?"),               # different identifier
    ("What was Corvane's 2023 revenue?", "What was Nimbus's 2023 revenue?"),          # different company
    ("Which costs were included in 2023?", "Which costs were not included in 2023?"), # negation
    ("Fixes in v2.1.0 for ERR_CONNECTION_RESET?", "Fixes in v2.2.0 for ERR_CONNECTION_RESET?"),  # version
])
def test_guards_block_lookalike_queries_even_with_identical_embeddings(cached, incoming):
    c = make_cache()
    c.store(cached, unit(1, 0, 0), SCOPE, {"answer": "A"})
    assert c.lookup(incoming, unit(1, 0, 0), SCOPE) is None


@pytest.mark.parametrize("cached, incoming", [
    ("Which year had the highest revenue at Corvane?", "Which year had the lowest revenue at Corvane?"),
    ("Which segment had the largest operating income?", "Which segment had the smallest operating income?"),
    ("Did Corvane's operating income increase in 2023?", "Did Corvane's operating income decrease in 2023?"),
    ("How much did Corvane's revenue grow in 2023?", "How much did Corvane's revenue decline in 2023?"),
    ("What was Corvane's operating income in 2023?", "What was Corvane's net income in 2023?"),
    ("What was Corvane's revenue in 2023?", "What was Corvane's profit in 2023?"),
    ("What was Corvane's gross profit in 2023?", "What was Corvane's net profit in 2023?"),
    ("What were Corvane's total assets in 2023?", "What were Corvane's total liabilities in 2023?"),
    ("What was Corvane's operating cash flow in 2023?", "What was Corvane's free cash flow in 2023?"),
    ("What was Corvane's EPS in 2023?", "What was Corvane's diluted EPS in 2023?"),
    ("What was Corvane's operating income in 2023?", "What was Corvane's operating margin in 2023?"),
    ("What was Corvane's revenue in 2023?", "What was Corvane's revenue change in 2023?"),
    ("What was Corvane's revenue in 2023?", "What was Corvane's revenue growth percentage in 2023?"),
    ("What was Corvane's quarterly revenue in 2023?", "What was Corvane's annual revenue in 2023?"),
    ("What was Corvane's 2023 revenue in dollars?", "What was Corvane's 2023 revenue in euros?"),
    ("What was Corvane's net income in 2023?", "What was Corvane's income tax in 2023?"),
    # regression: a sentence-final year ("in 2023.") used to be invisible to the year guard
    ("Tell me Corvane's revenue in 2023.", "Tell me Corvane's revenue in 2024."),
])
def test_financial_guards_block_incompatible_metrics_even_with_identical_embeddings(cached, incoming):
    """Similarity is 1.0 here, so ONLY the guards can prevent the false hit."""
    c = make_cache()
    c.store(cached, unit(1, 0, 0), SCOPE, {"answer": "A"})
    assert c.lookup(incoming, unit(1, 0, 0), SCOPE) is None


@pytest.mark.parametrize("cached, incoming", [
    ("What was Corvane Systems' net income in fiscal 2023?", "Tell me the 2023 net income for Corvane Systems"),
    ("What was Corvane Systems' net income in 2023?", "What were Corvane Systems' net earnings in 2023?"),
    ("What was Corvane's net income in 2023?", "What was Corvane's net profit in 2023?"),
    ("What was Corvane's revenue in 2023?", "How much in sales did Corvane report in 2023?"),
    ("What was Corvane's operating income in 2023?", "What was Corvane's operating profit for 2023?"),
    ("Which year had the highest revenue at Corvane?", "In which year was Corvane's revenue the largest?"),
    ("Did Corvane's revenue increase in 2023?", "Did Corvane's revenue grow in 2023?"),
    ("What was Corvane's EPS in 2023?", "What were Corvane's earnings per share in 2023?"),
])
def test_financial_paraphrases_still_hit(cached, incoming):
    """Synonyms map to one concept, so legitimate paraphrases keep identical guards."""
    c = make_cache()
    c.store(cached, unit(1, 0, 0), SCOPE, {"answer": "A"})
    assert c.lookup(incoming, unit(1, 0.05, 0), SCOPE) is not None


def test_guard_signature_for_paraphrases_matches():
    assert extract_guard_signature("What was Apple's FY2023 revenue?") == \
        extract_guard_signature("How much revenue did Apple generate in FY2023?")
    assert extract_guard_signature("corvane net income 2023", known_entities=["Corvane"])["entities"] == ["corvane"]


def test_different_document_scope_misses():
    c = make_cache()
    c.store("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v1", "corpus-v1", ("docA",)), {"a": 1})
    assert c.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v1", "corpus-v1", ("docB",))) is None
    assert c.lookup("What was revenue in 2023?", unit(1, 0, 0), SCOPE) is None       # unfiltered != filtered


def test_corpus_or_pipeline_update_invalidates():
    c = make_cache()
    c.store("What was revenue in 2023?", unit(1, 0, 0), SCOPE, {"a": 1})
    assert c.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v1", "corpus-v2")) is None
    assert c.lookup("What was revenue in 2023?", unit(1, 0, 0), CacheScope("pipe-v2", "corpus-v1")) is None


def test_expired_entries_are_ignored():
    c = make_cache(ttl_seconds=1)
    c.store("What was revenue in 2023?", unit(1, 0, 0), SCOPE, {"a": 1})
    time.sleep(1.2)
    assert c.lookup("What was revenue in 2023?", unit(1, 0, 0), SCOPE) is None


def test_cache_is_bounded():
    c = make_cache(max_entries=3)
    for i in range(5):
        c.store(f"question number {i} about revenue", unit(1, i, 0), SCOPE, {"i": i})
    assert c.client.zcard(c._index_key(SCOPE)) == 3
    assert c.lookup("question number 0 about revenue", unit(1, 0, 0), SCOPE) is None    # oldest evicted


class _BrokenRedis:
    def __getattr__(self, name):
        def fail(*a, **k):
            raise redis.ConnectionError("redis is down")
        return fail


def test_redis_failure_degrades_to_miss():
    c = RedisSemanticCache(client=_BrokenRedis(), backend_label="broken")
    assert c.lookup("q?", unit(1, 0, 0), SCOPE) is None
    assert c.store("q?", unit(1, 0, 0), SCOPE, {"a": 1}) is False
    assert c.clear() == 0
    assert c.errors == 3


def test_disabled_cache_is_a_noop():
    c = RedisSemanticCache(client=None, backend_label="disabled")
    assert not c.enabled and c.lookup("q?", unit(1), SCOPE) is None and c.store("q?", unit(1), SCOPE, {}) is False


# --------------------------------------------------------------------------- #
# Pipeline cache policy
# --------------------------------------------------------------------------- #
ROW = make_node("Net income | FY2024: 25 | FY2023: 17", chunk_id="acme:p1:table:01:row:04", document_id="acme",
                source_filename="acme.pdf", document_version="v", page_numbers=[1], page_spans=[[1, 0, 37]],
                content_type="table_row", chunk_index=4, visible={"document": "Acme Analytics Corp. (ACME)"})


class _StubIndex:
    def __init__(self):
        self.embed_model = SimpleNamespace(get_query_embedding=lambda q: [1.0, 0.0, 0.0])
        self.corpus = SimpleNamespace(nodes=[ROW], version="corpus-v1")
        self.retrievals = 0

    def retrieve_with_trace(self, bundle, k, document_ids):
        self.retrievals += 1
        return RetrievalTrace([NodeWithScore(node=ROW, score=0.9)], [NodeWithScore(node=ROW, score=0.1)],
                              {"bm25": 1.0, "dense": 1.0, "rrf": 0.1, "rerank": 5.0})


class _StubVerifier:
    def __init__(self, status):
        self.status, self.timings_ms = status, {"citation_validation": 0.1, "nli": 2.0}

    def verify(self, response, retrieved, known_ids=None):
        claim = p5.ClaimVerdict("Acme net income in FY2023 was 17.", [p5.Citation(
            chunk_id=ROW.metadata["chunk_id"], page_number=1, evidence_quote="FY2023: 17")],
            "SUPPORTED" if self.status == "verified" else "UNSUPPORTED", "stub")
        return p5.VerifiedAnswer(self.status, "Acme net income in FY2023 was 17. [1]", [claim], [],
                                 timings_ms=dict(self.timings_ms))


def _pipeline(monkeypatch, status):
    calls = []
    monkeypatch.setattr(p5, "generate_structured_answer",
                        lambda llm, q, r: calls.append(q) or p5.GenerationResult(p5.GroundedResponse(), 10.0))
    pipe = p5.GroundedRAGPipeline(_StubIndex(), _StubVerifier(status), llm=object(), cache=make_cache())
    return pipe, calls


def test_verified_answer_is_cached_and_hit_skips_retrieval_and_llm(monkeypatch):
    pipe, calls = _pipeline(monkeypatch, "verified")
    first = pipe.answer("What was Acme's FY2023 net income?")
    second = pipe.answer("What was Acme's FY2023 net income?")
    assert not first.cache_hit and second.cache_hit
    assert len(calls) == 1 and pipe.index.retrievals == 1
    assert second.answer == first.answer and second.status == "verified"
    assert second.sources[0].node.metadata["chunk_id"] == ROW.metadata["chunk_id"]


@pytest.mark.parametrize("status", ["partial", "rejected", "abstained"])
def test_unverified_answers_are_not_cached(monkeypatch, status):
    pipe, calls = _pipeline(monkeypatch, status)
    pipe.answer("What was Acme's FY2023 net income?")
    again = pipe.answer("What was Acme's FY2023 net income?")
    assert not again.cache_hit and len(calls) == 2


def test_reranking_runs_on_every_cache_miss(monkeypatch):
    pipe, _ = _pipeline(monkeypatch, "partial")
    r = pipe.answer("What was Acme's FY2023 net income?")
    assert "rerank" in r.timings_ms and pipe.index.retrievals == 1


def test_redis_outage_does_not_break_the_pipeline(monkeypatch):
    pipe, calls = _pipeline(monkeypatch, "verified")
    pipe.cache = RedisSemanticCache(client=_BrokenRedis(), backend_label="broken")
    r = pipe.answer("What was Acme's FY2023 net income?")
    assert r.status == "verified" and not r.cache_hit and len(calls) == 1


@pytest.mark.parametrize("qualified", [
    "domestic revenue", "revenue from continuing operations", "adjusted revenue", "budgeted revenue",
    "international services revenue", "cloud revenue", "GAAP net income",
])
def test_reported_total_cannot_answer_qualified_revenue(qualified):
    cache = make_cache()
    cache.store("What was revenue in 2024?", unit(1, 0), SCOPE, {"answer": "total"})
    assert cache.lookup(f"What was {qualified} in 2024?", unit(1, 0), SCOPE) is None


def test_query_embedding_and_retrieval_share_the_inference_limit():
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Barrier, Lock

    active = peak = 0
    lock = Lock()
    start = Barrier(4)

    @contextmanager
    def observe():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.02)
            yield
        finally:
            with lock:
                active -= 1

    class Index(_StubIndex):
        def retrieve_with_trace(self, *args):
            with observe():
                return super().retrieve_with_trace(*args)

    def embed(question):
        with observe():
            return [1.0, 0.0]

    index = Index()
    index.embed_model.get_query_embedding = embed
    pipeline = p5.GroundedRAGPipeline(index, _StubVerifier("verified"), max_concurrent_inference=1)

    def run(i):
        start.wait(timeout=5)
        return pipeline.answer(str(i))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(4)))
    assert peak == 1
    assert all(r.status == "retrieval_only" for r in results)
    assert max(r.timings_ms["embedding_queue"] for r in results) >= 10
