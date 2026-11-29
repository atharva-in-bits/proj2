"""Integration tests with the REAL local models and an in-memory (or on-disk) Qdrant.

Only the LLM is replaced by a deterministic stand-in (no credentials needed); everything else --
PyMuPDF parsing, BGE embeddings, Qdrant via LlamaIndex, BM25, RRF, bge-reranker, DeBERTa NLI,
the semantic cache (FakeRedis) -- is the production code path.
"""
from __future__ import annotations

import json
import re
import shutil

import pytest
from llama_index.core.schema import NodeRelationship

import make_financial_pdf as fx

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def corpus_pdfs(financial_pdf, tmp_path_factory):
    second = tmp_path_factory.mktemp("pdf2") / "zenith_works_ZNTH_10k.pdf"
    shutil.copy(financial_pdf, second)            # same layout, different document id (for filter tests)
    return [financial_pdf, second]


@pytest.fixture(scope="module")
def index(corpus_pdfs):
    from phase4_rerank_cache import RerankedHybridIndex
    idx = RerankedHybridIndex()
    idx.build_from_pdfs(corpus_pdfs)
    return idx


class QuotingLLM:
    """Stand-in generator: cites the chunk whose Text contains `needle` and quotes `quote` verbatim."""
    model = "quoting-stub"

    def __init__(self, needle: str, claim: str, quote: str):
        self.needle, self.claim, self.quote = needle, claim, quote

    def complete(self, system: str, user: str) -> str:
        for block in user.split("### chunk_id: ")[1:]:
            header, _, rest = block.partition("\n")
            if self.needle in rest:
                cid = header.split(" | ")[0].strip()
                page = int(re.search(r"pages: \[(\d+)", header).group(1))
                return json.dumps({"claims": [{"text": self.claim, "citations": [
                    {"chunk_id": cid, "page_number": page, "evidence_quote": self.quote}]}],
                    "insufficient_evidence": False})
        return json.dumps({"claims": [], "insufficient_evidence": True})


def test_metadata_and_relationships_survive_qdrant_roundtrip(index):
    from rag_core import chunk_id
    original = {chunk_id(n): n for n in index.corpus.nodes}
    hits = index.dense.search("Operating income FY2024", k=5)
    assert hits
    for h in hits:
        src = original[chunk_id(h.node)]
        assert h.node.metadata == src.metadata
        assert h.node.text == src.text
        assert set(h.node.relationships) == set(src.relationships)
    row = next(h.node for h in hits if h.node.metadata["content_type"] == "table_row")
    assert row.relationships[NodeRelationship.PARENT].node_id == index.corpus.parent_of(row).node_id


def test_embeddings_are_384d_normalized_and_cosine(index):
    import numpy as np
    from qdrant_client.models import Distance
    info = index.dense.client.get_collection(index.dense.collection)
    assert info.config.params.vectors.size == 384 and info.config.params.vectors.distance == Distance.COSINE
    v = np.asarray(index.embed_model.get_text_embedding("Operating income was 25."))
    assert v.shape == (384,) and np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)


def test_exact_identifier_found_by_bm25_and_paraphrase_by_dense(index):
    from rag_core import embed_text
    bm25 = index.bm25.retrieve("ERR_CONNECTION_RESET")
    assert "ERR_CONNECTION_RESET" in bm25[0].node.text
    dense = index.dense.search("What happens when the gateway throttles clients with too many requests?", k=3)
    assert any("HTTP-429" in embed_text(h.node) for h in dense)


def test_document_filter_applies_to_both_retrievers(index):
    from rag_core import doc_id
    hybrid = index.hybrid_retriever(["zenith_works_ZNTH_10k"])
    out = hybrid.retrieve("Operating income FY2024")
    assert out and {doc_id(n.node) for n in out} == {"zenith_works_ZNTH_10k"}
    assert {doc_id(n.node) for n in hybrid.candidate_lists["dense"]} == {"zenith_works_ZNTH_10k"}
    assert {doc_id(n.node) for n in hybrid.candidate_lists["bm25"]} == {"zenith_works_ZNTH_10k"}


def test_reranker_gets_at_most_20_unique_candidates_and_returns_4(index):
    # Scoped to one document: the fixture corpus holds two identical copies, so unscoped every
    # row exists twice and the reranker's preference for prose (KNOWN_LIMITATIONS.md) pushes the
    # duplicate rows below rank 4.
    trace = index.retrieve_with_trace("What was Acme's operating income in FY2024?",
                                      document_ids=["acme_analytics_ACME_10k"])
    ids = [n.node.node_id for n in trace.candidates]
    assert len(ids) <= 20 and len(ids) == len(set(ids))
    assert len(trace.final) == min(4, len(ids))
    assert {"bm25", "dense", "rrf", "rerank"} <= trace.timings_ms.keys() and trace.timings_ms["rerank"] > 0
    assert any("Operating income" in n.node.text for n in trace.final)


def _pipeline(index, llm):
    import fakeredis

    from phase4_rerank_cache import RedisSemanticCache
    from phase5_grounded_citations import FaithfulnessVerifier, GroundedRAGPipeline, known_entities
    cache = RedisSemanticCache(embedder=index.embed_model, client=fakeredis.FakeRedis(decode_responses=True),
                               backend_label="fakeredis", known_entities=known_entities(index.corpus.nodes))
    return GroundedRAGPipeline(index, FaithfulnessVerifier(), llm, cache)


def test_smoke_pdf_to_verified_answer_with_real_models(index):
    """PDF -> nodes -> Qdrant/BM25 -> RRF -> rerank -> structured claim -> citation check -> real NLI -> cache."""
    llm = QuotingLLM("Operating income", "Acme Analytics' operating income in FY2024 was 25 million.",
                     "FY2024: 25")
    pipe = _pipeline(index, llm)
    q = "What was Acme Analytics' operating income in FY2024?"
    res = pipe.answer(q, document_ids=["acme_analytics_ACME_10k"])
    assert res.status == "verified", [(c.status, c.reason) for c in res.claims]
    assert res.claims[0].entailment is not None and res.claims[0].entailment >= 0.5
    assert res.answer == "Acme Analytics' operating income in FY2024 was 25 million. [1]"
    ref = res.references[0]
    assert ref["page_number"] == 1 and ref["chunk_id"].startswith("acme_analytics_ACME_10k:p1:table:01:row")
    for stage in ("query_embedding", "cache_lookup", "bm25", "dense", "rrf", "rerank", "generation",
                  "citation_validation", "nli", "cache_store", "total"):
        assert stage in res.timings_ms

    again = pipe.answer("How much operating income did Acme Analytics report in FY2024?",
                        document_ids=["acme_analytics_ACME_10k"])
    other_year = pipe.answer("What was Acme Analytics' operating income in FY2023?",
                             document_ids=["acme_analytics_ACME_10k"])
    assert other_year.cache_hit is False
    # A paraphrase is a hit only if it clears the 0.94 threshold -- record the real similarity either way.
    print("paraphrase cache hit:", again.cache_hit, again.cache_similarity)


def test_real_nli_rejects_wrong_value_and_unsupported_claim(index):
    wrong = _pipeline(index, QuotingLLM("Operating income", "Acme Analytics' operating income in FY2024 was 17 "
                                        "million.", "FY2024: 25"))
    acme = ["acme_analytics_ACME_10k"]
    res = wrong.answer("What was Acme Analytics' operating income in FY2024?", document_ids=acme, use_cache=False)
    assert res.status == "rejected" and res.claims[0].status == "NUMERIC_MISMATCH"

    unsupported = _pipeline(index, QuotingLLM("dividend", "Acme Analytics doubled its dividend in fiscal 2024.",
                                              "The board approved a new dividend policy."))
    res = unsupported.answer("What did Acme's board decide about dividends?", document_ids=acme, use_cache=False)
    assert res.claims and res.claims[0].status in ("UNSUPPORTED", "NUMERIC_MISMATCH")
    assert res.status == "rejected" and "doubled" not in res.answer


def test_persistent_qdrant_reloads_without_reembedding(corpus_pdfs, tmp_path, monkeypatch):
    from phase5_grounded_citations import build_index
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("LARP_STORAGE_DIR", str(tmp_path / "storage"))
    first = build_index(corpus_pdfs)
    ids = sorted(n.metadata["chunk_id"] for n in first.corpus.nodes)
    first.dense.client.close()
    second = build_index(corpus_pdfs)
    assert second.corpus.documents == []                       # reloaded, not re-parsed
    assert sorted(n.metadata["chunk_id"] for n in second.corpus.nodes) == ids
    assert second.corpus.version == first.corpus.version
    assert second.search("Operating income FY2024")            # BM25 + dense work after reload
    second.dense.client.close()


# --------------------------------------------------------------------------- #
# Semantic cache with the REAL query embedder (BGE): guards vs similarity alone
# --------------------------------------------------------------------------- #
INCOMPATIBLE_ABOVE_THRESHOLD = [
    ("What was Corvane Systems operating income in 2023?", "What was Corvane Systems net income in 2023?"),
    ("What was Corvane Systems revenue in 2023?", "What was Corvane Systems profit in 2023?"),
    ("What was Corvane Systems gross profit in 2023?", "What was Corvane Systems net profit in 2023?"),
]


@pytest.mark.parametrize("cached, incoming", INCOMPATIBLE_ABOVE_THRESHOLD)
def test_bge_similarity_alone_cannot_separate_incompatible_queries(index, cached, incoming):
    """These pairs score ABOVE the cache threshold with BGE (0.95-0.98, measured 2026-11-29), so
    a similarity-only cache would serve one metric's answer for the other. The guards refuse."""
    import fakeredis
    import numpy as np

    from phase4_rerank_cache import DEFAULT_CACHE_THRESHOLD, CacheScope, RedisSemanticCache
    embed = lambda q: np.asarray(index.embed_model.get_query_embedding(q), dtype=np.float32)
    sim = float(embed(cached) @ embed(incoming))
    assert sim >= DEFAULT_CACHE_THRESHOLD, f"premise of the test changed: similarity {sim:.3f}"
    cache = RedisSemanticCache(client=fakeredis.FakeRedis(decode_responses=True), backend_label="fake")
    scope = CacheScope("p", "c")
    cache.store(cached, embed(cached), scope, {"answer": "cached"})
    assert cache.lookup(incoming, embed(incoming), scope) is None


@pytest.mark.parametrize("cached, incoming", [
    ("What was Corvane Systems net income in fiscal 2023?", "What were Corvane Systems net earnings in fiscal 2023?"),
    ("What was Corvane Systems net income in fiscal 2023?", "Tell me the 2023 net income for Corvane Systems"),
    ("What was the highest revenue Corvane Systems reported?", "What was the largest revenue Corvane Systems reported?"),
])
def test_bge_paraphrases_still_hit_with_guards(index, cached, incoming):
    import fakeredis
    import numpy as np

    from phase4_rerank_cache import CacheScope, RedisSemanticCache
    embed = lambda q: np.asarray(index.embed_model.get_query_embedding(q), dtype=np.float32)
    cache = RedisSemanticCache(client=fakeredis.FakeRedis(decode_responses=True), backend_label="fake")
    scope = CacheScope("p", "c")
    cache.store(cached, embed(cached), scope, {"answer": "cached"})
    assert cache.lookup(incoming, embed(incoming), scope) is not None
