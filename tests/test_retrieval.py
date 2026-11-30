"""BM25 tokenization, RRF mathematics, hybrid fusion and cross-encoder reranking (controlled inputs)."""
from __future__ import annotations

import pytest
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle

from phase3_hybrid_rag import BM25Retriever, HybridRRFRetriever, reciprocal_rank_fusion, tokenize
from phase4_rerank_cache import CrossEncoderReranker
from rag_core import make_node


def node(cid: str, text: str = "", doc: str = "docA"):
    return make_node(text or cid, chunk_id=cid, document_id=doc, source_filename=f"{doc}.pdf", document_version="v",
                     page_numbers=[1], page_spans=[[1, 0, len(text or cid)]], content_type="text", chunk_index=0,
                     visible={"document": doc})


def ranked(*nodes):
    return [NodeWithScore(node=n, score=1.0) for n in nodes]


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, expected", [
    ("AAPL", ["aapl"]),
    ("FY2023", ["fy2023"]),
    ("ERR_CONNECTION_RESET", ["err_connection_reset", "err", "connection", "reset"]),
    ("HTTP-429", ["http-429", "http", "429"]),
    ("ISO-27001", ["iso-27001", "iso", "27001"]),
    ("10-K", ["10-k", "10", "k"]),
    ("v2.1.0", ["v2.1.0", "v2", "1", "0"]),
    ("14.1%", ["14.1%", "14.1"]),
    ("45,103", ["45,103"]),
    ("Corvane's", ["corvane"]),
])
def test_tokenizer_keeps_identifiers(text, expected):
    assert tokenize(text) == expected


# --------------------------------------------------------------------------- #
# RRF
# --------------------------------------------------------------------------- #
def test_rrf_matches_hand_calculation():
    a, b, c = node("a"), node("b"), node("c")
    fused = reciprocal_rank_fusion([ranked(a, b, c), ranked(c, a)], k=60)
    scores = {n.node.metadata["chunk_id"]: n.score for n in fused}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)     # rank 1 in list 1, rank 2 in list 2
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert [n.node.metadata["chunk_id"] for n in fused] == ["a", "c", "b"]


def test_rrf_fuses_duplicates_and_ignores_raw_scores():
    a, b = node("a"), node("b")
    sparse = [NodeWithScore(node=a, score=48.7), NodeWithScore(node=b, score=3.1)]   # BM25-scale scores
    dense = [NodeWithScore(node=b, score=0.91), NodeWithScore(node=a, score=0.90)]   # cosine-scale scores
    fused = reciprocal_rank_fusion([sparse, dense])
    assert len(fused) == 2
    assert fused[0].score == pytest.approx(fused[1].score)    # symmetric ranks -> equal, raw scores ignored


def test_rrf_list_cannot_vote_twice_for_one_node():
    a = node("a")
    fused = reciprocal_rank_fusion([ranked(a, a)])
    assert len(fused) == 1 and fused[0].score == pytest.approx(1 / 61)


def test_rrf_empty_and_top_n():
    assert reciprocal_rank_fusion([[], []]) == []
    many = [node(f"n{i:02d}") for i in range(30)]
    assert len(reciprocal_rank_fusion([ranked(*many)], top_n=20)) == 20


# --------------------------------------------------------------------------- #
# BM25 retriever
# --------------------------------------------------------------------------- #
def _corpus():
    return [node("x1", "Facility TLF-2029-C bears interest at SOFR plus 1.40%.", "docA"),
            node("x2", "Facility TLF-2030-A matures September 30, 2030.", "docB"),
            node("x3", "Gross margin expanded to 47.2% in fiscal 2024.", "docA")]


def test_bm25_exact_identifier_match_ranks_first():
    hits = BM25Retriever(_corpus()).retrieve("Which facility is TLF-2030-A?")
    assert hits[0].node.metadata["chunk_id"] == "x2"


def test_bm25_document_filter_and_empty_query():
    bm25 = BM25Retriever(_corpus())
    hits = bm25.with_filter(["docA"]).retrieve("facility TLF-2030-A")
    assert hits and all(h.node.metadata["document_id"] == "docA" for h in hits)
    assert bm25.retrieve("???") == []
    assert BM25Retriever([]).retrieve("anything") == []


class _ListRetriever(BaseRetriever):
    def __init__(self, hits):
        super().__init__()
        self.hits = hits

    def _retrieve(self, query_bundle):
        return self.hits


def test_hybrid_retriever_returns_at_most_20_unique():
    nodes = [node(f"n{i:02d}") for i in range(30)]
    hybrid = HybridRRFRetriever(_ListRetriever(ranked(*nodes[:20])), _ListRetriever(ranked(*nodes[10:30])))
    out = hybrid.retrieve("q")
    ids = [n.node.node_id for n in out]
    assert len(out) == 20 and len(set(ids)) == 20
    assert {"bm25", "dense", "rrf"} <= hybrid.timings_ms.keys()


# --------------------------------------------------------------------------- #
# Cross-encoder reranker (mocked scores)
# --------------------------------------------------------------------------- #
class _FakeCrossEncoder:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        self.calls.append(pairs)
        return [float(p.split("score=")[1].split()[0]) for _, p in pairs]


def test_reranker_reduces_20_to_4_by_score_in_one_batch():
    fake = _FakeCrossEncoder()
    cands = ranked(*[node(f"c{i:02d}", f"passage score={(i * 7) % 20}") for i in range(20)])
    out = CrossEncoderReranker(model=fake, top_n=4).postprocess_nodes(cands, query_bundle=QueryBundle("q"))
    assert [n.score for n in out] == [19.0, 18.0, 17.0, 16.0]
    assert len(fake.calls) == 1 and len(fake.calls[0]) == 20           # one batched call
    assert fake.calls[0][0][0] == "q"


def test_reranker_preserves_nodes_and_metadata():
    cands = ranked(*[node(f"c{i}", f"p score={i}") for i in range(5)])
    out = CrossEncoderReranker(model=_FakeCrossEncoder(), top_n=4).postprocess_nodes(cands, query_bundle=QueryBundle("q"))
    originals = {c.node.node_id: c.node for c in cands}
    for n in out:
        assert n.node is originals[n.node.node_id]
        assert n.node.metadata["document_id"] == "docA"


def test_reranker_handles_fewer_than_four_and_empty():
    r = CrossEncoderReranker(model=_FakeCrossEncoder(), top_n=4)
    assert len(r.postprocess_nodes(ranked(node("a", "x score=1"), node("b", "y score=2")),
                                   query_bundle=QueryBundle("q"))) == 2
    assert r.postprocess_nodes([], query_bundle=QueryBundle("q")) == []


def test_disabled_reranking_preserves_fusion_order_and_skips_loading(monkeypatch):
    from types import SimpleNamespace
    import phase4_rerank_cache as phase4

    def unexpected_load(*args):
        raise AssertionError("disabled reranking attempted to load the cross-encoder")

    monkeypatch.setattr(phase4, "load_cross_encoder", unexpected_load)
    idx = phase4.RerankedHybridIndex(dense=SimpleNamespace(), rerank_enabled=False)
    hits = ranked(node("first"), node("second"), node("third"))
    idx.hybrid_retriever = lambda documents, count: SimpleNamespace(retrieve=lambda q: hits, timings_ms={"rrf": 1})
    trace = idx.retrieve_with_trace("question", k=2)
    assert trace.candidates == hits and trace.final == hits[:2]
    assert trace.timings_ms == {"rrf": 1, "rerank": 0.0}
