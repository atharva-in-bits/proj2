"""
Phase 3: Hybrid retrieval -- BM25 (rank_bm25) + dense (Qdrant) fused with Reciprocal Rank Fusion.

Both retrievers are LlamaIndex `BaseRetriever`s over the SAME Phase 2 nodes and honour the
same document filter. RRF combines their RANKS, never their raw scores (BM25 scores are
unbounded, cosine scores are in [-1, 1]; comparing them directly would be meaningless).

Run:
  python phase3_hybrid_rag.py --retrieval-only
  python phase3_hybrid_rag.py --ask "Which company has facility TLF-2030-A?" --show-chunks
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Iterable, Sequence

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from rank_bm25 import BM25Okapi

from phase1_naive_rag import (
    EVAL_SETS, ROOT, TOP_K, add_common_args, build_llm_client, evaluate, print_report, run_ask,
    run_metadata, save_results,
)
from phase2_structured_rag import StructuredIndex
from rag_core import EMBED_MODEL, doc_id, embed_text

CANDIDATES = 20   # retrieved independently from EACH retriever, and kept after fusion
RRF_K = 60        # standard RRF smoothing constant (Cormack et al., 2009)

_SPAN_RE = re.compile(r"[a-z0-9]+(?:[-_./,][a-z0-9]+)*%?")
_PART_RE = re.compile(r"[a-z0-9]+")
_FORMATTED_NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer that keeps technical and financial identifiers intact.

    'TLF-2029-C'           -> ['tlf-2029-c', 'tlf', '2029', 'c']   whole id + its parts
    'ERR_CONNECTION_RESET' -> ['err_connection_reset', 'err', 'connection', 'reset']
    'v2.1.0'               -> ['v2.1.0', 'v2', '1', '0']
    '45,103' / '14.1%'     -> ['45,103'] / ['14.1%', '14.1']        numbers are never split
    "Corvane's"            -> ['corvane']                            possessive removed
    The whole id lets an exact query match exactly; the parts keep partial queries working.
    """
    text = re.sub(r"['’]s\b", "", text.lower())
    tokens: list[str] = []
    for m in _SPAN_RE.finditer(text):
        tok = m.group(0)
        tokens.append(tok)
        if tok.endswith("%"):
            tokens.append(tok[:-1])
        elif not _FORMATTED_NUMBER.fullmatch(tok):
            parts = _PART_RE.findall(tok)
            if len(parts) > 1:
                tokens += parts
    return tokens


class BM25Retriever(BaseRetriever):
    """Sparse keyword retriever (Okapi BM25) as a LlamaIndex retriever.

    Indexes exactly what the embedder sees (`embed_text`: document/section/table header + text),
    so both retrievers search the same content.
    """

    def __init__(self, nodes: Sequence[BaseNode], top_k: int = CANDIDATES,
                 document_ids: Iterable[str] | None = None, _bm25: BM25Okapi | None = None) -> None:
        super().__init__()
        self.nodes = list(nodes)
        self.top_k = top_k
        self.document_ids = set(document_ids or [])
        self.bm25 = _bm25 if _bm25 is not None else (
            BM25Okapi([tokenize(embed_text(n)) for n in self.nodes]) if self.nodes else None)

    def with_filter(self, document_ids: Iterable[str] | None, top_k: int | None = None) -> "BM25Retriever":
        """Cheap per-request view sharing the same BM25 statistics (thread-safe: no shared mutation)."""
        return BM25Retriever(self.nodes, top_k or self.top_k, document_ids, _bm25=self.bm25)

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_tokens = tokenize(query_bundle.query_str)
        if self.bm25 is None or not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        allowed = [i for i in range(len(self.nodes))
                   if scores[i] > 0 and (not self.document_ids or doc_id(self.nodes[i]) in self.document_ids)]
        best = sorted(allowed, key=lambda i: (-scores[i], self.nodes[i].node_id))[:self.top_k]
        return [NodeWithScore(node=self.nodes[i], score=float(scores[i])) for i in best]


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[NodeWithScore]], k: int = RRF_K,
                           top_n: int = CANDIDATES) -> list[NodeWithScore]:
    """RRF(d) = sum over lists of 1 / (k + rank_i(d)), ranks are 1-based.

    Nodes are de-duplicated by their stable id, so a chunk found by both retrievers is
    fused into one candidate with a higher score instead of appearing twice. Ties are
    broken by node id so results are deterministic.
    """
    fused: dict[str, float] = {}
    by_id: dict[str, BaseNode] = {}
    for hits in ranked_lists:
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            nid = hit.node.node_id
            if nid in seen:            # one list may not vote twice for the same node
                continue
            seen.add(nid)
            fused[nid] = fused.get(nid, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(nid, hit.node)
    order = sorted(fused, key=lambda nid: (-fused[nid], nid))[:top_n]
    return [NodeWithScore(node=by_id[nid], score=fused[nid]) for nid in order]


class HybridRRFRetriever(BaseRetriever):
    """Runs sparse and dense retrieval for one request and fuses them with RRF.

    Built per request (cheap), so per-request filters and timings are never shared
    between concurrent requests.
    """

    def __init__(self, sparse: BaseRetriever, dense: BaseRetriever, top_n: int = CANDIDATES,
                 rrf_k: int = RRF_K) -> None:
        super().__init__()
        self.sparse, self.dense = sparse, dense
        self.top_n, self.rrf_k = top_n, rrf_k
        self.timings_ms: dict[str, float] = {}
        self.candidate_lists: dict[str, list[NodeWithScore]] = {}

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        t = time.perf_counter()
        sparse_hits = self.sparse.retrieve(query_bundle)
        self.timings_ms["bm25"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        dense_hits = self.dense.retrieve(query_bundle)     # reuses query_bundle.embedding if set
        self.timings_ms["dense"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        fused = reciprocal_rank_fusion([sparse_hits, dense_hits], k=self.rrf_k, top_n=self.top_n)
        self.timings_ms["rrf"] = (time.perf_counter() - t) * 1000
        self.candidate_lists = {"bm25": sparse_hits, "dense": dense_hits}
        return fused


class HybridIndex(StructuredIndex):
    """Phase 3 index: Phase 2 nodes, searched by BM25 + dense, fused with RRF."""

    def build_from_pdfs(self, pdf_paths: Sequence[Path]) -> float:
        t0 = time.perf_counter()
        super().build_from_pdfs(pdf_paths)
        self.bm25 = BM25Retriever(self.corpus.nodes)
        return (time.perf_counter() - t0) * 1000

    def attach_corpus(self, corpus) -> None:
        """Reuse an already-built corpus (e.g. loaded from a persistent store)."""
        self.corpus = corpus
        self.bm25 = BM25Retriever(corpus.nodes)

    def hybrid_retriever(self, document_ids: Iterable[str] | None = None,
                         candidates: int = CANDIDATES) -> HybridRRFRetriever:
        return HybridRRFRetriever(self.bm25.with_filter(document_ids, candidates),
                                  self.dense.retriever(candidates, document_ids), top_n=candidates)

    def search(self, question: str | QueryBundle, k: int = TOP_K, document_ids=None) -> list[NodeWithScore]:
        return self.hybrid_retriever(document_ids).retrieve(question)[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: hybrid BM25 + dense with RRF")
    add_common_args(parser)
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    print(f"[1/3] Structure-aware ingestion of {len(pdfs)} document(s) ...")
    index = HybridIndex()
    build_ms = index.build_from_pdfs(pdfs)
    print(f"[2/3] Dense (Qdrant) + BM25 indexes over {len(index.corpus.nodes)} nodes ({build_ms:.0f} ms)")

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"retrieval+LLM ({llm.model})" if llm else "retrieval-only"
    if args.ask:
        run_ask(index, llm, args.ask, args.show_chunks)
        return

    print(f"[3/3] Evaluating against {eval_path.name} ({mode}) ...")
    report = evaluate(index, llm, args.repeats, eval_path, args.llm_delay)
    config = {"eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(index.corpus.nodes),
              "index_build_ms": build_ms, "mode": mode, "chunking": "structured (Phase 2)",
              "retrieval": f"hybrid BM25+dense, {CANDIDATES} each, RRF k={RRF_K}",
              "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None,
              "corpus_version": index.corpus.version, **run_metadata()}
    print_report(report, config, title="PHASE 3 -- HYBRID SEARCH (BM25 + DENSE, RRF)")
    print(f"\nSaved -> {save_results('phase3_hybrid', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
