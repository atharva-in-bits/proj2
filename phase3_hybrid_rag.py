"""
Phase 3: Document-labelled hybrid retrieval (BM25 + dense vectors via RRF).

Prefixes each structured chunk with its document's running header so cross-company
tables retain entity context, then fuses sparse BM25 and dense Qdrant rankings
with Reciprocal Rank Fusion (RRF).

Run:
  python phase3_hybrid_rag.py --retrieval-only
  python phase3_hybrid_rag.py --ask "What was Corvane's net income in 2023?" --show-chunks
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pymupdf
from rank_bm25 import BM25Okapi

from phase1_naive_rag import (
    EMBED_MODEL, EVAL_SETS, ROOT, TOP_K,
    Chunk, NaiveVectorIndex, add_common_args, build_llm_client, evaluate, print_report,
    run_ask, save_results,
)
from phase2_structured_rag import structured_chunks

CANDIDATES = 20
RRF_K = 60  # Standard RRF smoothing constant.


def document_label(pdf_path: Path) -> str:
    """Extract the top running header from the PDF to identify the filing entity."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[min(1, len(doc) - 1)]
        header = page.get_text("text", clip=pymupdf.Rect(0, 0, page.rect.width, 50))
    return " ".join(header.split())


def labelled_corpus_chunks(pdf_paths: list[Path]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in pdf_paths:
        label = document_label(path)
        for c in structured_chunks(path, start_id=len(chunks)):
            c.text = f"[{label}] {c.text}"
            chunks.append(c)
    return chunks


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving formatted numbers (e.g. '45,103', '1.75')."""
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())


class HybridIndex:
    def __init__(self) -> None:
        self.dense = NaiveVectorIndex()
        self.bm25: BM25Okapi | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> float:
        t0 = time.perf_counter()
        self.dense.build(chunks)
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        return (time.perf_counter() - t0) * 1000

    def keyword_search(self, question: str, n: int) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(question))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [self.chunks[i] for i in best if scores[i] > 0]

    def search(self, question: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        dense_hits = [c for c, _ in self.dense.search(question, CANDIDATES)]
        keyword_hits = self.keyword_search(question, CANDIDATES)

        # Fuse rankings via Reciprocal Rank Fusion: score(d) = sum(1 / (k + rank)).
        fused: dict[int, float] = {}
        by_id: dict[int, Chunk] = {}
        for hits in (dense_hits, keyword_hits):
            for rank, c in enumerate(hits, start=1):
                fused[c.chunk_id] = fused.get(c.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
                by_id[c.chunk_id] = c
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(by_id[i], fused[i]) for i in top]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: hybrid BM25 + dense with RRF")
    add_common_args(parser)
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    print(f"[1/3] Structured parsing + company labels for {len(pdfs)} document(s) ...")
    chunks = labelled_corpus_chunks(pdfs)

    print(f"[2/3] Building dense + BM25 indexes over {len(chunks)} chunks ...")
    index = HybridIndex()
    build_ms = index.build(chunks)

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"retrieval+LLM ({llm.model})" if llm else "retrieval-only"

    if args.ask:
        run_ask(index, llm, args.ask, args.show_chunks)
        return

    print(f"[3/3] Evaluating against {eval_path.name} ({mode}) ...")
    report = evaluate(index, llm, args.repeats, eval_path, args.llm_delay)
    config = {"eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(chunks),
              "index_build_ms": build_ms, "mode": mode,
              "chunking": "structured + company label", "retrieval": "hybrid BM25+dense (RRF)",
              "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None}
    print_report(report, config, title="PHASE 3 -- HYBRID SEARCH (BM25 + DENSE, RRF)")
    print(f"\nSaved -> {save_results('phase3_hybrid', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
