"""
Phase 2: Structure-aware PDF ingestion.

Replaces fixed-size slicing with layout-aware chunks: each table row is emitted as
a self-contained unit carrying its table title, section hierarchy, and column headers,
and each prose block is prefixed with its active section heading.

Run:
  python phase2_structured_rag.py
  python phase2_structured_rag.py --eval v1
  python phase2_structured_rag.py --dump-chunks
  python phase2_structured_rag.py --ask "..." --show-chunks
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pymupdf

from phase1_naive_rag import (
    EMBED_MODEL, EVAL_SETS, ROOT, TOP_K,
    Chunk, NaiveVectorIndex, add_common_args, build_llm_client, evaluate, print_report,
    results_path, run_ask, save_results,
)

HEADER_FOOTER_BAND = 50     # Top/bottom page margin (pt) treated as running header/footer.
HEADING_MIN_SIZE = 10       # Bold blocks >= this font size (pt) open a top-level section.
MAX_PROSE_CHARS = 900


def squash(text: str) -> str:
    """Collapse PDF line wraps and repeated whitespace into single spaces."""
    return " ".join(text.split())


def cell_text(page: pymupdf.Page, rect) -> str:
    """Extract cell text by clipping to its bbox; `find_tables().extract()` introduces wrap artifacts."""
    return squash(page.get_text("text", clip=pymupdf.Rect(rect))) if rect else ""


def block_spans(block: dict) -> list[dict]:
    return [s for line in block.get("lines", []) for s in line["spans"] if s["text"].strip()]


def is_bold(span: dict) -> bool:
    return "Bold" in span["font"] or bool(span["flags"] & 16)


def table_title(page: pymupdf.Page, table_bbox: pymupdf.Rect) -> str:
    """Return the nearest bold text block positioned immediately above the table."""
    best, best_gap = "", 1e9
    for b in page.get_text("dict")["blocks"]:
        spans = block_spans(b)
        if not spans or not all(is_bold(s) for s in spans):
            continue
        gap = table_bbox.y0 - b["bbox"][3]
        if 0 <= gap < best_gap:
            best, best_gap = squash(" ".join(s["text"] for s in spans)), gap
    return best


def table_chunks(page: pymupdf.Page, page_no: int, table, start_id: int, doc_id: str) -> list[Chunk]:
    rows = [[cell_text(page, c) for c in r.cells] for r in table.rows]
    title = table_title(page, pymupdf.Rect(table.bbox))

    # Leading rows with an empty first column define multi-line column headers.
    n_header = 0
    while n_header < len(rows) and not rows[n_header][0]:
        n_header += 1
    super_header = " ".join(v for r in rows[:n_header - 1] for v in r if v)
    columns = [f"{super_header} {v}".strip() for v in rows[n_header - 1][1:]]

    chunks: list[Chunk] = []
    section = subsection = ""
    for row in rows[n_header:]:
        label, values = row[0], row[1:]
        if not any(values):
            name = label.rstrip(":")
            if name.isupper():
                section, subsection = name, ""
            else:
                subsection = name
            continue
        path = " > ".join(p for p in (section, subsection, label) if p)
        cells = " | ".join(f"{col}: {val}" for col, val in zip(columns, values))
        text = f"{title} | {path} | {cells}"
        chunks.append(Chunk(start_id + len(chunks), text, [page_no], 0, doc_id))
        if label.lower().startswith("total"):
            # Total rows close the active accounting subsection.
            subsection = ""
    return chunks


def split_long(text: str, limit: int = MAX_PROSE_CHARS) -> list[str]:
    """Split oversized paragraphs at sentence boundaries."""
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and len(current) + len(sentence) + 1 > limit:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    return parts + [current] if current else parts


def prose_chunks(page: pymupdf.Page, page_no: int, table_rects: list[pymupdf.Rect],
                 start_id: int, heading_state: dict, doc_id: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    height = page.rect.height
    for b in page.get_text("dict")["blocks"]:
        spans = block_spans(b)
        if not spans:
            continue
        rect = pymupdf.Rect(b["bbox"])
        if rect.y1 < HEADER_FOOTER_BAND or rect.y0 > height - HEADER_FOOTER_BAND:
            continue
        if any(rect.intersects(t) for t in table_rects):
            continue
        text = squash(" ".join(s["text"] for s in spans))
        if all(is_bold(s) for s in spans):
            if max(s["size"] for s in spans) >= HEADING_MIN_SIZE:
                heading_state["section"], heading_state["sub"] = text, ""
            else:
                heading_state["sub"] = text
            continue
        prefix = " > ".join(h for h in (heading_state["section"], heading_state["sub"]) if h)
        for piece in split_long(text):
            body = f"[{prefix}] {piece}" if prefix else piece
            chunks.append(Chunk(start_id + len(chunks), body, [page_no], 0, doc_id))
    return chunks


def structured_chunks(pdf_path: Path, start_id: int = 0) -> list[Chunk]:
    chunks: list[Chunk] = []
    doc_id = pdf_path.stem
    heading_state = {"section": "", "sub": ""}  # Persist active headings across page breaks.
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            tables = page.find_tables().tables
            for t in tables:
                chunks += table_chunks(page, page_no, t, start_id + len(chunks), doc_id)
            chunks += prose_chunks(page, page_no, [pymupdf.Rect(t.bbox) for t in tables],
                                   start_id + len(chunks), heading_state, doc_id)
    return chunks


def structured_corpus_chunks(pdf_paths: list[Path]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in pdf_paths:
        chunks += structured_chunks(path, start_id=len(chunks))
    return chunks


DELTA_KEYS = ["fact_recall@k", "answer_accuracy", "distractor_hits", "false_refusals",
              "retrieval_p50_ms", "retrieval_p95_ms", "llm_p50_ms", "llm_p95_ms"]


def print_delta(report: dict, config: dict, baseline_path: Path) -> None:
    if not baseline_path.exists():
        print(f"(no baseline at {baseline_path.relative_to(ROOT)} -- run phase1_naive_rag.py "
              f"--eval {config['eval']} first)")
        return
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base, cur = baseline["summary"], report["summary"]
    base_model = baseline["config"].get("llm_model")
    print(f"\nDELTA vs PHASE 1   [eval {config['eval']}]   "
          f"(answer model: phase1={base_model}  phase2={config['llm_model']})")
    if base_model and config["llm_model"] and base_model != config["llm_model"]:
        print("  !! Different answer models -- answer deltas are NOT a fair comparison.")
    print(f"  {'metric':<26}{'phase1':>10}{'phase2':>10}{'delta':>10}")
    for k in DELTA_KEYS:
        if isinstance(base.get(k), (int, float)) and isinstance(cur.get(k), (int, float)):
            print(f"  {k:<26}{base[k]:>10.3f}{cur[k]:>10.3f}{cur[k] - base[k]:>+10.3f}")
    b_ms, c_ms = baseline["config"]["index_build_ms"], config["index_build_ms"]
    print(f"  {'index_build_ms':<26}{b_ms:>10.0f}{c_ms:>10.0f}{c_ms - b_ms:>+10.0f}")

    base_cats = baseline.get("by_category", {})
    for metric in ("fact_recall", "answer_accuracy"):
        lines = []
        for cat, v in report["by_category"].items():
            b, c = base_cats.get(cat, {}).get(metric), v[metric]
            if b is not None and c is not None:
                lines.append(f"  {cat:<26}{b:>10.2f}{c:>10.2f}{c - b:>+10.2f}")
        if lines:
            print(f"\n  {'category (' + metric + ')':<26}{'phase1':>10}{'phase2':>10}{'delta':>10}")
            print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: structure-aware ingestion")
    add_common_args(parser)
    parser.add_argument("--dump-chunks", action="store_true", help="print every chunk and exit")
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    print(f"[1/3] Structure-aware parsing of {len(pdfs)} document(s) ...")
    chunks = structured_corpus_chunks(pdfs)
    if args.dump_chunks:
        for c in chunks:
            print(f"--- chunk {c.chunk_id}  {c.doc_id}  page {c.pages}  ({len(c.text)} chars)\n{c.text}")
        return

    print(f"[2/3] Indexing {len(chunks)} chunks with {EMBED_MODEL} ...")
    index = NaiveVectorIndex()          # same index class as Phase 1 -- only the chunks differ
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
              "chunking": "structured (table rows + paragraphs)", "top_k": TOP_K,
              "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None}
    print_report(report, config, title="PHASE 2 -- STRUCTURE-AWARE INGESTION")
    print_delta(report, config, results_path("phase1_naive", args.eval, with_llm=llm is not None))
    print(f"\nSaved -> {save_results('phase2_structured', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
