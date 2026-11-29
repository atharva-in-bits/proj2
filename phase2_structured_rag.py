"""
Phase 2: Structure-aware PDF ingestion (PyMuPDF -> LlamaIndex Documents -> TextNodes).

  PDF --PyMuPDF layout pass--> one LlamaIndex `Document` per PDF (layout elements in metadata)
      --StructureAwareNodeParser (custom TransformComponent)-->
          * table      : canonical Markdown table, the PARENT node (kept in a docstore, not embedded)
          * table_row  : one self-contained row ("Net income | Dec 31, 2023: 41,238"), CHILD of its table
          * text       : overlapping semantic chunks of prose, split at low-similarity sentence boundaries
      --ParentNodeStore--> parents go to a LlamaIndex docstore
      --embedding model--> Qdrant (via the shared DenseIndex)

Run:
  python phase2_structured_rag.py
  python phase2_structured_rag.py --dump-chunks
  python phase2_structured_rag.py --dump-markdown corvane_systems_CRVN_10k
  python phase2_structured_rag.py --ask "..." --show-chunks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pymupdf
from llama_index.core.schema import (
    BaseNode, Document, NodeRelationship, RelatedNodeInfo, TextNode, TransformComponent,
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from pydantic import PrivateAttr

from phase1_naive_rag import (
    EVAL_SETS, ROOT, TOP_K, NaiveVectorIndex, add_common_args, build_llm_client, evaluate,
    print_report, results_path, run_ask, run_metadata, save_results,
)
from rag_core import (
    EMBED_MAX_TOKENS, EMBED_MODEL, count_tokens, embed_text, file_version, load_embed_model, make_node,
    stable_uuid,
)

INGESTION_VERSION = "2026-11-29.1"   # bump whenever parsing/chunking logic changes (invalidates caches)

HEADER_FOOTER_BAND = 50      # pt from the top/bottom edge where running headers/footers live
LEVEL1_SIZE_RATIO = 1.15     # bold block >= 1.15 x body font size -> level-1 heading
UNITS_RE = re.compile(r"\bin (?:millions|thousands|billions)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ChunkingConfig:
    """Prose chunking limits, in tokens of the embedding model's own tokenizer.

    These are starting values, not tuned optima. Sentences in this corpus are ~28 tokens
    (p50) and at most ~63, so a 64-token overlap carries one or two whole sentences.
    """
    target_tokens: int = int(os.getenv("CHUNK_TARGET_TOKENS", "384"))
    max_tokens: int = int(os.getenv("CHUNK_MAX_TOKENS", "480"))
    overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "64"))
    min_tokens: int = int(os.getenv("CHUNK_MIN_TOKENS", "96"))   # never split semantically below this
    # A boundary is "semantic" when its similarity is in the lowest X% of the document's
    # adjacent-sentence similarities. Percentiles adapt to the model: BGE scores are
    # compressed (measured median 0.55, related vs unrelated pairs only ~0.07 apart).
    breakpoint_percentile: float = float(os.getenv("CHUNK_BREAKPOINT_PERCENTILE", "20"))

    def fingerprint(self) -> str:
        return f"{self.target_tokens}/{self.max_tokens}/{self.overlap_tokens}/{self.min_tokens}/{self.breakpoint_percentile}"


# --------------------------------------------------------------------------- #
# 1. Layout extraction (PyMuPDF)
# --------------------------------------------------------------------------- #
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


def _margin_key(text: str) -> str:
    """Page numbers differ between pages; compare running headers with digits masked."""
    return re.sub(r"\d+", "#", squash(text))


def find_running_margins(doc: pymupdf.Document) -> tuple[set[str], str]:
    """Header/footer text = text in the top/bottom band that REPEATS on most pages.

    Conservative: one-off text in the margin (e.g. a footnote that runs low) is kept.
    Returns (masked keys to drop, the most common top header as the document label).
    """
    counts: Counter[str] = Counter()
    top_text: Counter[str] = Counter()
    for page in doc:
        h = page.rect.height
        seen = set()
        for b in page.get_text("dict")["blocks"]:
            text = squash(" ".join(s["text"] for s in block_spans(b)))
            y0, y1 = b["bbox"][1], b["bbox"][3]
            if text and (y1 < HEADER_FOOTER_BAND or y0 > h - HEADER_FOOTER_BAND):
                key = _margin_key(text)
                if key not in seen:
                    counts[key] += 1
                    seen.add(key)
                if y1 < HEADER_FOOTER_BAND:
                    top_text[text] += 1
    min_pages = max(2, (len(doc) + 1) // 2)
    repeated = {k for k, c in counts.items() if c >= min_pages}
    label = next((t for t, _ in top_text.most_common() if _margin_key(t) in repeated), "")
    return repeated, label


def body_font_size(doc: pymupdf.Document) -> float:
    """Most common span size weighted by characters = the body text size."""
    sizes: Counter[float] = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for s in block_spans(b):
                sizes[round(s["size"], 1)] += len(s["text"])
    return sizes.most_common(1)[0][0] if sizes else 10.0


def table_title(page: pymupdf.Page, table_bbox: pymupdf.Rect) -> str:
    """Return the nearest all-bold text block positioned immediately above the table."""
    best, best_gap = "", 1e9
    for b in page.get_text("dict")["blocks"]:
        spans = block_spans(b)
        if not spans or not all(is_bold(s) for s in spans):
            continue
        gap = table_bbox.y0 - b["bbox"][3]
        if 0 <= gap < best_gap:
            best, best_gap = squash(" ".join(s["text"] for s in spans)), gap
    return best


def parse_table(page: pymupdf.Page, table) -> dict:
    """Turn a PyMuPDF table into {columns, rows}; each row keeps its hierarchical label path.

    Leading rows with an empty first cell are (possibly multi-line) column headers.
    Rows with a label but no values ("Current assets:") open a group; "Total ..." closes it.
    """
    grid = [[cell_text(page, c) for c in r.cells] for r in table.rows]
    n_header = 0
    while n_header < len(grid) and not grid[n_header][0]:
        n_header += 1
    super_header = " ".join(v for r in grid[:max(n_header - 1, 0)] for v in r if v)
    last_header = grid[n_header - 1][1:] if n_header else [f"Column {i}" for i in range(1, len(grid[0]))]
    columns = [f"{super_header} {v}".strip() for v in last_header]

    rows: list[dict] = []
    section = subsection = ""
    for r_idx, row in enumerate(grid[n_header:], start=n_header):
        label, values = row[0], row[1:]
        bbox = list(table.rows[r_idx].bbox)
        if not any(values):
            name = label.rstrip(":")
            if name.isupper():
                section, subsection = name, ""
            else:
                subsection = name
            rows.append({"label": label, "path": [p for p in (section, subsection) if p], "values": [],
                         "group": True, "bbox": bbox})
            continue
        path = [p for p in (section, subsection) if p]
        rows.append({"label": label, "path": path, "values": values, "group": False, "bbox": bbox})
        if label.lower().startswith("total"):
            subsection = ""        # total rows close the active accounting subsection
    return {"columns": columns, "rows": rows}


def extract_document(pdf_path: Path) -> Document:
    """Read a PDF into ONE LlamaIndex Document.

    `Document.text` is a Markdown rendering of the whole file (handy for inspection);
    `metadata["layout"]` holds the ordered layout elements the node parser consumes.
    """
    document_id = pdf_path.stem
    elements: list[dict] = []
    md_pages: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        margins, label = find_running_margins(doc)
        body = body_font_size(doc)
        for page_no, page in enumerate(doc, start=1):
            h = page.rect.height
            tables = page.find_tables().tables
            table_rects = [pymupdf.Rect(t.bbox) for t in tables]
            page_elems: list[dict] = []
            for t in tables:
                parsed = parse_table(page, t)
                title = table_title(page, pymupdf.Rect(t.bbox))
                page_elems.append({"kind": "table", "page": page_no, "bbox": list(t.bbox), "title": title,
                                   **parsed})
            for b in page.get_text("dict", sort=True)["blocks"]:
                spans = block_spans(b)
                if not spans:
                    continue
                rect = pymupdf.Rect(b["bbox"])
                text = squash(" ".join(s["text"] for s in spans))
                in_margin = rect.y1 < HEADER_FOOTER_BAND or rect.y0 > h - HEADER_FOOTER_BAND
                if in_margin and _margin_key(text) in margins:
                    continue                       # running header / footer
                if any(rect.intersects(r) for r in table_rects):
                    continue                       # table cells are handled by the table element
                bbox = list(b["bbox"])
                if all(is_bold(s) for s in spans):
                    level = 1 if max(s["size"] for s in spans) >= body * LEVEL1_SIZE_RATIO else 2
                    page_elems.append({"kind": "heading", "page": page_no, "bbox": bbox, "text": text,
                                       "level": level})
                    continue
                lines = [[s for s in line["spans"] if s["text"].strip()] for line in b.get("lines", [])]
                lines = [ln for ln in lines if ln]
                if len(lines) > 1 and all(is_bold(s) for s in lines[0]):
                    # Bold lead line ("Revenue", "Note 7 - Debt") = level-3 sub-heading.
                    lead = squash(" ".join(s["text"] for s in lines[0]))
                    rest = squash(" ".join(s["text"] for ln in lines[1:] for s in ln))
                    page_elems.append({"kind": "heading", "page": page_no, "bbox": bbox, "text": lead,
                                       "level": 3})
                    text = rest
                page_elems.append({"kind": "paragraph", "page": page_no, "bbox": bbox, "text": text})
            page_elems.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
            elements += page_elems
            md_pages.append(render_page_markdown(page_elems))

    return Document(
        id_=document_id,               # must equal metadata["document_id"]: the Qdrant payload uses ref_doc_id
        text="\n\n".join(md_pages),
        metadata={
            "document_id": document_id,
            "source_filename": pdf_path.name,
            "document_version": file_version(pdf_path),
            "document": label or document_id,
            "page_count": len(md_pages),
            "layout": elements,
        },
        excluded_embed_metadata_keys=["layout", "document_version", "page_count"],
        excluded_llm_metadata_keys=["layout", "document_version", "page_count"],
    )


# --------------------------------------------------------------------------- #
# 2. Markdown tables
# --------------------------------------------------------------------------- #
def _md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def table_markdown(title: str, units: str, columns: list[str], rows: list[dict]) -> str:
    """Canonical Markdown table. Group rows ("Current assets:") are kept, bolded, with empty cells."""
    lines = [f"### {title}" if title else "### Table"]
    if units:
        lines.append(f"_Units: {units}_")
    lines.append("| Line item | " + " | ".join(_md_cell(c) for c in columns) + " |")
    lines.append("|---|" + "---:|" * len(columns))
    for r in rows:
        label = f"**{_md_cell(r['label'])}**" if r["group"] else _md_cell(r["label"])
        values = r["values"] or [""] * len(columns)
        lines.append(f"| {label} | " + " | ".join(_md_cell(v) for v in values) + " |")
    return "\n".join(lines)


def parse_markdown_table(markdown: str) -> tuple[list[str], list[list[str]]]:
    """Inverse of `table_markdown` (used by tests and API consumers): (columns, body rows)."""
    rows = [ln for ln in markdown.splitlines() if ln.startswith("|")]
    split = lambda ln: [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", ln.strip())[1:-1]]
    header = split(rows[0])
    return header[1:], [split(r) for r in rows[2:]]


def split_table_rows(rows: list[dict], render: Callable[[list[dict]], str], max_tokens: int) -> list[list[dict]]:
    """Split a large table into groups of COMPLETE rows; every part re-renders the column headers."""
    parts: list[list[dict]] = [[]]
    for r in rows:
        candidate = parts[-1] + [r]
        if parts[-1] and count_tokens(render(candidate)) > max_tokens:
            parts.append([r])
        else:
            parts[-1] = candidate
    return parts


def row_text(row: dict, columns: list[str]) -> str:
    """Self-contained row: every value sits next to its column header, so a year can never
    be separated from its figure (the classic failure of flattened table text)."""
    path = " > ".join([*row["path"], row["label"]])
    return f"{path} | " + " | ".join(f"{c}: {v}" for c, v in zip(columns, row["values"]))


def render_page_markdown(elems: list[dict]) -> str:
    out = []
    table_titles = {e["title"] for e in elems if e["kind"] == "table"}
    for e in elems:
        if e["kind"] == "heading" and e["text"] in table_titles:
            continue                                   # the table renders its own title
        if e["kind"] == "heading":
            out.append("#" * min(e["level"] + 1, 4) + " " + e["text"])
        elif e["kind"] == "paragraph":
            out.append(e["text"])
        else:
            out.append(table_markdown(e["title"], "", e["columns"], e["rows"]))
    return "\n\n".join(out)


# --------------------------------------------------------------------------- #
# 3. Overlapping semantic chunking of prose
# --------------------------------------------------------------------------- #
ABBREVIATIONS = {"inc", "corp", "co", "ltd", "no", "nos", "vs", "mr", "ms", "dr", "st", "u.s", "e.g", "i.e",
                 "approx", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? followed by whitespace and an uppercase/digit/bracket, except after
    known abbreviations ("Inc.", "U.S.", "Dec.")."""
    out, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z0-9(\"'$])", text):
        word = re.search(r"([A-Za-z.]+)$", text[start:m.start()])
        if word and word.group(1).lower().rstrip(".") in ABBREVIATIONS:
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    return [s for s in out + [tail] if s]


@dataclass
class Sentence:
    text: str
    page: int
    paragraph: int
    bbox: list[float]
    tokens: int = 0


@dataclass
class ProseChunk:
    sentences: list[Sentence]
    reason: str                # why the chunk ended: semantic | target | max_tokens | section_end
    overlap: int = 0           # number of leading sentences copied from the previous chunk


def _hard_split(sentence: Sentence, limit: int) -> list[Sentence]:
    """Rare: one sentence longer than the limit -> split at word boundaries."""
    words, parts, cur = sentence.text.split(), [], []
    for w in words:
        if cur and count_tokens(" ".join(cur + [w])) > limit:
            parts.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    parts.append(" ".join(cur))
    return [Sentence(p, sentence.page, sentence.paragraph, sentence.bbox, count_tokens(p)) for p in parts]


class SemanticChunker:
    """Greedy sentence packer with three break rules, applied in order at each boundary:

      max_tokens : adding the next sentence would exceed the token limit (hard)
      semantic   : the boundary's cosine similarity is below the document threshold
                   and the chunk already has >= min_tokens (prevents fragmentation)
      target     : the chunk reached target_tokens and the boundary is a paragraph end

    After a break the new chunk starts with the previous chunk's last sentences,
    up to overlap_tokens (sentence-aligned, so overlap never cuts a sentence).
    """

    def __init__(self, embed_texts: Callable[[list[str]], list[list[float]]],
                 config: ChunkingConfig = ChunkingConfig()) -> None:
        self.embed_texts = embed_texts
        self.config = config

    def adjacent_similarities(self, sentences: list[Sentence]) -> list[float]:
        if len(sentences) < 2:
            return []
        vecs = np.asarray(self.embed_texts([s.text for s in sentences]), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return [float(vecs[i] @ vecs[i + 1]) for i in range(len(vecs) - 1)]

    def threshold(self, all_sims: list[float]) -> float:
        return float(np.percentile(all_sims, self.config.breakpoint_percentile)) if all_sims else -1.0

    def chunk(self, sentences: list[Sentence], sims: list[float], threshold: float,
              limit: int) -> list[ProseChunk]:
        cfg = self.config
        expanded: list[Sentence] = []
        expanded_sims: list[float] = []
        for i, s in enumerate(sentences):
            s.tokens = s.tokens or count_tokens(s.text)
            pieces = _hard_split(s, limit) if s.tokens > limit else [s]
            for j, p in enumerate(pieces):
                if expanded:
                    # inside a hard-split sentence the boundary is not semantic
                    expanded_sims.append(1.0 if j else sims[i - 1])
                expanded.append(p)

        chunks: list[ProseChunk] = []
        cur: list[Sentence] = []
        overlap = 0
        for i, s in enumerate(expanded):
            if cur:
                cur_tokens = sum(x.tokens for x in cur) + len(cur) - 1     # +1 per joining space
                reason = None
                if cur_tokens + 1 + s.tokens > limit:
                    reason = "max_tokens"
                elif cur_tokens >= cfg.min_tokens and expanded_sims[i - 1] < threshold:
                    reason = "semantic"
                elif cur_tokens >= cfg.target_tokens and s.paragraph != cur[-1].paragraph:
                    reason = "target"
                if reason:
                    chunks.append(ProseChunk(cur, reason, overlap))
                    tail: list[Sentence] = []
                    for x in reversed(cur[overlap:] or cur):
                        if sum(t.tokens for t in tail) + x.tokens > cfg.overlap_tokens:
                            break
                        tail.insert(0, x)
                    if sum(t.tokens for t in tail) + len(tail) + s.tokens > limit:
                        tail = []
                    cur, overlap = list(tail), len(tail)
            cur.append(s)
        if cur and len(cur) > overlap:
            chunks.append(ProseChunk(cur, "section_end", overlap))
        return chunks


# --------------------------------------------------------------------------- #
# 4. The LlamaIndex transformation: Documents -> TextNodes
# --------------------------------------------------------------------------- #
def _join_spans(sentences: list[Sentence]) -> tuple[str, list[list[int]], list[list[float]]]:
    """Join sentences into chunk text; return per-page char spans and per-page bounding boxes."""
    text, spans, boxes = "", [], {}
    for s in sentences:
        if text:
            text += " "
        start = len(text)
        text += s.text
        if spans and spans[-1][0] == s.page:
            spans[-1][2] = len(text)
        else:
            spans.append([s.page, start, len(text)])
        b = boxes.setdefault(s.page, list(s.bbox))
        boxes[s.page] = [min(b[0], s.bbox[0]), min(b[1], s.bbox[1]), max(b[2], s.bbox[2]), max(b[3], s.bbox[3])]
    return text, spans, [[p, *[round(v, 1) for v in bb]] for p, bb in boxes.items()]


def _link(prev: BaseNode, nxt: BaseNode) -> None:
    prev.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id=nxt.node_id)
    nxt.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id=prev.node_id)


def _units_for(title: str, preceding: list[dict]) -> str:
    """Units come from the table title ("(in millions)") or the caption paragraph just above it."""
    m = re.search(r"\(([^)]*" + UNITS_RE.pattern + r"[^)]*)\)", title, re.IGNORECASE)
    if m:
        return m.group(1)
    for e in reversed(preceding[-3:]):
        if e["kind"] == "paragraph" and UNITS_RE.search(e["text"]) and len(e["text"]) <= 300:
            return e["text"]
    return ""


class StructureAwareNodeParser(TransformComponent):
    """Custom LlamaIndex transformation: layout-annotated Documents -> table / row / prose TextNodes."""

    _chunker: SemanticChunker = PrivateAttr()

    def __init__(self, embed_texts: Callable[[list[str]], list[list[float]]] | None = None,
                 config: ChunkingConfig = ChunkingConfig()) -> None:
        super().__init__()
        if embed_texts is None:
            embed_texts = load_embed_model().get_text_embedding_batch
        self._chunker = SemanticChunker(embed_texts, config)

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[BaseNode]:
        out: list[BaseNode] = []
        for doc in nodes:
            out += self.parse_document(doc)
        return out

    # -- one document ------------------------------------------------------ #
    def parse_document(self, doc: Document) -> list[BaseNode]:
        meta = doc.metadata
        base = dict(document_id=meta["document_id"], source_filename=meta["source_filename"],
                    document_version=meta["document_version"])
        label = meta.get("document", "")
        source = RelatedNodeInfo(node_id=doc.doc_id)
        cfg = self._chunker.config

        # Pass 1: walk elements, tracking the heading path; collect prose per section.
        path: dict[int, str] = {}
        sections: list[tuple[list[str], list[Sentence]]] = []
        tables: list[tuple[list[str], dict, str]] = []
        seen: list[dict] = []
        paragraph_no = 0
        for e in meta["layout"]:
            if e["kind"] == "heading":
                path = {lvl: t for lvl, t in path.items() if lvl < e["level"]}
                path[e["level"]] = e["text"]
                sections.append(([path[k] for k in sorted(path)], []))
            elif e["kind"] == "paragraph":
                if not sections:
                    sections.append(([], []))
                paragraph_no += 1
                sections[-1][1].extend(Sentence(s, e["page"], paragraph_no, e["bbox"])
                                       for s in split_sentences(e["text"]))
            else:
                section_path = [path[k] for k in sorted(path)]
                tables.append((section_path, e, _units_for(e["title"], seen)))
            seen.append(e)

        nodes: list[BaseNode] = []
        nodes += self._table_nodes(tables, base, label, source, cfg)

        # Pass 2: semantic chunking (threshold computed over the whole document).
        sims_by_section = [self._chunker.adjacent_similarities(sents) for _, sents in sections]
        threshold = self._chunker.threshold([x for s in sims_by_section for x in s])
        seq = 0
        for (section_path, sents), sims in zip(sections, sims_by_section):
            if not sents:
                continue
            section = " > ".join(section_path)
            header_tokens = count_tokens(embed_text(make_node(
                "", chunk_id="probe", page_numbers=[1], page_spans=[], content_type="text", chunk_index=0,
                visible={"document": label, "section": section}, **base)))
            limit = min(cfg.max_tokens, EMBED_MAX_TOKENS - 2 - header_tokens)
            prev = None
            for ch in self._chunker.chunk(sents, sims, threshold, limit):
                text, spans, boxes = _join_spans(ch.sentences)
                pages = [sp[0] for sp in spans]
                node = make_node(
                    text, chunk_id=f"{base['document_id']}:p{pages[0]}:text:{seq:03d}",
                    page_numbers=pages, page_spans=spans, content_type="text", chunk_index=seq,
                    visible={"document": label, "section": section}, section_path=section_path,
                    bounding_box=boxes, extra={"break_reason": ch.reason, "overlap_sentences": ch.overlap},
                    **base)
                node.relationships[NodeRelationship.SOURCE] = source
                if prev is not None:
                    _link(prev, node)
                prev = node
                nodes.append(node)
                seq += 1
        return nodes

    def _table_nodes(self, tables, base, label, source, cfg) -> list[BaseNode]:
        nodes: list[BaseNode] = []
        prev_table: dict | None = None
        t_no = 0
        for section_path, t, units in tables:
            title = t["title"]
            # Continuation heuristic: an untitled table whose columns match the previous table's.
            continued = prev_table is not None and not title and t["columns"] == prev_table["columns"]
            if continued:
                title, units, table_id = prev_table["title"], prev_table["units"], prev_table["table_id"]
                part_offset = prev_table["parts"]
            else:
                t_no += 1
                table_id = f"{base['document_id']}:p{t['page']}:table:{t_no:02d}"
                part_offset = 0
            row_section = [p for p in section_path if p != title]
            render = lambda rows: table_markdown(title, units, t["columns"], rows)
            parts = split_table_rows(t["rows"], render, cfg.max_tokens)
            r_no = 0
            for k, part_rows in enumerate(parts, start=part_offset):
                part_id = table_id if k == 0 else f"{table_id}:part{k}"
                md = render(part_rows)
                parent = make_node(
                    md, chunk_id=part_id, page_numbers=[t["page"]], page_spans=[[t["page"], 0, len(md)]],
                    content_type="table", chunk_index=k, section_path=section_path, table_id=table_id,
                    bounding_box=[[t["page"], *[round(v, 1) for v in t["bbox"]]]],
                    visible={"document": label, "section": " > ".join(row_section), "table": title,
                             "units": units},
                    extra={"columns": t["columns"]}, **base)
                parent.relationships[NodeRelationship.SOURCE] = source
                children = []
                for r in part_rows:
                    if r["group"]:
                        continue
                    text = row_text(r, t["columns"])
                    child = make_node(
                        text, chunk_id=f"{table_id}:row:{r_no:02d}" if part_offset == 0 else
                        f"{table_id}:part{k}:row:{r_no:02d}",
                        page_numbers=[t["page"]], page_spans=[[t["page"], 0, len(text)]],
                        content_type="table_row", chunk_index=r_no, section_path=section_path,
                        parent_id=part_id, table_id=table_id,
                        bounding_box=[[t["page"], *[round(v, 1) for v in r["bbox"]]]],
                        visible={"document": label, "section": " > ".join(row_section), "table": title,
                                 "units": units},
                        extra={"row_label": " > ".join([*r["path"], r["label"]]),
                               "row_cells": [[c, v] for c, v in zip(t["columns"], r["values"])]},
                        **base)
                    child.relationships[NodeRelationship.SOURCE] = source
                    child.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(node_id=parent.node_id)
                    children.append(child)
                    r_no += 1
                parent.relationships[NodeRelationship.CHILD] = [RelatedNodeInfo(node_id=c.node_id)
                                                                for c in children]
                nodes += [parent, *children]
            prev_table = {"title": title, "units": units, "columns": t["columns"], "table_id": table_id,
                          "parts": part_offset + len(parts)}
        return nodes


class ParentNodeStore(TransformComponent):
    """Pipeline step: move parent (Markdown table) nodes into a docstore and pass the rest on.

    Parents are the canonical, reconstructable representation of each table; only the
    self-contained row children are embedded, so a table never fills the top-k twice.
    """

    _docstore: SimpleDocumentStore = PrivateAttr()

    def __init__(self, docstore: SimpleDocumentStore | None = None) -> None:
        super().__init__()
        self._docstore = docstore if docstore is not None else SimpleDocumentStore()

    @property
    def docstore(self) -> SimpleDocumentStore:
        return self._docstore

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[BaseNode]:
        parents = [n for n in nodes if n.metadata.get("content_type") == "table"]
        self._docstore.add_documents(parents, allow_update=True)
        return [n for n in nodes if n.metadata.get("content_type") != "table"]


# --------------------------------------------------------------------------- #
# 5. Corpus build (shared by phases 2-5 and the API)
# --------------------------------------------------------------------------- #
@dataclass
class Corpus:
    documents: list[Document]
    nodes: list[TextNode]                  # retrievable nodes (rows + prose), as stored in Qdrant
    docstore: SimpleDocumentStore          # parents (tables) + retrievable nodes
    version: str                           # changes when any document or the ingestion logic changes

    def parent_of(self, node: BaseNode) -> BaseNode | None:
        pid = node.metadata.get("parent_id")
        return self.docstore.get_node(stable_uuid(pid), raise_error=False) if pid else None

    def parents(self) -> list[BaseNode]:
        return [n for n in self.docstore.docs.values() if n.metadata.get("content_type") == "table"]


def corpus_version(pdf_paths: Sequence[Path], config: ChunkingConfig = ChunkingConfig()) -> str:
    parts = [INGESTION_VERSION, EMBED_MODEL, config.fingerprint()] + [f"{p.name}:{file_version(p)}" for p in pdf_paths]
    return hashlib.sha256("|".join(sorted(parts)).encode()).hexdigest()[:16]


def build_structured_corpus(pdf_paths: Sequence[Path], dense, config: ChunkingConfig = ChunkingConfig()) -> Corpus:
    """PDFs -> Documents -> IngestionPipeline([parser, parent store, embedder]) -> Qdrant."""
    documents = [extract_document(p) for p in pdf_paths]
    parent_store = ParentNodeStore()
    nodes = dense.build(documents=documents, transformations=[
        StructureAwareNodeParser(dense.embed_model.get_text_embedding_batch, config), parent_store])
    parent_store.docstore.add_documents(nodes, allow_update=True)
    return Corpus(documents, nodes, parent_store.docstore, corpus_version(pdf_paths, config))


class StructuredIndex(NaiveVectorIndex):
    """Phase 2 retrieval = Phase 1 dense search, but over structure-aware nodes."""

    def build_from_pdfs(self, pdf_paths: Sequence[Path]) -> float:
        t0 = time.perf_counter()
        self.corpus = build_structured_corpus(pdf_paths, self.dense)
        return (time.perf_counter() - t0) * 1000


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
DELTA_KEYS = ["recall@k", "mrr@k", "fact_recall@k", "answer_accuracy", "distractor_hits", "false_refusals",
              "retrieval_p50_ms", "retrieval_p95_ms", "llm_p50_ms", "llm_p95_ms"]


def print_delta(report: dict, config: dict, baseline_path: Path) -> None:
    if not baseline_path.exists():
        print(f"(no baseline at {baseline_path.relative_to(ROOT)} -- run phase1_naive_rag.py "
              f"--eval {config['eval']} first)")
        return
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base, cur = baseline["summary"], report["summary"]
    print(f"\nDELTA vs PHASE 1   [eval {config['eval']}]")
    print(f"  {'metric':<26}{'phase1':>10}{'phase2':>10}{'delta':>10}")
    for k in DELTA_KEYS:
        if isinstance(base.get(k), (int, float)) and isinstance(cur.get(k), (int, float)):
            print(f"  {k:<26}{base[k]:>10.3f}{cur[k]:>10.3f}{cur[k] - base[k]:>+10.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: structure-aware ingestion")
    add_common_args(parser)
    parser.add_argument("--dump-chunks", action="store_true", help="print every node and exit")
    parser.add_argument("--dump-markdown", metavar="DOC_ID", help="print a document's Markdown rendering and exit")
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    if args.dump_markdown:
        print(extract_document(next(p for p in pdfs if p.stem == args.dump_markdown)).text)
        return

    print(f"[1/3] Structure-aware ingestion of {len(pdfs)} document(s) ...")
    index = StructuredIndex()
    build_ms = index.build_from_pdfs(pdfs)
    corpus = index.corpus
    if args.dump_chunks:
        for n in [*corpus.parents(), *corpus.nodes]:
            print(f"--- {n.metadata['chunk_id']}  type={n.metadata['content_type']}  pages={n.metadata['page_numbers']}"
                  f"  tokens={count_tokens(embed_text(n))}\n{embed_text(n)}")
        return
    print(f"[2/3] Indexed {len(corpus.nodes)} nodes (+{len(corpus.parents())} parent tables) in {build_ms:.0f} ms")

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"retrieval+LLM ({llm.model})" if llm else "retrieval-only"
    if args.ask:
        run_ask(index, llm, args.ask, args.show_chunks)
        return

    print(f"[3/3] Evaluating against {eval_path.name} ({mode}) ...")
    report = evaluate(index, llm, args.repeats, eval_path, args.llm_delay)
    config = {"eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(corpus.nodes),
              "index_build_ms": build_ms, "mode": mode,
              "chunking": f"structured (Markdown tables + rows, semantic prose {ChunkingConfig().fingerprint()})",
              "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None,
              "corpus_version": corpus.version, **run_metadata()}
    print_report(report, config, title="PHASE 2 -- STRUCTURE-AWARE INGESTION")
    print_delta(report, config, results_path("phase1_naive", args.eval, with_llm=llm is not None))
    print(f"\nSaved -> {save_results('phase2_structured', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
