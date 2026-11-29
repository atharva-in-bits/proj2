"""Structure-aware ingestion: layout, Markdown tables, rows, metadata, semantic chunking, token limits."""
from __future__ import annotations

from llama_index.core.schema import Document, NodeRelationship, TextNode

import make_financial_pdf as fx
from conftest import topic_embedder
from phase2_structured_rag import (
    ChunkingConfig, SemanticChunker, Sentence, parse_markdown_table, split_sentences, split_table_rows,
    table_markdown,
)
from rag_core import EMBED_MAX_TOKENS, HIDDEN_KEYS, count_tokens, embed_text, stable_uuid

REQUIRED_KEYS = {"chunk_id", "document_id", "source_filename", "page_number", "page_numbers", "section_path",
                 "content_type", "parent_id", "table_id", "chunk_index", "bounding_box", "document_version",
                 "page_spans"}


def _by_type(nodes, kind):
    return [n for n in nodes if n.metadata["content_type"] == kind]


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def test_document_is_one_llamaindex_document_with_label(parsed_fixture):
    doc = parsed_fixture["document"]
    assert isinstance(doc, Document)
    assert doc.doc_id == doc.metadata["document_id"] == "acme_analytics_ACME_10k"
    assert doc.metadata["document"] == " ".join(fx.HEADER.split())     # running header -> label
    assert doc.metadata["page_count"] == 2


def test_running_header_and_footer_removed(parsed_fixture):
    for n in parsed_fixture["all"]:
        assert "Form 10-K" not in n.text
        assert "Page 1" not in n.text and "Page 2" not in n.text


def test_heading_hierarchy_and_bold_lead_subheading(parsed_fixture):
    prose = _by_type(parsed_fixture["retrievable"], "text")
    revenue = next(n for n in prose if "grew to $140 million" in n.text)
    assert revenue.metadata["section_path"] == ["Item 7. Management's Discussion and Analysis", "Revenue"]
    assert "section: Item 7. Management's Discussion and Analysis > Revenue" in embed_text(revenue)
    assert not revenue.text.startswith("Revenue")                       # heading is metadata, not body
    tech = next(n for n in prose if "ERR_CONNECTION_RESET" in n.text)
    assert tech.metadata["section_path"] == ["Item 9. Technical Appendix"]
    footnote = next(n for n in prose if "impairment" in n.text)
    assert footnote.metadata["section_path"][-1] == fx.TITLE           # footnote sits under the table title


def test_page_numbers_are_one_based_and_bboxes_present(parsed_fixture):
    tech = next(n for n in parsed_fixture["retrievable"] if "ERR_CONNECTION_RESET" in n.text)
    assert tech.metadata["page_number"] == 2 and tech.metadata["page_numbers"] == [2]
    page, x0, y0, x1, y1 = tech.metadata["bounding_box"][0]
    assert page == 2 and x0 < x1 and y0 < y1


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def test_markdown_table_is_reconstructable(parsed_fixture):
    (table,) = _by_type(parsed_fixture["all"], "table")
    columns, rows = parse_markdown_table(table.text)
    assert table.text.startswith(f"### {fx.TITLE}")
    assert columns == fx.COLUMNS
    body = {r[0]: r[1:] for r in rows}
    for label, values, bold in fx.ROWS:
        key = f"**{label}**" if values is None else label
        assert body[key] == (values or ["", ""])


def test_row_keeps_year_to_value_mapping(parsed_fixture):
    rows = {n.metadata["row_label"]: n for n in _by_type(parsed_fixture["retrievable"], "table_row")}
    op = rows["Operating income"]
    assert op.text == "Operating income | FY2024: 25 | FY2023: 17"
    assert op.metadata["row_cells"] == [["FY2024", "25"], ["FY2023", "17"]]
    assert rows["Revenue > Widget licensing"].text == "Revenue > Widget licensing | FY2024: 100 | FY2023: 85"
    assert "FY2024: (12)" in rows["Net loss"].text                      # sign kept as printed
    assert op.metadata["units"] == "in millions"                         # unit never detached from the value
    assert "units: in millions" in embed_text(op) and "table: " + fx.TITLE in embed_text(op)


def test_rows_reference_their_parent_table(parsed_fixture):
    (table,) = _by_type(parsed_fixture["all"], "table")
    rows = _by_type(parsed_fixture["retrievable"], "table_row")
    assert len(rows) == 5                                               # group row "Revenue:" has no values
    child_ids = {r.node_id for r in table.relationships[NodeRelationship.CHILD]}
    for r in rows:
        assert r.metadata["parent_id"] == table.metadata["chunk_id"]
        assert r.metadata["table_id"] == table.metadata["table_id"]
        assert r.relationships[NodeRelationship.PARENT].node_id == table.node_id
        assert r.node_id in child_ids
    assert parsed_fixture["docstore"].get_node(table.node_id).text == table.text


def test_table_text_not_duplicated_in_prose(parsed_fixture):
    for n in _by_type(parsed_fixture["retrievable"], "text"):
        assert "Widget licensing" not in n.text and "Cloud services" not in n.text


def test_parent_tables_are_not_retrievable(parsed_fixture):
    assert not _by_type(parsed_fixture["retrievable"], "table")


def test_large_table_split_by_complete_rows_with_repeated_header():
    rows = [{"label": f"Line item {i}", "path": [], "values": [str(i), str(i * 2)], "group": False}
            for i in range(60)]
    render = lambda rs: table_markdown("BIG TABLE", "in millions", ["FY2024", "FY2023"], rs)
    parts = split_table_rows(rows, render, max_tokens=120)
    assert len(parts) > 2
    assert [r for p in parts for r in p] == rows                        # nothing lost, nothing split mid-row
    for p in parts:
        md = render(p)
        assert "| Line item | FY2024 | FY2023 |" in md
        assert count_tokens(md) <= 120 or len(p) == 1


# --------------------------------------------------------------------------- #
# Metadata, ids, LlamaIndex representation
# --------------------------------------------------------------------------- #
def test_every_node_has_full_metadata_schema(parsed_fixture):
    for n in parsed_fixture["all"]:
        assert isinstance(n, TextNode)
        assert REQUIRED_KEYS <= n.metadata.keys(), REQUIRED_KEYS - n.metadata.keys()
        assert n.node_id == stable_uuid(n.metadata["chunk_id"])
        assert n.relationships[NodeRelationship.SOURCE].node_id == "acme_analytics_ACME_10k"


def test_bookkeeping_metadata_hidden_from_embedder_and_llm(parsed_fixture):
    n = parsed_fixture["retrievable"][0]
    shown = embed_text(n)
    for key in HIDDEN_KEYS:
        if key in n.metadata:
            assert f"{key}:" not in shown
    assert "document: Acme Analytics Corp." in shown


def test_chunk_ids_are_unique_and_deterministic(financial_pdf, parsed_fixture):
    from phase2_structured_rag import StructureAwareNodeParser, extract_document
    again = StructureAwareNodeParser(topic_embedder({}))([extract_document(financial_pdf)])
    ids = [n.metadata["chunk_id"] for n in parsed_fixture["all"]]
    assert len(ids) == len(set(ids))
    assert ids == [n.metadata["chunk_id"] for n in again]


def test_page_spans_cover_chunk_text(parsed_fixture):
    for n in parsed_fixture["retrievable"]:
        spans = n.metadata["page_spans"]
        assert spans[0][1] == 0 and spans[-1][2] == len(n.text)
        assert all(p in n.metadata["page_numbers"] for p, _, _ in spans)


def test_token_limits_respected_including_header_and_special_tokens(parsed_fixture):
    for n in parsed_fixture["retrievable"]:
        assert count_tokens(embed_text(n)) + 2 <= EMBED_MAX_TOKENS


# --------------------------------------------------------------------------- #
# Semantic chunking on controlled input
# --------------------------------------------------------------------------- #
def _sentences(texts, paragraph=lambda i: 1):
    return [Sentence(t, 1, paragraph(i), [0, 0, 10, 10]) for i, t in enumerate(texts)]


def test_semantic_boundary_found_on_topic_change():
    texts = [f"Revenue sentence number {i} talks about revenue growth in detail." for i in range(6)] + \
            [f"Litigation sentence number {i} talks about a lawsuit in detail." for i in range(6)]
    embed = topic_embedder({"revenue": [1, 0, 0], "litigation": [0, 1, 0]})
    chunker = SemanticChunker(embed, ChunkingConfig(target_tokens=1000, max_tokens=1000, overlap_tokens=0,
                                                    min_tokens=20, breakpoint_percentile=10))
    sents = _sentences(texts)
    sims = chunker.adjacent_similarities(sents)
    chunks = chunker.chunk(sents, sims, chunker.threshold(sims), limit=1000)
    assert len(chunks) == 2
    assert chunks[0].reason == "semantic"
    assert all("Revenue" in s.text for s in chunks[0].sentences)
    assert all("Litigation" in s.text for s in chunks[1].sentences)


def test_no_semantic_split_below_min_tokens():
    texts = ["Revenue rose.", "Litigation began.", "Revenue rose again."]
    embed = topic_embedder({"revenue": [1, 0, 0], "litigation": [0, 1, 0]})
    chunker = SemanticChunker(embed, ChunkingConfig(min_tokens=96, overlap_tokens=0))
    sents = _sentences(texts)
    sims = chunker.adjacent_similarities(sents)
    assert len(chunker.chunk(sents, sims, threshold=0.5, limit=480)) == 1     # avoids fragmentation


def test_adjacent_chunks_overlap_and_respect_limits():
    texts = [f"Sentence {i} explains one more detail about the company's operations and its outlook."
             for i in range(40)]
    cfg = ChunkingConfig(target_tokens=80, max_tokens=100, overlap_tokens=40, min_tokens=20,
                         breakpoint_percentile=0)
    chunker = SemanticChunker(topic_embedder({}), cfg)
    sents = _sentences(texts, paragraph=lambda i: i)          # every sentence its own paragraph
    chunks = chunker.chunk(sents, [1.0] * (len(sents) - 1), threshold=-1.0, limit=cfg.max_tokens)
    assert len(chunks) >= 4
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.overlap >= 1
        carried = nxt.sentences[:nxt.overlap]
        assert [s.text for s in carried] == [s.text for s in prev.sentences[-nxt.overlap:]]
        assert sum(s.tokens for s in carried) <= cfg.overlap_tokens
    for ch in chunks:
        assert sum(s.tokens for s in ch.sentences) + len(ch.sentences) - 1 <= cfg.max_tokens


def test_sentence_splitter_keeps_abbreviations():
    s = split_sentences("Corvane Systems, Inc. (CRVN) grew. Amounts are in U.S. dollars. Revenue was 1.5 billion.")
    assert s == ["Corvane Systems, Inc. (CRVN) grew.", "Amounts are in U.S. dollars.", "Revenue was 1.5 billion."]
