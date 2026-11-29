"""Data contract for the real-world eval (data/eval_real_world.json).

Ground truth is checked against the RAW PyMuPDF text layer of each expected page -- not against
LARP's parser -- so a parser bug cannot make a wrong answer key look right.
Skipped when the PDFs have not been fetched (python scripts/fetch_real_world_corpus.py).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent
EVAL = json.loads((ROOT / "data" / "eval_real_world.json").read_text(encoding="utf-8"))
SOURCES = json.loads((ROOT / "data" / "real_world" / "SOURCES.json").read_text(encoding="utf-8"))
CORPUS = ROOT / "data" / "real_world" / "corpus"
ITEMS = EVAL["items"]

pytestmark = pytest.mark.skipif(not all((CORPUS / f"{d}.pdf").exists() for d in EVAL["corpus"]),
                                reason="real-world PDFs not fetched (scripts/fetch_real_world_corpus.py)")


def _page_text(doc_id: str, page: int) -> str:
    with pymupdf.open(CORPUS / f"{doc_id}.pdf") as doc:
        text = doc[page - 1].get_text()
    return " ".join(text.replace("−", "-").replace("–", "-").split())


def test_schema_and_splits():
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))
    assert {i["split"] for i in ITEMS} == set(EVAL["splits"])
    held_docs = {d["document_id"] for d in SOURCES["documents"] if d["split"] == "held_out"}
    for i in ITEMS:
        assert i["answerable"] == bool(i["key_facts"])
        assert set(i.get("negative_facts", [])) <= set(i["key_facts"])
        # an item's split follows its documents' split
        if i["expected_docs"]:
            assert (i["split"] == "held_out") == (set(i["expected_docs"]) <= held_docs)


def test_corpus_matches_manifest():
    assert set(EVAL["corpus"]) == {d["document_id"] for d in SOURCES["documents"]}


@pytest.mark.parametrize("item", [i for i in ITEMS if i["answerable"]], ids=lambda i: i["id"])
def test_every_key_fact_is_on_its_expected_page(item):
    pages = " ".join(_page_text(d, p) for d in item["expected_docs"] for p in item["expected_pages"])
    for fact in item["key_facts"]:
        assert fact in pages, f"{fact!r} not on {item['expected_docs']} p{item['expected_pages']}"


@pytest.mark.parametrize("item", [i for i in ITEMS if i.get("negative_facts")], ids=lambda i: i["id"])
def test_negative_facts_are_printed_negative(item):
    pages = " ".join(_page_text(d, p) for d in item["expected_docs"] for p in item["expected_pages"])
    for fact in item["negative_facts"]:
        assert re.search(rf"\(\s*{re.escape(fact)}\s*\)|-\s*{re.escape(fact)}", pages), fact


@pytest.mark.parametrize("item", [i for i in ITEMS if i.get("derived_facts")], ids=lambda i: i["id"])
def test_derived_facts_are_computed_not_printed(item):
    """A derived answer must not be findable by copying: it is absent from the expected pages."""
    pages = " ".join(_page_text(d, p) for d in item["expected_docs"] for p in item["expected_pages"])
    for fact in item["derived_facts"]:
        assert fact not in pages


def test_derived_arithmetic():
    assert 364_482 - 302_020 == 62_462
    assert round(169_148 / 383_285 * 100, 1) == 44.1


# Each unanswerable item: (document that would have to contain it, pattern that would answer it).
UNANSWERABLE_SCOPE = {
    "rw_unanswerable_brk_revenue_2019": ("berkshire_hathaway_2023_10k_statements", r"Year Ended December 31, .*2019|\b2019\b"),
    "rw_unanswerable_aapl_net_income_2020": ("apple_2023_10k_statements", r"September \d+, 2020|\b2020\b"),
    "rw_unanswerable_ti_ceo": ("ti_lm317_datasheet", r"(?i)chief executive|\bCEO\b"),
}


@pytest.mark.parametrize("item", [i for i in ITEMS if not i["answerable"]], ids=lambda i: i["id"])
def test_unanswerable_items_are_not_in_the_corpus(item):
    """The document the question is about never states the asked-for year / person."""
    doc_id, pattern = UNANSWERABLE_SCOPE[item["id"]]
    with pymupdf.open(CORPUS / f"{doc_id}.pdf") as doc:
        n = doc.page_count
    text = " ".join(_page_text(doc_id, p) for p in range(1, n + 1))
    assert not re.search(pattern, text)
