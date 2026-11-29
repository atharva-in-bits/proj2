"""Data-contract tests for eval v3 (= v2 + derived, cross-section, citation-sensitive, identifier, unanswerable).

Same guarantees as v2: every key fact is on the expected page(s). Derived facts are computed
answers and must NOT be verbatim in the corpus (otherwise they would not test arithmetic),
but must be reproducible from the key facts.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent
V2 = json.loads((ROOT / "data" / "eval_dataset_v2.json").read_text(encoding="utf-8"))
V3 = json.loads((ROOT / "data" / "eval_dataset_v3.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corpus() -> dict[str, dict[int, str]]:
    out = {}
    for d in V3["corpus"]:
        with pymupdf.open(ROOT / "data" / "corpus" / f"{d}.pdf") as doc:
            out[d] = {i + 1: re.sub(r"\s+", " ", p.get_text()) for i, p in enumerate(doc)}
    return out


def test_v3_extends_v2_without_changing_it():
    assert V3["items"][:len(V2["items"])] == V2["items"]
    ids = [i["id"] for i in V3["items"]]
    assert len(ids) == len(set(ids))


def test_key_facts_on_expected_pages(corpus):
    for i in V3["items"]:
        if not i["answerable"]:
            continue
        text = " ".join(corpus[d][p] for d in i["expected_docs"] for p in i["expected_pages"])
        for fact in i["key_facts"]:
            assert fact in text, f"[{i['id']}] {fact!r} not on {i['expected_pages']}"


def test_derived_facts_are_computed_not_copied(corpus):
    full = " ".join(t for pages in corpus.values() for t in pages.values())
    derived = [i for i in V3["items"] if i.get("derived_facts")]
    assert len(derived) >= 2
    for i in derived:
        for fact in i["derived_facts"]:
            assert fact not in full, f"[{i['id']}] derived fact {fact!r} appears verbatim in the corpus"
    margin = next(i for i in derived if i["id"] == "derived_crvn_operating_margin_2024")
    op, rev = (int(x.replace(",", "")) for x in margin["key_facts"])
    assert margin["derived_facts"] == [f"{op / rev * 100:.1f}%"]


def test_new_unanswerable_item_has_nothing_to_find(corpus):
    full = " ".join(t for pages in corpus.values() for t in pages.values()).lower()
    assert "third quarter" not in full and " q3 " not in full
