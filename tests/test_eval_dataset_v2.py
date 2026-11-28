"""
Data-contract tests for the 4-company corpus and eval_dataset_v2.json.

Proves that:
  1. every key fact exists in the expected document(s) on the expected page(s);
  2. every exact figure we grade on is UNIQUE to its company -- otherwise an answer
     taken from the wrong company could still be scored as correct;
  3. distractors are real traps (present in the corpus, absent from the reference);
  4. unanswerable questions really have nothing to find.

Run:  python -m pytest tests/ -v
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_dataset_v2.json"

# Categories whose key facts are exact figures that must not exist in another company's filing
UNIQUE_FIGURE_CATEGORIES = {"table_exact", "table_multicolumn", "table_section", "paraphrase"}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text)


@pytest.fixture(scope="module")
def eval_data() -> dict:
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corpus(eval_data) -> dict[str, dict[int, str]]:
    """{doc_id: {page_no: normalized text}}."""
    docs = {}
    for doc_id in eval_data["corpus"]:
        path = CORPUS_DIR / f"{doc_id}.pdf"
        if not path.exists():
            pytest.fail(f"{path} missing -- run: python scripts/generate_sample_pdf.py")
        with pymupdf.open(path) as doc:
            docs[doc_id] = {i + 1: _normalize(p.get_text()) for i, p in enumerate(doc)}
    return docs


def _text(corpus, docs, pages=None) -> str:
    return " ".join(t for d in docs for p, t in corpus[d].items() if pages is None or p in pages)


def test_schema(eval_data):
    items = eval_data["items"]
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    required = {"id", "category", "user_input", "reference", "expected_docs", "expected_pages",
                "key_facts", "distractors", "answerable"}
    for i in items:
        assert not required - i.keys(), f"{i['id']} missing {required - i.keys()}"
        assert set(i["expected_docs"]) <= set(eval_data["corpus"]), f"{i['id']} unknown doc"


def test_key_facts_on_expected_pages(eval_data, corpus):
    for i in (x for x in eval_data["items"] if x["answerable"]):
        text = _text(corpus, i["expected_docs"], set(i["expected_pages"]))
        for fact in i["key_facts"]:
            assert fact in text, f"[{i['id']}] {fact!r} not on {i['expected_docs']} p{i['expected_pages']}"


def test_key_facts_in_reference(eval_data):
    for i in eval_data["items"]:
        for fact in i["key_facts"]:
            assert fact.lower() in i["reference"].lower(), f"[{i['id']}] reference lacks {fact!r}"


def test_graded_figures_are_unique_to_their_company(eval_data, corpus):
    for i in eval_data["items"]:
        if i["category"] not in UNIQUE_FIGURE_CATEGORIES:
            continue
        others = [d for d in corpus if d not in i["expected_docs"]]
        other_text = _text(corpus, others)
        for fact in i["key_facts"]:
            assert fact not in other_text, (
                f"[{i['id']}] {fact!r} also appears in another company's filing -- grading would be ambiguous")


def test_distractors_are_real_traps(eval_data, corpus):
    full = _text(corpus, list(corpus))
    for i in eval_data["items"]:
        for d in i["distractors"]:
            assert d in full, f"[{i['id']}] distractor {d!r} not in corpus"
            assert d not in i["reference"], f"[{i['id']}] reference contains its own distractor {d!r}"


def test_unanswerable_items_are_well_formed(eval_data, corpus):
    unanswerable = [i for i in eval_data["items"] if not i["answerable"]]
    assert len(unanswerable) >= 3
    full = _text(corpus, list(corpus)).lower()
    for i in unanswerable:
        assert i["key_facts"] == [], f"[{i['id']}] unanswerable item must have no key facts"
    # Spot-check that the "missing" information really is missing
    assert "fiscal 2021" not in full and "2021:" not in full
    assert "chief executive" not in full and " ceo" not in full
    assert "commercial paper bears" not in full and "commercial paper program" not in full
