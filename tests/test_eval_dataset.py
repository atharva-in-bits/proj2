"""
Data-contract tests: prove that every ground-truth answer in eval_dataset.json
actually exists in sample_10k.pdf on the page we claim.

Why: if the generator changes a number but the eval file doesn't, every RAG
score we compute later is silently wrong. These tests fail loudly instead.

Run:  python -m pytest tests/ -v
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_ROOT / "data" / "sample_10k.pdf"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_dataset.json"


def _normalize(text: str) -> str:
    """Collapse line breaks/multiple spaces so wrapped phrases still match."""
    return re.sub(r"\s+", " ", text)


@pytest.fixture(scope="module")
def page_texts() -> dict[int, str]:
    """{1-based page number: normalized text}. Loaded once per test module."""
    if not PDF_PATH.exists():
        pytest.fail(f"{PDF_PATH} missing -- run: python scripts/generate_sample_pdf.py")
    with pymupdf.open(PDF_PATH) as doc:
        return {i + 1: _normalize(page.get_text()) for i, page in enumerate(doc)}


@pytest.fixture(scope="module")
def eval_items() -> list[dict]:
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))["items"]


REQUIRED_FIELDS = {"id", "category", "user_input", "reference", "expected_pages", "key_facts"}


def test_schema_and_unique_ids(eval_items):
    assert len(eval_items) == 5
    ids = [item["id"] for item in eval_items]
    assert len(ids) == len(set(ids)), "Duplicate question ids"
    for item in eval_items:
        missing = REQUIRED_FIELDS - item.keys()
        assert not missing, f"{item.get('id')} missing fields: {missing}"


def test_key_facts_exist_on_expected_pages(eval_items, page_texts):
    for item in eval_items:
        expected_text = " ".join(page_texts[p] for p in item["expected_pages"])
        for fact in item["key_facts"]:
            assert fact in expected_text, (
                f"[{item['id']}] fact {fact!r} not found on pages {item['expected_pages']}"
            )


def test_key_facts_appear_in_reference_answer(eval_items):
    """The written reference answer must itself contain the exact facts."""
    for item in eval_items:
        for fact in item["key_facts"]:
            assert fact.lower() in item["reference"].lower(), f"[{item['id']}] reference lacks {fact!r}"


def test_distractors_are_real_traps(eval_items, page_texts):
    """A distractor only counts as a trap if it really appears in the document."""
    full_text = " ".join(page_texts.values())
    for item in eval_items:
        for d in item.get("distractors", []):
            assert d in full_text, f"[{item['id']}] distractor {d!r} is not in the PDF"
            assert d not in item["reference"], f"[{item['id']}] reference contains its own distractor {d!r}"
