"""Grounded citations: citation integrity, numeric checks, derived claims, NLI verdicts, abstention.

The original Stage-4 cases (supported, hallucinated id, wrong page, contradicted + neutral filtered,
clean refusal, sentence window) are kept and ported to the evidence-quote schema; new cases cover
fabricated quotes, uncited claims, changed values, year-column swaps, arithmetic and malformed JSON.
NLI behaviour here is a deterministic fake -- it proves the wiring, not the model's accuracy
(the real model is exercised in tests/test_integration.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from llama_index.core.schema import NodeWithScore

from phase5_grounded_citations import (
    Citation, Claim, FaithfulnessVerifier, GroundedResponse, generate_structured_answer, normalize,
    validate_citation,
)
from rag_core import make_node

ROW_ID = "corvane:p3:table:01:row:12"
PROSE_ID = "corvane:p5:text:014"
TWO_PAGE_ID = "nimbus:p1:text:003"


def _chunks() -> list[NodeWithScore]:
    row_text = "Net income | Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238"
    row = make_node(row_text, chunk_id=ROW_ID, document_id="corvane", source_filename="c.pdf", document_version="v",
                    page_numbers=[3], page_spans=[[3, 0, len(row_text)]], content_type="table_row", chunk_index=12,
                    visible={"document": "Corvane Systems, Inc. (CRVN)", "table": "CONSOLIDATED STATEMENTS OF "
                             "OPERATIONS", "units": "presented in millions of U.S. dollars"},
                    extra={"row_label": "Net income", "row_cells": [["Years ended Dec 31, 2024", "45,103"],
                                                                    ["Years ended Dec 31, 2023", "41,238"]]})
    prose_text = ("On January 22, 2024, the Company entered into a Term Loan Facility designated TLF-2029-C. "
                  "Borrowings bear interest at Term SOFR plus 1.40% per annum.")
    prose = make_node(prose_text, chunk_id=PROSE_ID, document_id="corvane", source_filename="c.pdf",
                      document_version="v", page_numbers=[5], page_spans=[[5, 0, len(prose_text)]],
                      content_type="text", chunk_index=14,
                      visible={"document": "Corvane Systems, Inc. (CRVN)", "section": "Note 7 - Debt"})
    p1, p2 = "Overview. Project Helios cuts power by 40%.", "R&D rose 4.9% in fiscal 2024."
    two = make_node(f"{p1} {p2}", chunk_id=TWO_PAGE_ID, document_id="nimbus", source_filename="n.pdf",
                    document_version="v", page_numbers=[1, 2], page_spans=[[1, 0, len(p1)], [2, len(p1) + 1, len(p1) + 1 + len(p2)]],
                    content_type="text", chunk_index=3, visible={"document": "Nimbus Dynamics (NMBD)"})
    return [NodeWithScore(node=row, score=0.98), NodeWithScore(node=prose, score=0.91),
            NodeWithScore(node=two, score=0.9)]


class _FakeNLI:
    """Entails when the premise contains every number of the hypothesis; contradicts on 99,999; else neutral."""
    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

    def __init__(self):
        self.pairs = []

    def predict(self, pairs, show_progress_bar=False):
        import re
        self.pairs += pairs
        out = []
        for premise, hyp in pairs:
            if "Jane Doe" in hyp:
                out.append([0.2, -3.5, 4.4])
            elif "never" in hyp:
                out.append([5.2, -3.1, -2.0])
            elif all(n in premise for n in re.findall(r"\d[\d,.]*\d|\d", hyp)):
                out.append([-4.5, 3.8, 0.5])
            else:
                out.append([0.2, -3.5, 4.4])
        return out


def cite(quote, cid=ROW_ID, page=3):
    return [Citation(chunk_id=cid, page_number=page, evidence_quote=quote)]


def verify(*claims, nli=None, insufficient=False):
    v = FaithfulnessVerifier(nli_cross_encoder=nli or _FakeNLI())
    return v.verify(GroundedResponse(claims=list(claims), insufficient_evidence=insufficient), _chunks(),
                    known_ids={ROW_ID, PROSE_ID, TWO_PAGE_ID, "corvane:p4:text:001"})


GOOD = Claim(text="Corvane Systems' net income for fiscal 2023 was $41,238 million.",
             citations=cite("Years ended Dec 31, 2023: 41,238"))


# --- original cases, ported ------------------------------------------------ #
def test_supported_claim_passes():
    out = verify(GOOD)
    assert out.status == "verified" and out.answered and out.faithfulness == 1.0
    assert out.answer == "Corvane Systems' net income for fiscal 2023 was $41,238 million. [1]"
    assert out.references[0] == {"ref": 1, "chunk_id": ROW_ID, "page_number": 3,
                                 "evidence_quote": "Years ended Dec 31, 2023: 41,238"}


def test_hallucinated_chunk_id_is_rejected():
    out = verify(Claim(text=GOOD.text, citations=cite("Years ended Dec 31, 2023: 41,238", cid="corvane:p9:x")))
    assert out.status == "rejected" and not out.answered
    assert out.claims[0].status == "INVALID_CITATION" and "unknown chunk_id" in out.claims[0].reason


def test_wrong_page_number_is_rejected():
    out = verify(Claim(text=GOOD.text, citations=cite("Years ended Dec 31, 2023: 41,238", page=9)))
    assert out.claims[0].status == "INVALID_CITATION" and "page 9" in out.claims[0].reason


def test_contradicted_and_neutral_filtered_while_keeping_supported():
    contradicted = Claim(text="Corvane never borrowed under TLF-2029-C.",
                         citations=cite("designated TLF-2029-C", cid=PROSE_ID, page=5))
    neutral = Claim(text="Corvane Systems' CEO is Jane Doe.",
                    citations=cite("Borrowings bear interest at Term SOFR", cid=PROSE_ID, page=5))
    out = verify(GOOD, contradicted, neutral)
    assert out.status == "partial" and out.faithfulness == pytest.approx(1 / 3)
    assert [c.status for c in out.claims] == ["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]
    assert "41,238" in out.answer and "never" not in out.answer and "Jane Doe" not in out.answer


def test_clean_abstention():
    out = verify(insufficient=True)
    assert out.status == "abstained" and not out.answered
    assert "Insufficient evidence" in out.answer and out.references == []


def test_evidence_window_widens_quote_to_its_sentence():
    nli = _FakeNLI()
    out = verify(Claim(text="Corvane's term loan borrowings bear interest at SOFR plus 1.40%.",
                       citations=cite("Term SOFR plus 1.40%", cid=PROSE_ID, page=5)), nli=nli)
    assert out.claims[0].status == "SUPPORTED"
    premise = nli.pairs[0][0]
    assert "Borrowings bear interest at Term SOFR plus 1.40% per annum." in premise
    assert "Corvane Systems, Inc. (CRVN)" in premise and "January 22" not in premise   # one sentence only


def test_claim_detail_from_an_uncited_sentence_is_rejected():
    # The identifier is in the chunk, but not in the sentence that was actually cited.
    out = verify(Claim(text="Corvane's TLF-2029-C borrowings bear interest at SOFR plus 1.40%.",
                       citations=cite("Term SOFR plus 1.40%", cid=PROSE_ID, page=5)))
    assert out.claims[0].status == "NUMERIC_MISMATCH" and "2029" in out.claims[0].reason


# --- citation integrity ----------------------------------------------------- #
def test_fabricated_evidence_quote_fails():
    out = verify(Claim(text=GOOD.text, citations=cite("Net income was 41,238 in 2023")))
    assert out.claims[0].status == "INVALID_CITATION" and "not found" in out.claims[0].reason


def test_uncited_claim_fails():
    out = verify(Claim(text="Corvane's net income was 41,238.", citations=[]))
    assert out.claims[0].status == "UNCITED" and out.status == "rejected"


def test_existing_but_unsupplied_chunk_fails():
    out = verify(Claim(text=GOOD.text, citations=cite("anything goes here", cid="corvane:p4:text:001", page=4)))
    assert "not supplied" in out.claims[0].reason


def test_too_short_quote_fails():
    out = verify(Claim(text=GOOD.text, citations=cite("41,238")))
    assert out.claims[0].status == "INVALID_CITATION" and "shorter" in out.claims[0].reason


def test_quote_must_lie_on_the_cited_page_of_a_multi_page_chunk():
    supplied = {n.node.metadata["chunk_id"]: n.node for n in _chunks()}
    assert validate_citation(Citation(chunk_id=TWO_PAGE_ID, page_number=2, evidence_quote="R&D rose 4.9%"),
                             supplied).valid
    wrong = validate_citation(Citation(chunk_id=TWO_PAGE_ID, page_number=1, evidence_quote="R&D rose 4.9%"),
                              supplied)
    assert not wrong.valid and "not on page 1" in wrong.reason


def test_quote_normalization_is_documented_and_tolerant():
    assert normalize("  Term SOFR – “plus”  ") == 'term sofr - "plus"'
    supplied = {n.node.metadata["chunk_id"]: n.node for n in _chunks()}
    assert validate_citation(Citation(chunk_id=PROSE_ID, page_number=5,
                                      evidence_quote="borrowings  BEAR interest at term sofr"), supplied).valid


# --- numeric checks --------------------------------------------------------- #
def test_changed_financial_value_is_detected():
    out = verify(Claim(text="Corvane Systems' net income for fiscal 2023 was $41,283 million.",
                       citations=cite("Years ended Dec 31, 2023: 41,238")))
    assert out.claims[0].status == "NUMERIC_MISMATCH" and "41283" in out.claims[0].reason


def test_value_attributed_to_wrong_year_is_detected():
    out = verify(Claim(text="Corvane Systems' net income for fiscal 2023 was $45,103 million.",
                       citations=cite("Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238")))
    assert out.claims[0].status == "NUMERIC_MISMATCH" and "belongs to column" in out.claims[0].reason


def test_wrong_scale_word_is_detected():
    out = verify(Claim(text="Corvane Systems' net income for fiscal 2023 was $41,238 billion.",
                       citations=cite("Years ended Dec 31, 2023: 41,238")))
    assert out.claims[0].status == "NUMERIC_MISMATCH" and "billion" in out.claims[0].reason


def test_derived_claim_with_correct_arithmetic_passes():
    out = verify(Claim(text="Corvane's net income grew about 9.4% from 41,238 to 45,103.",
                       citations=cite("Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238"),
                       calculation="(45,103 - 41,238) / 41,238 * 100 = 9.4"))
    assert out.claims[0].status == "DERIVED"


@pytest.mark.parametrize("calc, why", [
    ("(45,103 - 41,238) / 41,238 * 100 = 12.0", "not the stated"),
    ("(45,103 - 40,000) / 40,000 * 100 = 12.8", "not in the cited evidence"),
    ("41,238 > 45,103", "comparison in calculation is false"),
    ("__import__('os')", "no numbers"),
])
def test_derived_claim_with_bad_arithmetic_fails(calc, why):
    out = verify(Claim(text="Corvane's net income grew strongly.",
                       citations=cite("Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238"),
                       calculation=calc))
    assert out.claims[0].status == "NUMERIC_MISMATCH" and why in out.claims[0].reason


def test_failed_claims_never_reappear_in_answer():
    bad = Claim(text="Corvane Systems' net income for fiscal 2023 was $99,999 million.",
                citations=cite("Years ended Dec 31, 2023: 41,238"))
    out = verify(GOOD, bad)
    assert "99,999" not in out.answer and all(r["chunk_id"] == ROW_ID for r in out.references)


# --- NLI configuration and generation failures ------------------------------- #
def test_nli_label_order_is_read_from_config_not_assumed():
    reordered = _FakeNLI()
    reordered.model = SimpleNamespace(config=SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"}))
    v = FaithfulnessVerifier(nli_cross_encoder=reordered)
    assert v.label_to_idx == {"entailment": 0, "neutral": 1, "contradiction": 2}
    with pytest.raises(ValueError):
        FaithfulnessVerifier(nli_cross_encoder=SimpleNamespace(model=SimpleNamespace(
            config=SimpleNamespace(id2label={0: "LABEL_0", 1: "LABEL_1"}))))


class _TextLLM:
    model = "fake"

    def __init__(self, text):
        self.text = text

    def complete(self, system, user):
        return self.text


@pytest.mark.parametrize("raw", ["not json at all", '{"claims": "oops"}', ""])
def test_malformed_llm_json_is_reported_not_guessed(raw):
    res = generate_structured_answer(_TextLLM(raw), "q", _chunks())
    assert res.response is None and res.error_kind == "invalid_output"


def test_fenced_json_is_accepted():
    raw = '```json\n{"claims": [], "insufficient_evidence": true}\n```'
    res = generate_structured_answer(_TextLLM(raw), "q", _chunks())
    assert res.response is not None and res.response.insufficient_evidence
