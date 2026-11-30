"""Adversarial numeric and derived-claim verification.

Every test uses an NLI stub that ENTAILS everything, so a claim can only be rejected by the
deterministic checks under test (sign, currency, units, row/column/document semantics, operand
meaning). That is the point: these are the errors a small NLI model is known to miss.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from llama_index.core.schema import NodeWithScore

from phase5_grounded_citations import Citation, Claim, FaithfulnessVerifier, GroundedResponse, numbers_in
from rag_core import make_node

CORVANE = "Corvane Systems, Inc. (CRVN)"
NIMBUS = "Nimbus Dynamics, Inc. (NMBD)"
COLS = ["Years ended Dec 31, 2024", "Years ended Dec 31, 2023"]


def _row(rid: str, label: str, v2024: str, v2023: str, document: str = CORVANE, doc_id: str = "corvane"):
    text = f"{label} | {COLS[0]}: {v2024} | {COLS[1]}: {v2023}"
    return make_node(text, chunk_id=rid, document_id=doc_id, source_filename=f"{doc_id}.pdf",
                     document_version="v", page_numbers=[3], page_spans=[[3, 0, len(text)]],
                     content_type="table_row", chunk_index=0,
                     visible={"document": document, "table": "CONSOLIDATED STATEMENTS OF OPERATIONS",
                              "units": "presented in millions of U.S. dollars"},
                     extra={"row_label": label, "row_cells": [[COLS[0], v2024], [COLS[1], v2023]]})


ROWS = {
    "rev": _row("corvane:p3:table:01:row:00", "Total revenue", "161,075", "148,200"),
    "opi": _row("corvane:p3:table:01:row:05", "Operating income", "52,933", "47,100"),
    "ni": _row("corvane:p3:table:01:row:09", "Net income", "45,103", "41,238"),
    "inv": _row("corvane:p3:table:01:row:07", "Investment gains (losses)", "7,500", "(12,400)"),
    "nim_rev": _row("nimbus:p3:table:01:row:00", "Total revenue", "223,098", "201,000", NIMBUS, "nimbus"),
}
PROSE_TEXT = "Corvane employed 1,200 people at year end. Most of them work in Austin."
PROSE = make_node(PROSE_TEXT, chunk_id="corvane:p1:text:002", document_id="corvane", source_filename="corvane.pdf",
                  document_version="v", page_numbers=[1], page_spans=[[1, 0, len(PROSE_TEXT)]], content_type="text",
                  chunk_index=2, visible={"document": CORVANE, "section": "Item 1 - Business"})
RETRIEVED = [NodeWithScore(node=n, score=1.0) for n in [*ROWS.values(), PROSE]]


class _AlwaysEntails:
    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

    def predict(self, pairs, show_progress_bar=False):
        return [[-5.0, 5.0, -5.0] for _ in pairs]


VERIFIER = FaithfulnessVerifier(nli_cross_encoder=_AlwaysEntails())


def cite(key: str, quote: str) -> Citation:
    node = PROSE if key == "prose" else ROWS[key]
    return Citation(chunk_id=node.metadata["chunk_id"], page_number=node.metadata["page_numbers"][0],
                    evidence_quote=quote)


def verdict(text: str, *citations: Citation, calculation: str | None = None):
    out = VERIFIER.verify(GroundedResponse(claims=[Claim(text=text, citations=list(citations),
                                                         calculation=calculation)]), RETRIEVED)
    return out.claims[0]


# --------------------------------------------------------------------------- #
# Signs and accounting parentheses
# --------------------------------------------------------------------------- #
def test_parentheses_and_unicode_minus_parse_as_negative():
    assert numbers_in("(12,400)") == [("12400", True)]
    assert numbers_in("−0.3 and –40 and -7") == [("0.3", True), ("40", True), ("7", True)]
    assert numbers_in("$(22,759)") == [("22759", True)]
    assert numbers_in("(see Note 7) 41,238") == [("7", False), ("41238", False)]


def test_negative_evidence_value_stated_as_positive_is_rejected():
    v = verdict("Corvane's investment gains in 2023 were 12,400 million.", cite("inv", "Years ended Dec 31, 2023: (12,400)"))
    assert v.status == "NUMERIC_MISMATCH" and "negative" in v.reason


def test_quote_without_the_parentheses_cannot_hide_the_sign():
    """The model drops the closing parenthesis; the quote still matches verbatim (it is a substring),
    and the premise is widened to the whole cell, so the sign is not lost."""
    v = verdict("Corvane's investment gains in 2023 were 12,400 million.", cite("inv", "Years ended Dec 31, 2023: (12,400"))
    assert v.status == "NUMERIC_MISMATCH" and "negative" in v.reason


@pytest.mark.parametrize("text", [
    "Corvane recorded investment losses of 12,400 million in 2023.",
    "Corvane's investment gains (losses) in 2023 were (12,400) million.",
    "Corvane's investment result in 2023 was -12,400 million.",
])
def test_negative_value_stated_with_sign_or_in_words_passes(text):
    assert verdict(text, cite("inv", "Years ended Dec 31, 2023: (12,400)")).status == "SUPPORTED"


def test_positive_evidence_value_stated_as_negative_is_rejected():
    v = verdict("Corvane's net income in 2023 was -41,238 million.", cite("ni", "Years ended Dec 31, 2023: 41,238"))
    assert v.status == "NUMERIC_MISMATCH" and "negative" in v.reason


# --------------------------------------------------------------------------- #
# Units, currency, period
# --------------------------------------------------------------------------- #
def test_wrong_scale_is_rejected():
    v = verdict("Corvane's net income in 2024 was 45,103 billion.", cite("ni", "Years ended Dec 31, 2024: 45,103"))
    assert v.status == "NUMERIC_MISMATCH" and "billion" in v.reason


def test_wrong_currency_is_rejected():
    v = verdict("Corvane's net income in 2024 was €45,103 million.", cite("ni", "Years ended Dec 31, 2024: 45,103"))
    assert v.status == "NUMERIC_MISMATCH" and "currency" in v.reason


def test_matching_currency_passes():
    assert verdict("Corvane's net income in 2024 was $45,103 million.",
                   cite("ni", "Years ended Dec 31, 2024: 45,103")).status == "SUPPORTED"


def test_value_from_the_other_year_column_is_rejected():
    v = verdict("Corvane's net income in 2024 was 41,238 million.",
                cite("ni", "Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238"))
    assert v.status == "NUMERIC_MISMATCH" and "column" in v.reason


# --------------------------------------------------------------------------- #
# Metric semantics of direct claims
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, key, quote", [
    ("Corvane's operating income in 2024 was 45,103 million.", "ni", "Years ended Dec 31, 2024: 45,103"),
    ("Corvane's net income in 2024 was 52,933 million.", "opi", "Years ended Dec 31, 2024: 52,933"),
    ("Corvane's profit in 2024 was 161,075 million.", "rev", "Years ended Dec 31, 2024: 161,075"),
    ("Corvane's revenue in 2024 was 45,103 million.", "ni", "Years ended Dec 31, 2024: 45,103"),
])
def test_value_from_a_different_metric_row_is_rejected(text, key, quote):
    v = verdict(text, cite(key, quote))
    assert v.status == "NUMERIC_MISMATCH" and "does not name" in v.reason


@pytest.mark.parametrize("text, key, quote", [
    ("Corvane's earnings in 2024 were 45,103 million.", "ni", "Years ended Dec 31, 2024: 45,103"),   # generic word
    ("Corvane's net earnings in 2024 were 45,103 million.", "ni", "Years ended Dec 31, 2024: 45,103"),  # synonym
    ("Corvane's sales in 2024 were 161,075 million.", "rev", "Years ended Dec 31, 2024: 161,075"),
])
def test_synonyms_and_generic_words_for_the_right_metric_pass(text, key, quote):
    assert verdict(text, cite(key, quote)).status == "SUPPORTED"


# --------------------------------------------------------------------------- #
# Derived claims: correct arithmetic is NOT enough
# --------------------------------------------------------------------------- #
REV24 = "Years ended Dec 31, 2024: 161,075"
OPI24 = "Years ended Dec 31, 2024: 52,933"
NI24, NI23 = "Years ended Dec 31, 2024: 45,103", "Years ended Dec 31, 2023: 41,238"


def test_correct_operating_margin_is_derived():
    v = verdict("Corvane's operating margin in 2024 was 32.9%.", cite("opi", OPI24), cite("rev", REV24),
                calculation="52,933 / 161,075 * 100 = 32.9")
    assert v.status == "DERIVED"


def test_net_margin_computed_from_operating_income_is_rejected():
    """Arithmetic is right and both numbers are in the evidence -- but 52,933 is OPERATING income."""
    v = verdict("Corvane's net margin in 2024 was 32.9%.", cite("opi", OPI24), cite("rev", REV24),
                calculation="52,933 / 161,075 * 100 = 32.9")
    assert v.status == "NUMERIC_MISMATCH" and "Operating income" in v.reason


def test_correct_net_margin_is_derived():
    v = verdict("Corvane's net margin in 2024 was 28.0%.", cite("ni", NI24), cite("rev", REV24),
                calculation="45,103 / 161,075 * 100 = 28.0")
    assert v.status == "DERIVED"


@pytest.mark.parametrize("reported,calculation,status", [
    ("0.28%", "45,103 / 161,075 = 0.28", "NUMERIC_MISMATCH"),
    (".28 percent", "45,103 / 161,075 = .28", "NUMERIC_MISMATCH"),
    ("28.0%", "45,103 / 161,075 = 0.28", "DERIVED"),
    ("28.0 percent", "45,103 / 161,075 = 28.0%", "DERIVED"),
    ("28.0%", "100 * 45,103 / 161,075 = 28.0", "DERIVED"),
    ("28.0%", "(45,103 / 161,075) * 100 = 28.0%", "DERIVED"),
    ("0.28%", "45,103 / 161,075 = 0.28%", "NUMERIC_MISMATCH"),
    ("-28.0%", "45,103 / 161,075 * 100 = 28.0", "NUMERIC_MISMATCH"),
    ("45,103%", "45,103 / 161,075 * 100 = 28.0", "NUMERIC_MISMATCH"),
])
def test_derived_percentage_matches_the_unrounded_ratio(reported, calculation, status):
    v = verdict(f"Corvane's net margin in 2024 was {reported}.", cite("ni", NI24), cite("rev", REV24),
                calculation=calculation)
    assert v.status == status


def test_genuine_percentage_below_one_is_supported():
    from phase5_grounded_citations import check_calculation
    assert check_calculation("Net margin was 0.28%.", "28 / 10,000 = 0.0028", "28 and 10,000") is None


def test_growth_uses_the_prior_year_column():
    v = verdict("Corvane's net income grew 9.4% in 2024.", cite("ni", f"{NI24} | {NI23}"),
                calculation="(45,103 - 41,238) / 41,238 * 100 = 9.4")
    assert v.status == "DERIVED"


def test_growth_attributed_to_the_wrong_years_is_rejected():
    """Claims the 2023 growth, but the operands are the 2024 and 2023 columns (2024 growth)."""
    v = verdict("Corvane's net income grew 9.4% in 2023.", cite("ni", f"{NI24} | {NI23}"),
                calculation="(45,103 - 41,238) / 41,238 * 100 = 9.4")
    assert v.status == "NUMERIC_MISMATCH" and "column" in v.reason


def test_growth_of_one_metric_computed_from_another_is_rejected():
    v = verdict("Corvane's revenue grew 9.4% in 2024.", cite("ni", f"{NI24} | {NI23}"),
                calculation="(45,103 - 41,238) / 41,238 * 100 = 9.4")
    assert v.status == "NUMERIC_MISMATCH"


def test_negative_operand_used_as_positive_is_rejected():
    """2023 was a LOSS of 12,400; treating it as +12,400 gives a plausible but wrong 'decline'."""
    v = verdict("Corvane's investment gains fell by 4,900 million in 2024.",
                cite("inv", "Years ended Dec 31, 2024: 7,500 | Years ended Dec 31, 2023: (12,400)"),
                calculation="7,500 - 12,400 = -4,900")
    assert v.status == "NUMERIC_MISMATCH" and "negative in the evidence" in v.reason


def test_negative_operand_used_with_its_sign_is_derived():
    v = verdict("Corvane's investment gains improved by 19,900 million in 2024.",
                cite("inv", "Years ended Dec 31, 2024: 7,500 | Years ended Dec 31, 2023: (12,400)"),
                calculation="7,500 - -12,400 = 19,900")
    assert v.status == "DERIVED"


def test_positive_operand_used_as_negative_is_rejected():
    v = verdict("Corvane's net income changed by 86,341 million in 2024.", cite("ni", f"{NI24} | {NI23}"),
                calculation="45,103 - -41,238 = 86,341")
    assert v.status == "NUMERIC_MISMATCH" and "used as negative" in v.reason


def test_operand_from_another_company_is_rejected():
    v = verdict("Corvane's revenue grew 38.5% from 161,075 to 223,098.", cite("rev", REV24),
                cite("nim_rev", "Years ended Dec 31, 2024: 223,098"),
                calculation="(223,098 - 161,075) / 161,075 * 100 = 38.5")
    assert v.status == "NUMERIC_MISMATCH" and "Nimbus" in v.reason


def test_cross_company_comparison_naming_both_is_derived():
    v = verdict("In 2024 Nimbus Dynamics' revenue exceeded Corvane Systems' revenue.",
                cite("nim_rev", "Years ended Dec 31, 2024: 223,098"), cite("rev", REV24),
                calculation="223,098 > 161,075")
    assert v.status == "DERIVED"


def test_operand_whose_meaning_cannot_be_established_is_flagged():
    """1,200 occurs only in a sentence that names no financial metric."""
    v = verdict("Corvane's revenue per employee in 2024 was 134.2 million.", cite("rev", REV24),
                cite("prose", "Corvane employed 1,200 people at year end."),
                calculation="161,075 / 1,200 = 134.2")
    assert v.status == "UNSUPPORTED" and "names no financial metric" in v.reason


def test_derived_claim_with_wrong_currency_is_rejected():
    v = verdict("Corvane's net income grew by €3,865 million in 2024.", cite("ni", f"{NI24} | {NI23}"),
                calculation="45,103 - 41,238 = 3,865")
    assert v.status == "NUMERIC_MISMATCH" and "currency" in v.reason


@pytest.mark.parametrize("unit", ["%", " percent", " percentage points", " basis points"])
def test_currency_value_cannot_be_relabelled_as_rate(unit):
    claim = f"Corvane's net income in 2024 was 45,103{unit}."
    assert verdict(claim, cite("ni", NI24)).status == "NUMERIC_MISMATCH"


def test_prior_year_income_cannot_be_used_for_current_year_margin():
    v = verdict("Corvane's net margin in 2024 was 25.6%.", cite("ni", NI23), cite("rev", REV24),
                calculation="41,238 / 161,075 * 100 = 25.6")
    assert v.status == "NUMERIC_MISMATCH"


@pytest.mark.parametrize("relation,status", [("exceeded", "NUMERIC_MISMATCH"), ("was lower than", "DERIVED")])
def test_comparison_direction_follows_the_named_companies(relation, status):
    v = verdict(f"In 2024 Corvane Systems' revenue {relation} Nimbus Dynamics' revenue.",
                cite("nim_rev", "Years ended Dec 31, 2024: 223,098"), cite("rev", REV24),
                calculation="223,098 > 161,075")
    assert v.status == status


@pytest.mark.parametrize("year_a,year_b,status", [(2024, 2023, "DERIVED"), (2023, 2024, "NUMERIC_MISMATCH")])
def test_comparison_binds_years_to_each_side(year_a, year_b, status):
    v = verdict(f"Corvane's {year_a} net income exceeded its {year_b} net income.",
                cite("ni", f"{NI24} | {NI23}"), calculation="41,238 < 45,103")
    assert v.status == status


@pytest.mark.parametrize("unit,status", [("percent", "SUPPORTED"), ("basis points", "NUMERIC_MISMATCH")])
def test_verifier_preserves_the_percentage_unit_in_a_table(unit, status):
    row = _row("corvane:p3:margin", "Operating margin", "12%", "11%")
    quote = "Years ended Dec 31, 2024: 12%"
    citation = Citation(chunk_id=row.metadata["chunk_id"], page_number=3, evidence_quote=quote)
    response = GroundedResponse(claims=[Claim(text=f"Corvane's operating margin in 2024 was 12 {unit}.",
                                              citations=[citation])])
    assert VERIFIER.verify(response, [NodeWithScore(node=row)]).claims[0].status == status


def test_merged_multi_value_table_cell_blocks_year_attribution():
    row = make_node("Total liabilities | September 30, 2023: $352,583 $352,755", chunk_id="apple:p3:table:02:row:01",
                    document_id="apple_2023_10k_statements", source_filename="a.pdf", document_version="v",
                    page_numbers=[3], page_spans=[[3, 0, 59]], content_type="table_row", chunk_index=1,
                    visible={"document": "Apple Inc.", "units": "(In millions)"},
                    extra={"row_label": "Total liabilities", "row_cells": [["September 30, 2023", "$352,583 $352,755"]]})
    citation = Citation(chunk_id=row.metadata["chunk_id"], page_number=3,
                        evidence_quote="September 30, 2023: $352,583 $352,755")
    response = GroundedResponse(claims=[Claim(text="Apple's total liabilities in 2023 were $352,755 million.",
                                              citations=[citation])])
    v = VERIFIER.verify(response, [NodeWithScore(node=row)]).claims[0]
    assert v.status == "UNSUPPORTED" and "year attribution" in v.reason


def test_negative_derived_result_cannot_be_claimed_as_positive_growth():
    v = verdict("Corvane's net income grew by 3,865 million in 2024.", cite("ni", f"{NI24} | {NI23}"),
                calculation="41,238 - 45,103 = -3,865")
    assert v.status == "NUMERIC_MISMATCH" and "negative" in v.reason
