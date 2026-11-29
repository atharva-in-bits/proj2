"""Extraction regressions found on genuine public PDFs (dev split of data/real_world/SOURCES.json).

Each test pins one bug that was reproduced on a real document and fixed in phase2_structured_rag:
  * '$' / value / ')' fragment columns (Berkshire 10-K) -> negative values lost their sign
  * multi-page balance sheet (same title, same columns, next page) -> one table_id
  * borderless tables collapsed into one row of multi-line cells (Berkshire letter)
  * dot leaders in labels, units caption inside the header ("(in $ millions)")
  * merged MIN/MAX cells and label-first header rows (TI LM317 datasheet)
Skipped unless the PDFs were fetched: python scripts/fetch_real_world_corpus.py
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "real_world" / "corpus"
DEV = ["berkshire_hathaway_2023_10k_statements", "berkshire_hathaway_2023_shareholder_letter", "ti_lm317_datasheet"]

pytestmark = pytest.mark.skipif(not all((CORPUS / f"{d}.pdf").exists() for d in DEV),
                                reason="real-world PDFs not fetched (scripts/fetch_real_world_corpus.py)")


@pytest.fixture(scope="module")
def nodes():
    from conftest import topic_embedder
    from phase2_structured_rag import StructureAwareNodeParser, extract_document
    parser = StructureAwareNodeParser(topic_embedder({}))
    return {d: parser([extract_document(CORPUS / f"{d}.pdf")]) for d in DEV}


def rows(nodes, doc, label_end: str, table_contains: str = ""):
    return [n for n in nodes[doc] if n.metadata.get("content_type") == "table_row"
            and n.metadata["row_label"].endswith(label_end) and table_contains in (n.metadata.get("table") or "")]


def cells(node) -> dict[str, str]:
    return dict(node.metadata["row_cells"])


# --- Berkshire 10-K ----------------------------------------------------------------------- #
def test_fragment_columns_merged_and_parentheses_kept(nodes):
    (row,) = rows(nodes, "berkshire_hathaway_2023_10k_statements", "Investment and derivative contract gains (losses)")
    assert cells(row) == {"Year Ended December 31, 2023": "74,855", "Year Ended December 31, 2022": "(67,899)",
                          "Year Ended December 31, 2021": "78,542"}


def test_dollar_sign_joins_its_value_and_negative_stays_negative(nodes):
    (row,) = rows(nodes, "berkshire_hathaway_2023_10k_statements",
                  "Net earnings (loss) attributable to Berkshire Hathaway shareholders")
    assert cells(row)["Year Ended December 31, 2022"] == "$(22,759)"
    from phase5_grounded_citations import numbers_in
    assert numbers_in(cells(row)["Year Ended December 31, 2022"]) == [("22759", True)]


def test_balance_sheet_continues_across_pages_as_one_table(nodes):
    assets = rows(nodes, "berkshire_hathaway_2023_10k_statements", "Investments in equity securities")
    liabilities = rows(nodes, "berkshire_hathaway_2023_10k_statements", "Total liabilities")
    assert assets[0].metadata["page_numbers"] == [1] and liabilities[0].metadata["page_numbers"] == [2]
    assert assets[0].metadata["table_id"] == liabilities[0].metadata["table_id"]
    assert cells(liabilities[0]) == {"December 31, 2023": "499,208", "December 31, 2022": "466,784"}


def test_unlabelled_total_rows_become_subtotals_not_empty_labels(nodes):
    labels = [n.metadata["row_label"] for n in nodes["berkshire_hathaway_2023_10k_statements"]
              if n.metadata.get("content_type") == "table_row"]
    assert all(l.split(" > ")[-1] for l in labels)
    assert any(l.endswith("(subtotal)") for l in labels)


def test_units_caption_attached(nodes):
    (row,) = rows(nodes, "berkshire_hathaway_2023_10k_statements", "Total revenues")
    assert "in millions" in row.metadata["units"]


# --- Berkshire letter (borderless tables) ------------------------------------------------- #
def test_collapsed_borderless_table_split_into_one_row_per_year(nodes):
    perf = [n for n in nodes["berkshire_hathaway_2023_shareholder_letter"]
            if n.metadata.get("content_type") == "table_row" and "Performance" in (n.metadata.get("table") or "")]
    years = {n.metadata["row_label"]: list(cells(n).values()) for n in perf}
    assert {str(y) for y in range(1965, 2024)} <= set(years)
    assert years["1974"] == ["(48.7)", "(26.4)"]
    assert years["2008"] == ["(31.8)", "(37.0)"]
    assert years["2023"] == ["15.8", "26.3"]


def test_scorecard_dot_leaders_removed_and_units_from_header(nodes):
    (row,) = rows(nodes, "berkshire_hathaway_2023_shareholder_letter", "Railroad", "Scorecard")
    assert row.metadata["row_label"] == "Railroad"
    assert cells(row) == {"2023": "5,087", "2022": "5,946"}
    assert row.metadata["units"] == "in $ millions"


# --- TI LM317 datasheet ------------------------------------------------------------------- #
def test_label_first_header_row_names_the_columns(nodes):
    (row,) = rows(nodes, "ti_lm317_datasheet", "Storage temperature, Tstg")
    assert cells(row) == {"MIN": "−65", "MAX": "150", "UNIT": "°C"}


def test_merged_min_max_cell_split_by_word_position(nodes):
    (row,) = rows(nodes, "ti_lm317_datasheet", "Input-output voltage differential")
    assert cells(row) == {"MIN": "−0.3", "MAX": "40", "UNIT": "V"}
    from phase5_grounded_citations import numbers_in
    assert numbers_in("−0.3") == [("0.3", True)]


def test_vertically_merged_label_is_inherited_not_guessed(nodes):
    psrr = [n for n in nodes["ti_lm317_datasheet"] if n.metadata.get("content_type") == "table_row"
            and cells(n).get("PARAMETER") == "PSRR (120Hz)"]
    assert cells(psrr[0])["PARAMETER"] == "PSRR (120Hz)" and psrr[0].metadata["row_label"] == "1.5A"
    assert cells(psrr[0])["LM317 (New Chip)"] == "80" and cells(psrr[0])["LM317 (Legacy Chip)"] == "64"
    ripple = [n for n in nodes["ti_lm317_datasheet"] if n.metadata.get("content_type") == "table_row"
              and "57" in cells(n).values()]
    assert ripple and all(n.metadata["row_label"] == "Ripple rejection ratio" for n in ripple)
