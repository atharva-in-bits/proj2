"""
Deterministic 2-page financial PDF used by the test suite.

Page 1: running header/footer, a level-1 heading, a bold-lead sub-heading paragraph,
        a units caption, a ruled table (2 fiscal years, a group row, a negative value
        in parentheses), and a footnote below the table.
Page 2: the same running header, a technical section with exact identifiers.

Every string asserted by the tests is defined here, so tests and fixture cannot drift.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

HEADER = "Acme Analytics Corp. (ACME)  |  Form 10-K  |  Fiscal Year 2024"
TITLE = "CONSOLIDATED STATEMENTS OF OPERATIONS (in millions)"
COLUMNS = ["FY2024", "FY2023"]
ROWS = [  # (label, values, bold)
    ("Revenue:", None, True),
    ("Widget licensing", ["100", "85"], False),
    ("Cloud services", ["40", "30"], False),
    ("Total revenue", ["140", "115"], True),
    ("Operating income", ["25", "17"], True),
    ("Net loss", ["(12)", "4"], False),
]
REVENUE_PARAGRAPH = ("Total revenue grew to $140 million in fiscal 2024. Widget demand stayed strong across "
                     "all regions. The board approved a new dividend policy.")
FOOTNOTE = "(1) Net loss in fiscal 2024 reflects a one-time impairment of the Orion data platform."
TECH_PARAGRAPH = ("Clients on release v2.1.0 may see ERR_CONNECTION_RESET when the gateway returns HTTP-429. "
                  "The platform is certified under ISO-27001. Retries use exponential backoff.")

MARGIN = 54


def _text(page, x, y, s, size=9.5, bold=False):
    page.insert_text((x, y), s, fontsize=size, fontname="hebo" if bold else "helv")


def _chrome(page, page_no):
    _text(page, MARGIN, 30, HEADER, size=7)
    _text(page, 280, 770, f"Page {page_no}", size=7)


def build(path: Path) -> Path:
    doc = pymupdf.open()
    w, h = pymupdf.paper_size("letter")

    p1 = doc.new_page(width=w, height=h)
    _chrome(p1, 1)
    _text(p1, MARGIN, 80, "Item 7. Management's Discussion and Analysis", size=12, bold=True)
    # Bold lead line drawn just above its paragraph: PyMuPDF groups both into one text block,
    # which the parser must read as sub-heading "Revenue" + body.
    _text(p1, MARGIN, 100, "Revenue", bold=True)
    p1.insert_textbox(pymupdf.Rect(MARGIN, 103, w - MARGIN, 150), REVENUE_PARAGRAPH, fontsize=9.5, fontname="helv")
    _text(p1, MARGIN, 170, "Amounts below are presented in millions of U.S. dollars.", size=8.5)
    _text(p1, MARGIN, 195, TITLE, size=10.5, bold=True)

    # Ruled table: full grid so PyMuPDF's line-based table finder detects it.
    left, right, label_w, row_h, top = MARGIN, w - MARGIN, 260, 16, 205
    col_x = [left, left + label_w, left + label_w + (right - left - label_w) / 2, right]
    n_rows = len(ROWS) + 1
    for i in range(n_rows + 1):
        p1.draw_line((left, top + i * row_h), (right, top + i * row_h), width=0.5)
    for x in col_x:
        p1.draw_line((x, top), (x, top + n_rows * row_h), width=0.5)
    for j, c in enumerate(COLUMNS):
        _text(p1, col_x[j + 1] + 4, top + 12, c, size=8.5, bold=True)
    for i, (label, values, bold) in enumerate(ROWS, start=1):
        y = top + i * row_h + 12
        _text(p1, left + 4, y, label, size=8.5, bold=bold)
        for j, v in enumerate(values or []):
            _text(p1, col_x[j + 1] + 4, y, v, size=8.5, bold=bold)
    _text(p1, MARGIN, top + n_rows * row_h + 20, FOOTNOTE, size=7.5)

    p2 = doc.new_page(width=w, height=h)
    _chrome(p2, 2)
    _text(p2, MARGIN, 80, "Item 9. Technical Appendix", size=12, bold=True)
    p2.insert_textbox(pymupdf.Rect(MARGIN, 90, w - MARGIN, 160), TECH_PARAGRAPH, fontsize=9.5, fontname="helv")

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path, deflate=True, garbage=4, no_new_id=True)
    doc.close()
    return path


if __name__ == "__main__":
    print(build(Path(__file__).with_name("acme_10k_fixture.pdf")))
