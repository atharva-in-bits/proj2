"""
Generate a synthetic CORPUS of 10-K-style financial PDFs for RAG evaluation.

Four fictional companies share one 10-K template, so many chunks look nearly
identical across documents ("Total net revenue | ...") -- the realistic situation
where retrieval must tell companies, years and sections apart.

Each document is deliberately hostile to naive RAG:
  * Multi-column tables: the SAME line item has a different value per year.
  * "Term debt" / "Marketable securities" appear under BOTH current and non-current.
  * Exact identifiers (TLF-2031-B, SEG-SVC-02, Form 8-K) buried in small-font notes.
  * Repeating page headers/footers.
  * Narrative ROUNDS numbers ($383.3 billion) while tables hold exact figures.

All companies are fictional. Nimbus Dynamics keeps the exact numbers of the
original single-document version, so data/eval_dataset.json (v1) stays valid.

Run:  python scripts/generate_sample_pdf.py
Out:  data/corpus/*.pdf   (+ data/sample_10k.pdf = Nimbus, for the v1 eval)
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
LEGACY_PATH = PROJECT_ROOT / "data" / "sample_10k.pdf"     # Nimbus only, used by eval v1

PAGE_W, PAGE_H = pymupdf.paper_size("letter")  # 612 x 792 points
MARGIN = 54
BODY_FONT, BOLD_FONT = "helv", "hebo"          # built-in Helvetica / Helvetica-Bold
GREY = (0.45, 0.45, 0.45)
SHADE = (0.93, 0.94, 0.96)

ASSET_KEYS = ("cash", "mkt_sec_current", "receivables", "inventories", "other_current_assets",
              "mkt_sec_noncurrent", "ppe", "other_noncurrent_assets")
LIABILITY_KEYS = ("accounts_payable", "deferred_revenue", "commercial_paper", "term_debt_current",
                  "other_current_liabilities", "term_debt_noncurrent", "other_noncurrent_liabilities")

# --------------------------------------------------------------------------- #
# Nimbus Dynamics: the original hand-typed numbers ($ millions)
# --------------------------------------------------------------------------- #
NIMBUS_IS = {  # tuple order = (current FY, prior FY, FY before that)
    "products": (294_866, 289_512, 284_100),
    "services": (88_419, 76_305, 68_040),
    "cost_of_sales": (206_355, 199_410, 194_620),
    "rnd": (31_370, 29_915, 26_251),
    "sga": (26_094, 24_932, 25_094),
    "other_income": (-565, 1_212, -334),
    "tax": (16_741, 18_560, 19_300),
    "diluted_shares": (15_526, 15_600, 15_700),
}
NIMBUS_BS = {  # tuple order = (current FY end, prior FY end)
    "cash": (29_943, 29_965),
    "mkt_sec_current": (35_228, 31_590),
    "receivables": (33_410, 29_508),
    "inventories": (7_286, 6_331),
    "other_current_assets": (14_287, 14_695),
    "mkt_sec_noncurrent": (91_479, 100_544),
    "ppe": (45_680, 43_715),
    "other_noncurrent_assets": (74_834, 64_758),
    "accounts_payable": (68_960, 62_611),
    "deferred_revenue": (8_249, 8_061),
    "commercial_paper": (9_967, 5_985),
    "term_debt_current": (10_912, 9_822),
    "other_current_liabilities": (78_304, 58_829),
    "term_debt_noncurrent": (85_750, 95_281),
    "other_noncurrent_liabilities": (45_888, 49_848),
}


def derive_financials(scale: float, seed: str) -> tuple[dict, dict]:
    """
    Build a different-but-plausible company by scaling Nimbus's line items.
    Each line gets one random factor (keeps its year-over-year trend) plus small
    per-year jitter. Seeded by ticker, so every run produces identical PDFs.
    Liabilities are scaled DOWN slightly so equity always stays positive.
    """
    rng = random.Random(seed)

    def scaled(values, lo, hi, jitter):
        factor = scale * rng.uniform(lo, hi)
        return tuple(round(v * factor * rng.uniform(1 - jitter, 1 + jitter)) for v in values)

    inc = {k: scaled(v, 0.90, 1.10, 0.03) for k, v in NIMBUS_IS.items()}
    bs = {}
    for k, v in NIMBUS_BS.items():
        lo, hi = (0.94, 1.06) if k in ASSET_KEYS else (0.86, 0.98)
        bs[k] = scaled(v, lo, hi, 0.02)
    return inc, bs


# --------------------------------------------------------------------------- #
# Company profiles -- everything that differs between documents
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Company:
    name: str
    ticker: str
    slug: str
    fy_cols: tuple[str, str, str]          # income-statement column dates (current first)
    fy_end: str                            # long form of the current fiscal year end
    commission_no: str
    business: str
    countries: int
    subscription: str
    growth_product: str
    legacy_product: str
    product_lines: str
    project: str
    project_desc: str
    project_goal: str
    project_rnd_driver: str
    foundry_pct: int
    foundry_location: str
    partners_pct: int
    facility_code: str
    facility_amount: int
    facility_spread: str
    facility_signed: str
    facility_maturity: str
    redeemed_notes: str
    leverage_cap: str
    seg_products: str
    seg_services: str
    lit_ref: str
    lit_claim: str
    eu_ruling: str
    eu_levy: int
    acq_target: str
    acq_amount: int
    acq_filed: str
    acq_desc: str
    tax_reason_down: str
    inc_inputs: dict = field(hash=False, compare=False, repr=False, default_factory=dict)
    bs_inputs: dict = field(hash=False, compare=False, repr=False, default_factory=dict)

    @property
    def doc_id(self) -> str:
        """File stem; also what the LLM sees as the source label."""
        return f"{self.slug}_{self.ticker}_10k"

    @property
    def acq_short(self) -> str:
        """'Arcturus Photonics Ltd.' -> 'Arcturus Photonics'."""
        return re.sub(r"\s+(Ltd\.|Inc\.|GmbH|Corp\.)$", "", self.acq_target)

    @property
    def header(self) -> str:
        return f"{self.name} ({self.ticker})  |  Form 10-K  |  Fiscal Year Ended {self.fy_end}"


def _company(scale: float | None, **kw) -> Company:
    if scale is None:
        inc, bs = NIMBUS_IS, NIMBUS_BS
    else:
        inc, bs = derive_financials(scale, kw["ticker"])
    return Company(inc_inputs=inc, bs_inputs=bs, **kw)


COMPANIES: list[Company] = [
    _company(
        None, name="Nimbus Dynamics, Inc.", ticker="NMBD", slug="nimbus_dynamics",
        fy_cols=("Sep 28, 2024", "Sep 30, 2023", "Sep 24, 2022"), fy_end="September 28, 2024",
        commission_no="001-90412",
        business="designs, manufactures and markets edge-computing hardware, industrial sensor platforms and "
                 "a portfolio of subscription cloud services sold to manufacturers, utilities and logistics operators",
        countries=40, subscription="our FleetSense monitoring subscriptions",
        growth_product="the Atlas-series industrial sensors", legacy_product="legacy NX-200 gateways",
        product_lines="NX-series and Atlas-series products",
        project="Project Helios",
        project_desc="a multi-year program to develop an in-house AI inference accelerator for our edge gateways",
        project_goal="reduce per-device inference power consumption by 40% by fiscal 2027 and to eliminate our "
                     "dependence on third-party GPU suppliers for the NX-series gateway line",
        project_rnd_driver="silicon tape-out costs",
        foundry_pct=62, foundry_location="Hsinchu, Taiwan", partners_pct=31,
        facility_code="TLF-2031-B", facility_amount=5_500, facility_spread="1.15%",
        facility_signed="March 15, 2024", facility_maturity="March 15, 2031",
        redeemed_notes="3.45% Senior Notes, Series 2025-A", leverage_cap="3.25 to 1.00",
        seg_products="SEG-PRD-01", seg_services="SEG-SVC-02",
        lit_ref="LIT-2023-0442", lit_claim="a group of distributors alleges breach of exclusivity terms",
        eu_ruling="EU-DSL-2024/117", eu_levy=1_184,
        acq_target="Arcturus Photonics Ltd.", acq_amount=2_750, acq_filed="November 4, 2024",
        acq_desc="develops silicon-photonics interconnects that the Company intends to integrate into future "
                 "Project Helios accelerators",
        tax_reason_down="a one-time tax benefit of $1,420 million recognized upon the favorable resolution of a "
                        "multi-year foreign tax audit",
    ),
    _company(
        0.42, name="Corvane Systems, Inc.", ticker="CRVN", slug="corvane_systems",
        fy_cols=("Dec 31, 2024", "Dec 31, 2023", "Dec 31, 2022"), fy_end="December 31, 2024",
        commission_no="001-77305",
        business="designs and sells motion controllers, robotic work-cell software and remote maintenance "
                 "services to automotive, electronics and food-processing manufacturers",
        countries=28, subscription="our CellGuard predictive-maintenance subscriptions",
        growth_product="the Vector-7 motion controllers", legacy_product="legacy RC-40 controllers",
        product_lines="Vector-series and RC-series controllers",
        project="Project Meridian",
        project_desc="a program to rebuild our controller firmware on a single real-time operating system",
        project_goal="cut controller boot time to under 2 seconds by fiscal 2026 and to consolidate three "
                     "separate firmware stacks into one",
        project_rnd_driver="firmware re-platforming costs",
        foundry_pct=48, foundry_location="Dresden, Germany", partners_pct=24,
        facility_code="TLF-2029-C", facility_amount=3_250, facility_spread="1.40%",
        facility_signed="January 22, 2024", facility_maturity="June 30, 2029",
        redeemed_notes="4.10% Senior Notes, Series 2024-B", leverage_cap="3.50 to 1.00",
        seg_products="SEG-CTL-01", seg_services="SEG-SUB-02",
        lit_ref="LIT-2024-0117", lit_claim="a former supplier alleges unpaid tooling costs",
        eu_ruling="EU-DSL-2024/093", eu_levy=612,
        acq_target="Brightwater Optics Ltd.", acq_amount=1_180, acq_filed="February 11, 2025",
        acq_desc="develops machine-vision cameras that the Company intends to bundle with future "
                 "Project Meridian controllers",
        tax_reason_down="the release of a $310 million valuation allowance on research tax credits",
    ),
    _company(
        0.65, name="Halberd Semiconductor Corp.", ticker="HLBD", slug="halberd_semiconductor",
        fy_cols=("Dec 31, 2024", "Dec 31, 2023", "Dec 31, 2022"), fy_end="December 31, 2024",
        commission_no="001-62018",
        business="designs and manufactures power semiconductors, gate drivers and design-licensing services "
                 "for automotive, solar-inverter and data-center power customers",
        countries=33, subscription="our design-licensing and reference-platform agreements",
        growth_product="the HX silicon-carbide modules", legacy_product="legacy 600-volt IGBT modules",
        product_lines="HX-series modules and GD-series gate drivers",
        project="Project Anvil",
        project_desc="a program to move our power-device portfolio onto silicon-carbide substrates",
        project_goal="qualify a 1200-volt silicon-carbide MOSFET with automotive customers by fiscal 2026 and "
                     "to double our 200-millimeter wafer capacity",
        project_rnd_driver="qualification and wafer-tooling costs",
        foundry_pct=71, foundry_location="Kumamoto, Japan", partners_pct=37,
        facility_code="TLF-2030-A", facility_amount=4_000, facility_spread="1.25%",
        facility_signed="May 6, 2024", facility_maturity="September 30, 2030",
        redeemed_notes="2.90% Senior Notes, Series 2024-C", leverage_cap="3.00 to 1.00",
        seg_products="SEG-PWR-01", seg_services="SEG-LIC-02",
        lit_ref="LIT-2022-0871", lit_claim="a competitor alleges infringement of two trench-gate patents",
        eu_ruling="EU-DSL-2024/151", eu_levy=905,
        acq_target="Kestrel Thermal Inc.", acq_amount=3_400, acq_filed="January 27, 2025",
        acq_desc="develops sintered-silver packaging that the Company intends to use in future "
                 "Project Anvil modules",
        tax_reason_down="a $540 million benefit from a newly granted investment tax credit",
    ),
    _company(
        0.23, name="Orinoco Logistics Technologies, Inc.", ticker="ORLT", slug="orinoco_logistics",
        fy_cols=("Jun 30, 2024", "Jun 30, 2023", "Jun 30, 2022"), fy_end="June 30, 2024",
        commission_no="001-58841",
        business="provides vehicle telematics hardware, route-optimization software and fleet data services "
                 "to trucking, parcel-delivery and cold-chain operators",
        countries=19, subscription="our RouteIQ fleet-analytics subscriptions",
        growth_product="the TW-5 telematics units", legacy_product="legacy TW-3 units",
        product_lines="TW-series telematics units",
        project="Project Tidewater",
        project_desc="a program to move our fleet data pipeline onto a new event-streaming platform",
        project_goal="reduce average telematics data latency to under 500 milliseconds by fiscal 2026 and to "
                     "migrate all customers to the TW-5 platform",
        project_rnd_driver="platform migration costs",
        foundry_pct=55, foundry_location="Penang, Malaysia", partners_pct=42,
        facility_code="TLF-2028-D", facility_amount=2_100, facility_spread="1.65%",
        facility_signed="October 3, 2023", facility_maturity="December 15, 2028",
        redeemed_notes="5.20% Senior Notes, Series 2024-A", leverage_cap="2.75 to 1.00",
        seg_products="SEG-HW-01", seg_services="SEG-SAAS-02",
        lit_ref="LIT-2023-0958", lit_claim="a class of drivers alleges improper retention of location data",
        eu_ruling="EU-DSL-2024/042", eu_levy=388,
        acq_target="Pellucid Mapping GmbH", acq_amount=890, acq_filed="August 19, 2024",
        acq_desc="develops high-definition road maps that the Company intends to integrate into the "
                 "Project Tidewater platform",
        tax_reason_down="a $95 million benefit from the settlement of a state tax examination",
    ),
]


# --------------------------------------------------------------------------- #
# Financial maths -- every subtotal is COMPUTED, never typed
# --------------------------------------------------------------------------- #
def _add(*series: tuple[int, ...]) -> tuple[int, ...]:
    """Element-wise sum of several per-year tuples."""
    return tuple(sum(vals) for vals in zip(*series))


def _sub(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x - y for x, y in zip(a, b))


def compute_income_statement(company: Company) -> dict[str, tuple]:
    d = dict(company.inc_inputs)
    d["revenue"] = _add(d["products"], d["services"])
    d["gross_margin"] = _sub(d["revenue"], d["cost_of_sales"])
    d["opex"] = _add(d["rnd"], d["sga"])
    d["operating_income"] = _sub(d["gross_margin"], d["opex"])
    d["pretax"] = _add(d["operating_income"], d["other_income"])
    d["net_income"] = _sub(d["pretax"], d["tax"])
    d["eps"] = tuple(round(ni / sh, 2) for ni, sh in zip(d["net_income"], d["diluted_shares"]))
    assert all(n > 0 for n in d["net_income"]), f"{company.ticker}: negative net income"
    return d


def compute_balance_sheet(company: Company) -> dict[str, tuple]:
    d = dict(company.bs_inputs)
    d["total_current_assets"] = _add(d["cash"], d["mkt_sec_current"], d["receivables"],
                                     d["inventories"], d["other_current_assets"])
    d["total_noncurrent_assets"] = _add(d["mkt_sec_noncurrent"], d["ppe"], d["other_noncurrent_assets"])
    d["total_assets"] = _add(d["total_current_assets"], d["total_noncurrent_assets"])
    d["total_current_liabilities"] = _add(d["accounts_payable"], d["deferred_revenue"],
                                          d["commercial_paper"], d["term_debt_current"],
                                          d["other_current_liabilities"])
    d["total_liabilities"] = _add(d["total_current_liabilities"], d["term_debt_noncurrent"],
                                  d["other_noncurrent_liabilities"])
    # Equity is the plug that makes Assets = Liabilities + Equity
    d["equity"] = _sub(d["total_assets"], d["total_liabilities"])
    d["total_l_and_e"] = _add(d["total_liabilities"], d["equity"])
    assert d["total_l_and_e"] == d["total_assets"], "Balance sheet does not balance!"
    assert all(e > 0 for e in d["equity"]), f"{company.ticker}: negative equity"
    assert company.facility_amount < d["term_debt_noncurrent"][0], f"{company.ticker}: facility > term debt"
    return d


def narrative_metrics(inc: dict, bs: dict) -> dict[str, float]:
    """Percentages quoted in the prose. Shared with the eval builder (single source of truth)."""
    def growth(key):
        return (inc[key][0] / inc[key][1] - 1) * 100

    return {
        "revenue_growth": growth("revenue"),
        "services_growth": growth("services"),
        "products_growth": growth("products"),
        "rnd_growth": growth("rnd"),
        "sga_growth": growth("sga"),
        "gm_pct": inc["gross_margin"][0] / inc["revenue"][0] * 100,
        "gm_pct_prev": inc["gross_margin"][1] / inc["revenue"][1] * 100,
        "rnd_pct": inc["rnd"][0] / inc["revenue"][0] * 100,
        "etr": inc["tax"][0] / inc["pretax"][0] * 100,
        "etr_prev": inc["tax"][1] / inc["pretax"][1] * 100,
        "revenue_billions": inc["revenue"][0] / 1000,
        "liquidity": bs["cash"][0] + bs["mkt_sec_current"][0] + bs["mkt_sec_noncurrent"][0],
    }


def change(pct: float, up: str = "increased", down: str = "decreased") -> str:
    """12.3 -> 'increased 12.3%', -4.0 -> 'decreased 4.0%'."""
    return f"{up if pct >= 0 else down} {abs(pct):.1f}%"


def fmt(n: int | float) -> str:
    """Accounting format: 383285 -> '383,285', -565 -> '(565)', 6.58 -> '6.58'."""
    if isinstance(n, float):
        return f"{n:.2f}"
    return f"({abs(n):,})" if n < 0 else f"{n:,}"


# --------------------------------------------------------------------------- #
# Layout engine: a tiny "cursor" that writes top-to-bottom on a page
# --------------------------------------------------------------------------- #
@dataclass
class Row:
    label: str
    values: tuple = ()
    style: str = "normal"   # normal | section | indent | total | grand_total


@dataclass
class PageWriter:
    doc: pymupdf.Document
    page_no: int
    running_header: str
    page: pymupdf.Page = field(init=False)
    y: float = field(init=False)

    def __post_init__(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = MARGIN + 20
        self._running_header_and_footer()

    def _running_header_and_footer(self) -> None:
        self.page.insert_text((MARGIN, MARGIN - 16), self.running_header,
                              fontsize=7, fontname=BODY_FONT, color=GREY)
        self.page.draw_line((MARGIN, MARGIN - 10), (PAGE_W - MARGIN, MARGIN - 10), color=GREY, width=0.4)
        footer = f"Page {self.page_no}"
        w = pymupdf.get_text_length(footer, fontname=BODY_FONT, fontsize=7)
        self.page.insert_text(((PAGE_W - w) / 2, PAGE_H - 28), footer,
                              fontsize=7, fontname=BODY_FONT, color=GREY)

    def heading(self, text: str, size: float = 12) -> None:
        self.y += size
        self.page.insert_text((MARGIN, self.y), text, fontsize=size, fontname=BOLD_FONT)
        self.y += 8

    def paragraph(self, text: str, size: float = 9.5, bold_lead: str | None = None) -> None:
        """Word-wrapped, justified paragraph. Raises if it would overflow the page."""
        if bold_lead:
            self.y += size
            self.page.insert_text((MARGIN, self.y), bold_lead, fontsize=size, fontname=BOLD_FONT)
            self.y += 3
        rect = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, PAGE_H - MARGIN)
        spare = self.page.insert_textbox(rect, text, fontsize=size, fontname=BODY_FONT,
                                         align=pymupdf.TEXT_ALIGN_JUSTIFY)
        if spare < 0:
            raise OverflowError(f"Paragraph overflows page {self.page_no}: {text[:40]!r}...")
        self.y += (rect.height - spare) + size * 0.6

    def table(self, title: str, super_header: str, columns: tuple[str, ...],
              rows: list[Row], size: float = 8.5) -> None:
        """Draw a financial statement: label column + right-aligned numeric columns."""
        left, right = MARGIN, PAGE_W - MARGIN
        label_w = 250
        col_w = (right - left - label_w) / len(columns)
        col_right_edges = [left + label_w + col_w * (i + 1) for i in range(len(columns))]
        row_h = size + 6.5

        def write_right(x_right: float, y: float, text: str, font: str) -> None:
            w = pymupdf.get_text_length(text, fontname=font, fontsize=size)
            self.page.insert_text((x_right - w - 4, y), text, fontsize=size, fontname=font)

        self.heading(title, size=10.5)

        # Header block: super header spanning numeric columns, then one date per column
        self.page.draw_line((left, self.y), (right, self.y), width=0.8)
        self.y += row_h - 2
        sh_w = pymupdf.get_text_length(super_header, fontname=BOLD_FONT, fontsize=size)
        sh_center = (left + label_w + right) / 2
        self.page.insert_text((sh_center - sh_w / 2, self.y), super_header, fontsize=size, fontname=BOLD_FONT)
        self.y += row_h
        for edge, col in zip(col_right_edges, columns):
            write_right(edge, self.y, col, BOLD_FONT)
        self.y += 4
        self.page.draw_line((left, self.y), (right, self.y), width=0.8)
        self.y += row_h - 2

        for i, row in enumerate(rows):
            font = BOLD_FONT if row.style in ("section", "total", "grand_total") else BODY_FONT
            if i % 2 == 1 and row.style not in ("section",):
                self.page.draw_rect(pymupdf.Rect(left, self.y - size - 1.5, right, self.y + 4.5),
                                    color=None, fill=SHADE)
            if row.style in ("total", "grand_total"):
                self.page.draw_line((left + label_w, self.y - size - 2), (right, self.y - size - 2), width=0.5)
            indent = 12 if row.style == "indent" else 0
            self.page.insert_text((left + indent, self.y), row.label, fontsize=size, fontname=font)
            for edge, val in zip(col_right_edges, row.values):
                write_right(edge, self.y, fmt(val), font)
            if row.style == "grand_total":
                for offset in (5, 7):  # accounting double-underline
                    self.page.draw_line((left + label_w, self.y + offset), (right, self.y + offset), width=0.5)
            self.y += row_h
        self.y += 6

    def footnotes(self, notes: list[str], size: float = 6.5) -> None:
        """Fine print at the current cursor, separated by a short rule."""
        self.y += 4
        self.page.draw_line((MARGIN, self.y), (MARGIN + 120, self.y), color=GREY, width=0.4)
        self.y += 4
        for note in notes:
            self.paragraph(note, size=size)


# --------------------------------------------------------------------------- #
# Page content (one template, filled per company)
# --------------------------------------------------------------------------- #
def page_1_executive_summary(doc, c: Company, m: dict) -> None:
    pw = PageWriter(doc, 1, c.header)
    pw.heading(c.name, size=20)
    pw.paragraph(f"ANNUAL REPORT ON FORM 10-K  |  For the fiscal year ended {c.fy_end}  |  "
                 f"Commission File Number {c.commission_no}  |  Ticker: {c.ticker}", size=8.5)
    pw.y += 6
    pw.heading("Item 1. Business - Executive Summary")
    pw.paragraph(
        f"{c.name} {c.business} in more than {c.countries} countries. Fiscal 2024 was a year of disciplined "
        f"execution: total net revenue {change(m['revenue_growth'], 'grew', 'declined')} year over year, with "
        f"Services revenue {change(m['services_growth'], 'up', 'down')} and Products revenue "
        f"{change(m['products_growth'], 'up', 'down')}."
    )
    pw.paragraph(
        f"Our most significant strategic investment during the year was {c.project}, {c.project_desc}. "
        f"Management's stated objective for {c.project} is to {c.project_goal}. Research and development "
        "expense increased accordingly, reflecting headcount additions in design, verification and "
        "firmware engineering."
    )
    pw.paragraph(
        "We returned capital to shareholders during fiscal 2024 through dividends and share repurchases, and "
        "we continued to strengthen our balance sheet by refinancing a portion of our term debt (see Note 7). "
        "Subsequent to fiscal year-end, we completed a strategic acquisition (see Note 12)."
    )
    pw.heading("Item 1A. Risk Factors (Summary)")
    pw.paragraph(
        f"Supply concentration. Approximately {c.foundry_pct}% of our advanced semiconductor components are "
        f"sourced from a single foundry partner located in {c.foundry_location}. Any disruption at this partner, "
        "whether from natural disaster, geopolitical tension or capacity constraints, could materially delay "
        f"shipments of our {c.product_lines}."
    )
    pw.paragraph(
        "Customer concentration. No single customer accounted for more than 10% of total net revenue in fiscal "
        f"2024, fiscal 2023 or fiscal 2022. However, our ten largest channel partners together represented "
        f"approximately {c.partners_pct}% of Products revenue."
    )
    pw.paragraph(
        "Regulatory. We are subject to evolving data-residency and digital-services regulation in the European "
        "Union, including the levy described in footnote (2) to the Consolidated Balance Sheets."
    )


def page_2_mdna(doc, c: Company, m: dict) -> None:
    pw = PageWriter(doc, 2, c.header)
    pw.heading("Item 7. Management's Discussion and Analysis of Financial Condition")
    pw.paragraph(
        f"Total net revenue for fiscal 2024 was ${m['revenue_billions']:.1f} billion. Services revenue "
        f"{change(m['services_growth'])} year over year, reflecting adoption of {c.subscription}. Products "
        f"revenue {change(m['products_growth'])}, reflecting demand for {c.growth_product} and lower unit "
        f"volumes of {c.legacy_product} ahead of the {c.project} transition.",
        bold_lead="Revenue",
    )
    gm_expanded = m["gm_pct"] >= m["gm_pct_prev"]
    gm_reason = ("a higher mix of Services revenue, which carries structurally higher margins than Products"
                 if gm_expanded else
                 "higher component costs and expedited freight in the second fiscal quarter")
    pw.paragraph(
        f"Gross margin percentage {'expanded' if gm_expanded else 'contracted'} to {m['gm_pct']:.1f}% in fiscal "
        f"2024 from {m['gm_pct_prev']:.1f}% in fiscal 2023, primarily due to {gm_reason}.",
        bold_lead="Gross Margin",
    )
    pw.paragraph(
        f"Research and development expense {change(m['rnd_growth'])} year over year and represented "
        f"{m['rnd_pct']:.1f}% of total net revenue, driven by {c.project} {c.project_rnd_driver} and headcount "
        f"changes. Selling, general and administrative expense {change(m['sga_growth'])} year over year.",
        bold_lead="Operating Expenses",
    )
    tax_reason = (c.tax_reason_down if m["etr"] < m["etr_prev"]
                  else "a higher share of earnings in higher-tax jurisdictions")
    pw.paragraph(
        f"Our effective tax rate was {m['etr']:.1f}% in fiscal 2024 compared with {m['etr_prev']:.1f}% in fiscal "
        f"2023. The {'decrease' if m['etr'] < m['etr_prev'] else 'increase'} was primarily attributable to "
        f"{tax_reason}.",
        bold_lead="Provision for Income Taxes",
    )
    pw.paragraph(
        f"As of {c.fy_end}, we held ${m['liquidity']:,} million in cash, cash equivalents and unrestricted "
        "marketable securities. We believe our existing balances, together with cash generated by operations "
        "and access to the commercial paper and term debt markets, will be sufficient to satisfy our working "
        "capital, capital expenditure, dividend and share repurchase requirements for at least the next 12 months.",
        bold_lead="Liquidity and Capital Resources",
    )


def page_3_income_statement(doc, c: Company, inc: dict) -> None:
    pw = PageWriter(doc, 3, c.header)
    pw.heading("Item 8. Financial Statements and Supplementary Data")
    pw.paragraph("The following consolidated financial statements are presented in millions of U.S. dollars, "
                 "except number of shares (in millions) and per-share amounts.", size=8.5)
    rows = [
        Row("Net revenue:", style="section"),
        Row("Products", inc["products"], "indent"),
        Row("Services", inc["services"], "indent"),
        Row("Total net revenue", inc["revenue"], "total"),
        Row("Cost of sales", inc["cost_of_sales"]),
        Row("Gross margin", inc["gross_margin"], "total"),
        Row("Operating expenses:", style="section"),
        Row("Research and development", inc["rnd"], "indent"),
        Row("Selling, general and administrative", inc["sga"], "indent"),
        Row("Total operating expenses", inc["opex"], "total"),
        Row("Operating income", inc["operating_income"], "total"),
        Row("Other income/(expense), net", inc["other_income"]),
        Row("Income before provision for income taxes", inc["pretax"], "total"),
        Row("Provision for income taxes", inc["tax"]),
        Row("Net income", inc["net_income"], "grand_total"),
        Row("Diluted earnings per share", tuple(float(e) for e in inc["eps"])),
        Row("Shares used in computing diluted EPS", inc["diluted_shares"]),
    ]
    pw.table("CONSOLIDATED STATEMENTS OF OPERATIONS", "Years ended", c.fy_cols, rows)


def page_4_balance_sheet(doc, c: Company, bs: dict) -> None:
    pw = PageWriter(doc, 4, c.header)
    rows = [
        Row("ASSETS:", style="section"),
        Row("Current assets:", style="section"),
        Row("Cash and cash equivalents", bs["cash"], "indent"),
        Row("Marketable securities", bs["mkt_sec_current"], "indent"),
        Row("Accounts receivable, net", bs["receivables"], "indent"),
        Row("Inventories", bs["inventories"], "indent"),
        Row("Other current assets", bs["other_current_assets"], "indent"),
        Row("Total current assets", bs["total_current_assets"], "total"),
        Row("Non-current assets:", style="section"),
        Row("Marketable securities", bs["mkt_sec_noncurrent"], "indent"),
        Row("Property, plant and equipment, net", bs["ppe"], "indent"),
        Row("Other non-current assets", bs["other_noncurrent_assets"], "indent"),
        Row("Total non-current assets", bs["total_noncurrent_assets"], "total"),
        Row("Total assets", bs["total_assets"], "grand_total"),
        Row("LIABILITIES AND SHAREHOLDERS' EQUITY:", style="section"),
        Row("Current liabilities:", style="section"),
        Row("Accounts payable", bs["accounts_payable"], "indent"),
        Row("Deferred revenue", bs["deferred_revenue"], "indent"),
        Row("Commercial paper", bs["commercial_paper"], "indent"),
        Row("Term debt", bs["term_debt_current"], "indent"),
        Row("Other current liabilities (2)", bs["other_current_liabilities"], "indent"),
        Row("Total current liabilities", bs["total_current_liabilities"], "total"),
        Row("Non-current liabilities:", style="section"),
        Row("Term debt (1)", bs["term_debt_noncurrent"], "indent"),
        Row("Other non-current liabilities", bs["other_noncurrent_liabilities"], "indent"),
        Row("Total liabilities", bs["total_liabilities"], "total"),
        Row("Total shareholders' equity", bs["equity"], "total"),
        Row("Total liabilities and shareholders' equity", bs["total_l_and_e"], "grand_total"),
    ]
    pw.table("CONSOLIDATED BALANCE SHEETS (in millions)", "As of", c.fy_cols[:2], rows)
    pw.footnotes([
        f"(1) Non-current term debt as of {c.fy_end} includes ${c.facility_amount:,} million outstanding under "
        f"the senior unsecured Term Loan Facility designated {c.facility_code}. See Note 7 - Debt.",
        f"(2) Other current liabilities as of {c.fy_end} include an accrued European Union digital services levy "
        f"of ${c.eu_levy:,} million assessed under ruling reference {c.eu_ruling}, which the Company is contesting.",
    ])


def page_5_notes(doc, c: Company, inc: dict) -> None:
    pw = PageWriter(doc, 5, c.header)
    pw.heading("Notes to Consolidated Financial Statements (Selected)")
    small = 7.5
    pw.paragraph(
        f"On {c.facility_signed}, the Company entered into a ${c.facility_amount:,} million senior unsecured Term "
        f"Loan Facility (facility designation {c.facility_code}) with a syndicate of lenders. Borrowings under "
        f"{c.facility_code} bear interest at Term SOFR plus {c.facility_spread} per annum, payable quarterly, and "
        f"mature on {c.facility_maturity}. Proceeds were used to redeem in full the Company's {c.redeemed_notes}. "
        f"The facility contains a financial covenant requiring a consolidated leverage ratio not exceeding "
        f"{c.leverage_cap}; the Company was in compliance as of {c.fy_end}.",
        size=small, bold_lead="Note 7 - Debt",
    )
    pw.paragraph(
        f"The Company reports two operating segments. The Products segment (internal segment code "
        f"{c.seg_products}) generated net revenue of ${inc['products'][0]:,} million in fiscal 2024. The Services "
        f"segment (internal segment code {c.seg_services}) generated net revenue of ${inc['services'][0]:,} "
        "million in fiscal 2024. The chief operating decision maker evaluates performance based on segment "
        "operating income, which excludes unallocated research and development costs.",
        size=small, bold_lead="Note 9 - Segment Information",
    )
    pw.paragraph(
        "In the ordinary course of business the Company is party to legal proceedings. Under matter reference "
        f"{c.lit_ref}, {c.lit_claim}. Management does not believe a material loss is probable and accordingly "
        "no accrual has been recorded.",
        size=small, bold_lead="Note 11 - Commitments and Contingencies",
    )
    pw.paragraph(
        f"On {c.acq_filed}, the Company filed a Current Report on SEC Form 8-K (Item 2.01, Completion of "
        f"Acquisition or Disposition of Assets) announcing the completion of its acquisition of {c.acq_target} "
        f"for total cash consideration of ${c.acq_amount:,} million. {c.acq_short} {c.acq_desc}. The initial purchase price allocation had not been finalized as of the date of this report.",
        size=small, bold_lead="Note 12 - Subsequent Events",
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_pdf(company: Company, output_path: Path) -> Path:
    inc = compute_income_statement(company)
    bs = compute_balance_sheet(company)
    m = narrative_metrics(inc, bs)

    doc = pymupdf.open()  # new, empty PDF
    doc.set_metadata({"title": f"{company.name} Form 10-K FY2024 (synthetic)",
                      "author": "LARP synthetic data generator"})
    page_1_executive_summary(doc, company, m)
    page_2_mdna(doc, company, m)
    page_3_income_statement(doc, company, inc)
    page_4_balance_sheet(doc, company, bs)
    page_5_notes(doc, company, inc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path, garbage=3, deflate=True)
    doc.close()
    return output_path


def corpus_paths() -> list[Path]:
    return [CORPUS_DIR / f"{c.doc_id}.pdf" for c in COMPANIES]


def main() -> None:
    print(f"{'company':<40}{'FY end':<20}{'revenue':>10}{'net income':>12}{'assets':>10}  file")
    for c in COMPANIES:
        path = build_pdf(c, CORPUS_DIR / f"{c.doc_id}.pdf")
        inc, bs = compute_income_statement(c), compute_balance_sheet(c)
        print(f"{c.name:<40}{c.fy_end:<20}{inc['revenue'][0]:>10,}{inc['net_income'][0]:>12,}"
              f"{bs['total_assets'][0]:>10,}  {path.relative_to(PROJECT_ROOT)}")
    build_pdf(COMPANIES[0], LEGACY_PATH)
    print(f"[OK] {len(COMPANIES)} documents in {CORPUS_DIR.relative_to(PROJECT_ROOT)}  "
          f"(+ {LEGACY_PATH.relative_to(PROJECT_ROOT)} for eval v1)")


if __name__ == "__main__":
    main()
