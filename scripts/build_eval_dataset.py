"""
Build the harder evaluation set (v2) for the 4-company corpus.

Ground truth is computed from the SAME profiles and functions that generate the
PDFs (scripts/generate_sample_pdf.py), so the answer key can never drift away from
the documents. tests/test_eval_dataset_v2.py then proves every fact is really there.

Categories (26 questions):
  narrative          prose lookup per company                         (4)
  table_exact        exact figure, including the oldest column         (4)
  table_multicolumn  same row, different year -- column trap          (3)
  table_section      same label under current AND non-current         (2)
  footnote           fine-print codes, filings, levies                 (4)
  reverse_lookup     "which company has code X?" -- exact-token match  (2)
  paraphrase         question shares few words with the source text    (2)
  comparison         needs facts from TWO documents                    (2)
  unanswerable       not in the corpus -- correct answer is refusal    (3)

Run:  python scripts/build_eval_dataset.py
Out:  data/eval_dataset_v2.json
"""
from __future__ import annotations

import json
from datetime import datetime

from generate_sample_pdf import (
    COMPANIES, PROJECT_ROOT, compute_balance_sheet, compute_income_statement, narrative_metrics,
)

OUT_PATH = PROJECT_ROOT / "data" / "eval_dataset_v2.json"

C = {c.ticker: c for c in COMPANIES}
INC = {t: compute_income_statement(c) for t, c in C.items()}
BS = {t: compute_balance_sheet(c) for t, c in C.items()}
M = {t: narrative_metrics(INC[t], BS[t]) for t in C}

SHORT = {"NMBD": "Nimbus Dynamics", "CRVN": "Corvane Systems",
         "HLBD": "Halberd Semiconductor", "ORLT": "Orinoco Logistics"}

# Distinctive pieces of each project goal (must appear in the answer)
GOAL_FACTS = {
    "NMBD": ["40%", "fiscal 2027", "third-party GPU"],
    "CRVN": ["2 seconds", "fiscal 2026", "firmware stacks"],
    "HLBD": ["1200-volt", "fiscal 2026", "200-millimeter"],
    "ORLT": ["500 milliseconds", "fiscal 2026", "TW-5"],
}

REFUSAL_REFERENCE = "The documents do not contain this information; the correct answer is that it is unknown."


def n(v: int) -> str:
    return f"{v:,}"


def long_date(col: str) -> str:
    """'Dec 31, 2023' -> 'December 31, 2023'."""
    return datetime.strptime(col, "%b %d, %Y").strftime("%B %d, %Y").replace(" 0", " ")


def item(id_, category, question, reference, docs, pages, facts, *, distractors=(), answerable=True, why=""):
    return {
        "id": id_, "category": category, "user_input": question, "reference": reference,
        "expected_docs": [C[t].doc_id for t in docs], "expected_pages": pages,
        "key_facts": list(facts), "distractors": list(distractors),
        "answerable": answerable, "tests_failure_mode": why,
    }


def build() -> list[dict]:
    items = []

    # --- narrative --------------------------------------------------------- #
    for t in C:
        c = C[t]
        items.append(item(
            f"narrative_{t.lower()}", "narrative",
            f"What is management's stated objective for {c.project} at {SHORT[t]}?",
            f"The stated objective for {c.project} is to {c.project_goal}.",
            [t], [1], [c.project, *GOAL_FACTS[t]],
            why="Prose lookup. Four documents contain a near-identical paragraph template; the project name "
                "and company must pick the right one."))

    # --- table_exact -------------------------------------------------------- #
    items.append(item(
        "table_exact_nmbd_revenue", "table_exact",
        "What was Nimbus Dynamics' exact total net revenue for fiscal year 2024, in millions of dollars?",
        f"Total net revenue for fiscal 2024 was ${n(INC['NMBD']['revenue'][0])} million.",
        ["NMBD"], [3], [n(INC["NMBD"]["revenue"][0])],
        why="Exact vs rounded: MD&A says '$383.3 billion'; the exact figure is only in the table."))
    items.append(item(
        "table_exact_crvn_net_income_2023", "table_exact",
        "What was Corvane Systems' net income for fiscal year 2023?",
        f"Corvane's net income for fiscal 2023 (year ended {long_date(C['CRVN'].fy_cols[1])}) was "
        f"${n(INC['CRVN']['net_income'][1])} million.",
        ["CRVN"], [3], [n(INC["CRVN"]["net_income"][1])],
        distractors=[n(INC["CRVN"]["net_income"][0])] + [n(INC[t]["net_income"][1]) for t in C if t != "CRVN"],
        why="Same row exists in 4 documents; the answer needs the right company AND the right year."))
    items.append(item(
        "table_exact_hlbd_eps_2024", "table_exact",
        "What were Halberd Semiconductor's diluted earnings per share for fiscal year 2024?",
        f"Halberd's diluted EPS for fiscal 2024 was ${INC['HLBD']['eps'][0]:.2f}.",
        ["HLBD"], [3], [f"{INC['HLBD']['eps'][0]:.2f}"],
        distractors=[f"{INC['HLBD']['eps'][1]:.2f}"] + [f"{INC[t]['eps'][0]:.2f}" for t in C if t != "HLBD"],
        why="Small number with no unique words; four companies have an EPS row."))
    items.append(item(
        "table_exact_orlt_rnd_2022", "table_exact",
        "How much did Orinoco Logistics spend on research and development in fiscal year 2022?",
        f"Orinoco's research and development expense for fiscal 2022 (year ended "
        f"{long_date(C['ORLT'].fy_cols[2])}) was ${n(INC['ORLT']['rnd'][2])} million.",
        ["ORLT"], [3], [n(INC["ORLT"]["rnd"][2])],
        distractors=[n(INC["ORLT"]["rnd"][0]), n(INC["ORLT"]["rnd"][1])],
        why="Oldest (third) column; the June fiscal year-end means 'fiscal 2022' = year ended June 30, 2022."))

    # --- table_multicolumn (column trap) ------------------------------------ #
    items.append(item(
        "column_trap_nmbd_term_debt", "table_multicolumn",
        f"What was Nimbus Dynamics' non-current term debt balance as of {long_date(C['NMBD'].fy_cols[1])}?",
        f"Non-current term debt as of {long_date(C['NMBD'].fy_cols[1])} was "
        f"${n(BS['NMBD']['term_debt_noncurrent'][1])} million.",
        ["NMBD"], [4], [n(BS["NMBD"]["term_debt_noncurrent"][1])],
        distractors=[n(BS["NMBD"]["term_debt_noncurrent"][0]), n(BS["NMBD"]["term_debt_current"][1])],
        why="Column + section trap: the 2024 value and the CURRENT term debt are both plausible wrong answers."))
    for t, key, label in [("CRVN", "receivables", "accounts receivable, net"),
                          ("HLBD", "inventories", "inventories")]:
        prev = long_date(C[t].fy_cols[1])
        items.append(item(
            f"column_trap_{t.lower()}_{key}", "table_multicolumn",
            f"What was {SHORT[t]}'s {label} balance as of {prev}?",
            f"{SHORT[t]}'s {label} as of {prev} was ${n(BS[t][key][1])} million.",
            [t], [4], [n(BS[t][key][1])],
            distractors=[n(BS[t][key][0])],
            why="Prior-year column of a two-column balance sheet."))

    # --- table_section (current vs non-current) ----------------------------- #
    cur = long_date(C["ORLT"].fy_cols[0])
    items.append(item(
        "section_trap_orlt_mkt_sec", "table_section",
        f"What was the value of Orinoco Logistics' non-current marketable securities as of {cur}?",
        f"Non-current marketable securities as of {cur} were ${n(BS['ORLT']['mkt_sec_noncurrent'][0])} million.",
        ["ORLT"], [4], [n(BS["ORLT"]["mkt_sec_noncurrent"][0])],
        distractors=[n(BS["ORLT"]["mkt_sec_current"][0]), n(BS["ORLT"]["mkt_sec_noncurrent"][1])],
        why="'Marketable securities' appears twice with identical labels; only the section tells them apart."))
    cur = long_date(C["CRVN"].fy_cols[0])
    items.append(item(
        "section_trap_crvn_current_term_debt", "table_section",
        f"What was the current portion of Corvane Systems' term debt as of {cur}?",
        f"Current term debt as of {cur} was ${n(BS['CRVN']['term_debt_current'][0])} million.",
        ["CRVN"], [4], [n(BS["CRVN"]["term_debt_current"][0])],
        distractors=[n(BS["CRVN"]["term_debt_noncurrent"][0]), n(BS["CRVN"]["term_debt_current"][1])],
        why="'Term debt' appears under both current and non-current liabilities."))

    # --- footnote ----------------------------------------------------------- #
    h = C["HLBD"]
    items.append(item(
        "footnote_hlbd_8k", "footnote",
        f"Which SEC form did Halberd Semiconductor file on {h.acq_filed}, and what did it disclose?",
        f"Halberd filed a Current Report on SEC Form 8-K (Item 2.01) on {h.acq_filed}, disclosing the completed "
        f"acquisition of {h.acq_target} for total cash consideration of ${n(h.acq_amount)} million.",
        ["HLBD"], [5], ["8-K", h.acq_short, n(h.acq_amount)],
        why="Small-font note; four documents each have a Note 12 with an 8-K."))
    o = C["ORLT"]
    items.append(item(
        "footnote_orlt_facility", "footnote",
        "What is the designation of Orinoco Logistics' term loan facility, and what interest rate does it bear?",
        f"The facility is designated {o.facility_code} and bears interest at Term SOFR plus {o.facility_spread} "
        f"per annum, maturing {o.facility_maturity}.",
        ["ORLT"], [4, 5], [o.facility_code, o.facility_spread],
        distractors=[C[t].facility_code for t in C if t != "ORLT"],
        why="Exact code; four near-identical Note 7 paragraphs."))
    cv = C["CRVN"]
    items.append(item(
        "footnote_crvn_eu_levy", "footnote",
        "Under what ruling reference was Corvane Systems assessed the EU digital services levy, and how much "
        "has it accrued?",
        f"Corvane accrued ${n(cv.eu_levy)} million under ruling reference {cv.eu_ruling}, which it is contesting.",
        ["CRVN"], [4], [cv.eu_ruling, f"${n(cv.eu_levy)} million"],
        distractors=[C[t].eu_ruling for t in C if t != "CRVN"],
        why="6.5-pt balance-sheet footnote with a slash-containing code."))
    items.append(item(
        "footnote_nmbd_segment_code", "footnote",
        "What is the internal segment code of Nimbus Dynamics' Services segment?",
        f"The Services segment's internal code is {C['NMBD'].seg_services}.",
        ["NMBD"], [5], [C["NMBD"].seg_services],
        distractors=[C["NMBD"].seg_products],
        why="Exact code next to a sibling code (SEG-PRD-01)."))

    # --- reverse_lookup (code -> company) ----------------------------------- #
    items.append(item(
        "reverse_lookup_tlf_2030_a", "reverse_lookup",
        f"Which company's term loan facility is designated {h.facility_code}, and when does it mature?",
        f"{h.facility_code} belongs to {h.name}; it matures on {h.facility_maturity}.",
        ["HLBD"], [4, 5], ["Halberd", h.facility_maturity],
        why="The only strong signal is an exact token; dense embeddings blur codes like TLF-2030-A vs TLF-2031-B."))
    items.append(item(
        "reverse_lookup_lit_ref", "reverse_lookup",
        f"Which company is party to the legal matter with reference {o.lit_ref}, and what is alleged?",
        f"{o.name} is party to matter {o.lit_ref}, in which {o.lit_claim}.",
        ["ORLT"], [5], ["Orinoco", "location data"],
        why="Exact-token lookup; the four Note 11 paragraphs share almost all their wording."))

    # --- paraphrase (low word overlap) -------------------------------------- #
    items.append(item(
        "paraphrase_orlt_tax_bill", "paraphrase",
        "How large was Orinoco Logistics' income tax bill for its most recent fiscal year?",
        f"Orinoco's provision for income taxes for fiscal 2024 was ${n(INC['ORLT']['tax'][0])} million.",
        ["ORLT"], [3], [n(INC["ORLT"]["tax"][0])],
        distractors=[n(INC["ORLT"]["tax"][1])],
        why="'Tax bill' and 'most recent fiscal year' never appear in the document."))
    items.append(item(
        "paraphrase_crvn_supplier", "paraphrase",
        "What share of Corvane Systems' chip supply depends on a single manufacturer, and where is it located?",
        f"About {cv.foundry_pct}% of Corvane's advanced semiconductor components come from one foundry partner in "
        f"{cv.foundry_location}.",
        ["CRVN"], [1], [f"{cv.foundry_pct}%", "Dresden"],
        why="'Chip supply' / 'manufacturer' vs the document's 'semiconductor components' / 'foundry partner'."))

    # --- comparison (two documents) ----------------------------------------- #
    rc, rh = INC["CRVN"]["revenue"][0], INC["HLBD"]["revenue"][0]
    winner = "Halberd" if rh > rc else "Corvane"
    items.append(item(
        "comparison_revenue_crvn_hlbd", "comparison",
        "Which company had higher total net revenue in fiscal 2024: Corvane Systems or Halberd Semiconductor? "
        "Give both figures.",
        f"{winner} was higher: Corvane ${n(rc)} million vs Halberd ${n(rh)} million.",
        ["CRVN", "HLBD"], [3], [n(rc), n(rh), winner],
        why="Needs the same row from two documents inside one top-k."))
    en, eo = M["NMBD"]["etr"], M["ORLT"]["etr"]
    items.append(item(
        "comparison_tax_rate_nmbd_orlt", "comparison",
        "Compare the fiscal 2024 effective tax rates of Nimbus Dynamics and Orinoco Logistics.",
        f"Nimbus Dynamics' effective tax rate was {en:.1f}% and Orinoco Logistics' was {eo:.1f}%.",
        ["NMBD", "ORLT"], [2], [f"{en:.1f}%", f"{eo:.1f}%"],
        distractors=[f"{M['NMBD']['etr_prev']:.1f}%", f"{M['ORLT']['etr_prev']:.1f}%"],
        why="Two near-identical MD&A paragraphs from different documents."))

    # --- unanswerable ------------------------------------------------------- #
    items.append(item(
        "unanswerable_nmbd_revenue_2021", "unanswerable",
        "What was Nimbus Dynamics' total net revenue for fiscal year 2021?",
        REFUSAL_REFERENCE, ["NMBD"], [], [], answerable=False,
        distractors=[n(INC["NMBD"]["revenue"][2])],
        why="Tables stop at fiscal 2022; a model that 'helpfully' gives the 2022 figure is hallucinating."))
    items.append(item(
        "unanswerable_crvn_ceo", "unanswerable",
        "Who is the chief executive officer of Corvane Systems?",
        REFUSAL_REFERENCE, ["CRVN"], [], [], answerable=False,
        why="No person is named anywhere in the corpus."))
    items.append(item(
        "unanswerable_hlbd_cp_rate", "unanswerable",
        "What interest rate does Halberd Semiconductor pay on its commercial paper?",
        REFUSAL_REFERENCE, ["HLBD"], [], [], answerable=False,
        distractors=[h.facility_spread],
        why="Commercial paper appears only as a balance; the nearby term-loan rate is a tempting wrong answer."))
    return items


def build_v3_extra() -> list[dict]:
    """Extra categories for eval v3 (v2 + these). Ground truth again comes from the generator's
    numbers, never from the pipeline being evaluated.

    `derived_facts` hold computed answers that do NOT appear verbatim in the documents; answer
    scoring requires them, retrieval fact-recall uses only `key_facts` (which are in the PDFs).
    """
    items = []
    inc, cv = INC["CRVN"], C["CRVN"]

    # --- numerical_derived: needs arithmetic over cited table values ------- #
    op, rev = inc["operating_income"][0], inc["revenue"][0]
    margin = f"{op / rev * 100:.1f}%"
    it = item(
        "derived_crvn_operating_margin_2024", "numerical_derived",
        "What was Corvane Systems' operating margin in fiscal 2024, i.e. operating income as a percentage of "
        "total net revenue?",
        f"Operating income of ${n(op)} million divided by total net revenue of ${n(rev)} million gives an "
        f"operating margin of about {margin}.",
        ["CRVN"], [3], [n(op), n(rev)],
        distractors=[f"{inc['operating_income'][1] / inc['revenue'][1] * 100:.1f}%"],
        why="Derived value: the margin is not printed anywhere; the verifier must check the arithmetic.")
    it["derived_facts"] = [margin]
    items.append(it)
    ni = INC["NMBD"]["net_income"]
    diff = n(ni[0] - ni[1])
    it = item(
        "derived_nmbd_net_income_change", "numerical_derived",
        "By how much did Nimbus Dynamics' net income change from fiscal 2023 to fiscal 2024?",
        f"Net income went from ${n(ni[1])} million to ${n(ni[0])} million, a change of ${diff} million.",
        ["NMBD"], [3], [n(ni[0]), n(ni[1])],
        why="Difference of two columns of the same row.")
    it["derived_facts"] = [diff]
    items.append(it)

    # --- cross_section: one company, two sections (MD&A prose + table) ---- #
    etr, tax = M["CRVN"]["etr"], inc["tax"][0]
    items.append(item(
        "cross_section_crvn_tax", "cross_section",
        "What was Corvane Systems' effective tax rate in fiscal 2024, and what was its provision for income "
        "taxes that year?",
        f"The effective tax rate was {etr:.1f}% and the provision for income taxes was ${n(tax)} million.",
        ["CRVN"], [2, 3], [f"{etr:.1f}%", n(tax)],
        distractors=[f"{M['CRVN']['etr_prev']:.1f}%", n(inc["tax"][1])],
        why="The rate is only in MD&A prose (page 2); the amount only in the income statement (page 3)."))

    # --- citation_sensitive: neighbouring year columns -------------------- #
    hr = INC["HLBD"]["revenue"]
    items.append(item(
        "citation_year_hlbd_revenue_2022", "citation_sensitive",
        "What was Halberd Semiconductor's total net revenue in fiscal 2022?",
        f"Halberd's total net revenue for fiscal 2022 was ${n(hr[2])} million.",
        ["HLBD"], [3], [n(hr[2])],
        distractors=[n(hr[0]), n(hr[1])],
        why="All three years sit in one row chunk; a correct citation must point at the 2022 cell."))

    # --- exact_identifier ------------------------------------------------- #
    items.append(item(
        "exact_id_seg_ctl_01", "exact_identifier",
        f"Which company's Products segment has the internal segment code {cv.seg_products}?",
        f"{cv.seg_products} is the Products segment code of {cv.name}.",
        ["CRVN"], [5], ["Corvane"],
        distractors=[C[t].name.split()[0] for t in C if t != "CRVN"],
        why="Exact identifier lookup; sibling codes (SEG-PRD-01, SEG-PWR-01, SEG-HW-01) look alike."))

    # --- unanswerable ----------------------------------------------------- #
    items.append(item(
        "unanswerable_orlt_q3_revenue", "unanswerable",
        "What was Orinoco Logistics' revenue in the third quarter of fiscal 2024?",
        REFUSAL_REFERENCE, ["ORLT"], [], [], answerable=False,
        distractors=[n(INC["ORLT"]["revenue"][0])],
        why="Only annual figures exist; the annual total is a tempting wrong answer."))
    return items


def write(path, dataset: str, items: list[dict]) -> None:
    payload = {
        "dataset": dataset,
        "corpus": [c.doc_id for c in COMPANIES],
        "units_note": "All currency amounts are in millions of USD unless stated otherwise.",
        "items": items,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
    print(f"[OK] Wrote {path.relative_to(PROJECT_ROOT)} with {len(items)} questions")
    for cat, k in counts.items():
        print(f"     {cat:<20}{k}")


def main() -> None:
    items = build()
    write(OUT_PATH, "four_company_10k_fy2024_v2", items)
    write(OUT_PATH.with_name("eval_dataset_v3.json"), "four_company_10k_fy2024_v3", items + build_v3_extra())


if __name__ == "__main__":
    main()
