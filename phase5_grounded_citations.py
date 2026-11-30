"""
Phase 5: Grounded claim-level citations + independent verification, and the end-to-end pipeline.

Verification runs in this order for every claim the LLM returns:
  1. Citation integrity (deterministic): the chunk id was supplied to the generator, the page
     belongs to that chunk, and the evidence quote occurs verbatim (after normalization)
     on that page of that chunk.
  2. Numeric checks (deterministic): every number/scale word in the claim appears in the cited
     evidence, and a table value is attributed to the right year column. Derived claims must
     carry a `calculation` that reproduces the stated result from quoted numbers.
  3. NLI (independent model, cross-encoder/nli-deberta-v3-small):
     premise = validated evidence (+ its document/table context), hypothesis = claim.
Only claims that pass are shown; the answer text is BUILT from them, so a rejected claim can
never reach the user. This reduces unsupported claims; it does not prove factual correctness.

Run:
  python phase5_grounded_citations.py --demo-verify
  python phase5_grounded_citations.py --ask "What was Corvane's net income in 2023?"
  python phase5_grounded_citations.py --eval v2 --llm-delay 2
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import operator
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from llama_index.core.storage.docstore import SimpleDocumentStore
from pydantic import BaseModel, Field, ValidationError

from phase1_naive_rag import (
    EVAL_SETS, ROOT, TOP_K, LLMUnavailable, _mean, add_common_args, build_llm_client, by_category,
    percentile, print_report, retrieval_metrics, retrieval_summary, run_metadata, save_results, score_answer,
)
from phase2_structured_rag import INGESTION_VERSION, UNITS_RE, Corpus, corpus_version
from phase4_rerank_cache import (
    RERANK_CANDIDATES, RERANK_MODEL, CacheScope, RedisSemanticCache, RerankedHybridIndex, metric_concepts,
)
from rag_core import EMBED_MODEL, chunk_id, llm_text, node_pages

log = logging.getLogger("larp.phase5")

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
ENTAILMENT_THRESHOLD = float(os.getenv("NLI_ENTAILMENT_THRESHOLD", "0.50"))
CONTRADICTION_THRESHOLD = float(os.getenv("NLI_CONTRADICTION_THRESHOLD", "0.50"))
MIN_QUOTE_CHARS = 8
PIPELINE_VERSION = f"grounded-v5/{INGESTION_VERSION}"   # part of every cache key


# --------------------------------------------------------------------------- #
# 1. Output schema the LLM must follow
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    chunk_id: str = Field(..., description="Exact chunk_id from a context chunk header")
    page_number: int = Field(..., description="One of that chunk's pages (1-based)")
    evidence_quote: str = Field(..., description="Text copied VERBATIM from that chunk's Text section")


class Claim(BaseModel):
    text: str = Field(..., min_length=1, description="One atomic factual claim")
    citations: list[Citation] = Field(default_factory=list)
    calculation: str | None = Field(default=None, description="Arithmetic for derived claims, "
                                    "e.g. '52,933 / 161,075 * 100 = 32.9' or '223,098 > 161,075'")


class GroundedResponse(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    insufficient_evidence: bool = Field(default=False, description="True if the context cannot answer")


STRUCTURED_SYSTEM_PROMPT = """You answer questions about company filings using ONLY the context chunks provided.
Return JSON matching the GroundedResponse schema.
Rules:
1. Split the answer into short, atomic factual claims (one fact per claim). Name the company in each claim.
2. Every claim cites at least one chunk. Copy chunk_id exactly from the chunk header. page_number must be one of
   that chunk's pages. evidence_quote must be copied VERBATIM from the chunk's "Text:" section (a whole sentence,
   or a table cell such as "Years ended Dec 31, 2023: 41,238") -- never from the "Context:" line, never paraphrased.
3. Copy numbers exactly as written. Say "million" only if the chunk's units say amounts are in millions.
4. If a claim needs arithmetic or a comparison, write it in `calculation` using only numbers that appear in the
   cited quotes, e.g. "52,933 / 161,075 * 100 = 32.9%" or "223,098 > 161,075".
5. If the chunks do not contain the answer, return claims=[] and insufficient_evidence=true.
   Never use outside knowledge."""


def format_grounded_context(retrieved: list[NodeWithScore]) -> str:
    """Separate non-quotable context (document/section/table/units) from the quotable source text."""
    blocks = []
    for n in retrieved:
        m = n.node.metadata
        ctx = " | ".join(f"{k}: {m[k]}" for k in ("document", "section", "table", "units") if m.get(k))
        blocks.append(f"### chunk_id: {chunk_id(n.node)} | pages: {node_pages(n.node)}\n"
                      f"Context: {ctx}\nText: {n.node.text}")
    return "\n\n".join(blocks)


@dataclass
class GenerationResult:
    response: GroundedResponse | None
    latency_ms: float
    error_kind: Literal["unavailable", "invalid_output"] | None = None
    error: str | None = None


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    return text.strip()


def generate_structured_answer(llm, question: str, retrieved: list[NodeWithScore]) -> GenerationResult:
    """Ask the LLM for a GroundedResponse. Gemini uses its native JSON-schema mode; other
    providers get the schema in the prompt. Malformed output is reported, never guessed at."""
    user_prompt = f"Context:\n{format_grounded_context(retrieved)}\n\nQuestion: {question}"
    t0 = time.perf_counter()
    try:
        if llm.__class__.__name__ == "GeminiLLM":
            raw = _gemini_json(llm, user_prompt)
        else:
            schema = json.dumps(GroundedResponse.model_json_schema())
            raw = llm.complete(f"{STRUCTURED_SYSTEM_PROMPT}\nJSON Schema:\n{schema}", user_prompt)
    except LLMUnavailable as e:
        return GenerationResult(None, (time.perf_counter() - t0) * 1000, "unavailable", str(e))
    latency = (time.perf_counter() - t0) * 1000
    try:
        return GenerationResult(GroundedResponse.model_validate_json(_strip_json_fences(raw)), latency)
    except (ValidationError, ValueError) as e:
        return GenerationResult(None, latency, "invalid_output", f"{type(e).__name__}: {str(e)[:200]}")


def _gemini_json(llm, user_prompt: str) -> str:
    import httpx2
    from google.genai import errors, types
    try:
        response = llm.client.models.generate_content(
            model=llm.model, contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRUCTURED_SYSTEM_PROMPT, max_output_tokens=4096,
                response_mime_type="application/json", response_schema=GroundedResponse,
                thinking_config=types.ThinkingConfig(thinking_level="low"),
            ),
        )
    except errors.ClientError as e:
        if e.code in (401, 403):
            raise LLMUnavailable("GEMINI_API_KEY rejected")
        if e.code == 429:
            raise LLMUnavailable("rate limited (429) after retries")
        raise LLMUnavailable(f"request failed ({e.code})")
    except errors.ServerError as e:
        raise LLMUnavailable(f"server error ({e.code}) after retries")
    except httpx2.TransportError as e:
        raise LLMUnavailable(f"network error: {type(e).__name__}")
    return (response.text or "").strip()


# --------------------------------------------------------------------------- #
# 2. Citation integrity (deterministic)
# --------------------------------------------------------------------------- #
_CHAR_MAP = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
             "−": "-", " ": " ", " ": " "}


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Documented normalization used to match quotes: curly quotes/dashes -> ASCII, lower-case,
    runs of whitespace -> one space. Returns the normalized string and, for each of its
    characters, the index of the original character (so offsets map back to the source)."""
    out, index = [], []
    for i, ch in enumerate(text):
        c = _CHAR_MAP.get(ch, ch)
        c = c.lower() if len(c.lower()) == 1 else c
        if c.isspace():
            if not out or out[-1] == " ":
                continue
            c = " "
        out.append(c)
        index.append(i)
    while out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]


@dataclass
class CitationCheck:
    citation: Citation
    valid: bool
    reason: str
    node: BaseNode | None = None
    start: int | None = None        # offsets of the quote inside node.text
    end: int | None = None


def validate_citation(c: Citation, supplied: dict[str, BaseNode], known_ids: set[str] | None = None) -> CitationCheck:
    node = supplied.get(c.chunk_id)
    if node is None:
        exists = known_ids is not None and c.chunk_id in known_ids
        return CitationCheck(c, False, "chunk exists but was not supplied to the generator" if exists
                             else "unknown chunk_id")
    pages = node_pages(node)
    if c.page_number not in pages:
        return CitationCheck(c, False, f"page {c.page_number} is not in chunk pages {pages}", node)
    quote = normalize(c.evidence_quote.strip().strip("\"'").strip(". ").removesuffix("...").strip())
    if len(quote) < MIN_QUOTE_CHARS:
        return CitationCheck(c, False, f"evidence quote shorter than {MIN_QUOTE_CHARS} characters", node)
    norm, index = normalize_with_map(node.text)
    pos = norm.find(quote)
    if pos < 0:
        return CitationCheck(c, False, "evidence quote not found in the chunk text", node)
    start, end = index[pos], index[pos + len(quote) - 1] + 1
    spans = node.metadata.get("page_spans") or [[pages[0], 0, len(node.text)]]
    on_page = any(p == c.page_number and s <= start and end <= e for p, s, e in spans)
    if not on_page:
        return CitationCheck(c, False, f"quote is not on page {c.page_number} of the chunk", node, start, end)
    return CitationCheck(c, True, "ok", node, start, end)


def evidence_window(check: CitationCheck) -> str:
    """Premise text for one valid citation: the quote widened to whole sentences (prose) or
    prefixed with its row label (tables), plus the document/table context it relies on."""
    node, m = check.node, check.node.metadata
    text = node.text
    if m.get("content_type") == "table_row":
        # Widen the quote to whole cells: a quote of "22,759" from the cell "2022: $(22,759)" must
        # keep the accounting parentheses, or a negative value would be checked as positive.
        s = text.rfind(" | ", 0, check.start)
        e = text.find(" | ", check.end)
        quote = text[(s + 3 if s >= 0 else 0):(e if e >= 0 else len(text))].strip()
        label = m.get("row_label", "")
        body = quote if quote.startswith(label) else f"{label} | {quote}"
        units = UNITS_RE.search(m.get("units") or "")
        ctx = f"{m.get('document', '')}. {m.get('table', '')}" + (f" (amounts {m['units']})" if units else "")   # keeps the currency
    else:
        prev = text.rfind(". ", 0, check.start)
        s = prev + 2 if prev >= 0 else 0
        e = text.find(". ", check.end)
        body = text[s:(e + 1 if e >= 0 else len(text))].strip()
        ctx = f"{m.get('document', '')}. {m.get('section', '')}"
    return f"{ctx.strip('. ')}: {body}"


# --------------------------------------------------------------------------- #
# 3. Numeric checks (deterministic)
# --------------------------------------------------------------------------- #
# Signs: "-256", "−256" (U+2212), "–40" (en dash, datasheets) and accounting "(256)" are negative.
_MAGNITUDE = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
_NUM = re.compile(rf"(?<![\w.])(\()?([-−–])?[$€£]?({_MAGNITUDE})(\))?(%)?")
_SCALE = re.compile(r"\b(thousand|million|billion)s?\b", re.IGNORECASE)
_YEARS = re.compile(r"(?<![\d,.])(?:19|20)\d{2}(?!\d|,\d|\.\d)")   # "in 2023." is a year; "2,023" / "20.23" are not
# A claim can state a negative amount in words instead of a sign: "a net loss of 21,998".
_NEGATIVE_WORDS = re.compile(r"\b(?:loss|losses|lost|negative|deficit|outflows?|used in|benefit|decrease[sd]?|"
                             r"declined?|declines|fell|dropped|drop|minus|shortfall|deficiency)\b", re.IGNORECASE)
_CURRENCIES = {"usd": re.compile(r"\$|\bUSD\b|\bU\.S\. dollars?\b|\bdollars?\b", re.IGNORECASE),
               "eur": re.compile(r"€|\bEUR\b|\beuros?\b", re.IGNORECASE),
               "gbp": re.compile(r"£|\bGBP\b|\bpounds? sterling\b", re.IGNORECASE),
               "jpy": re.compile(r"¥|\bJPY\b|\byen\b", re.IGNORECASE),
               "inr": re.compile(r"₹|\bINR\b|\brupees?\b", re.IGNORECASE)}
# Derived metrics and the operands they are computed from (so "operating margin" may cite the
# operating-income and revenue rows, but "net margin" may not use the operating-income row).
DERIVED_FROM: dict[str, set[str]] = {
    "operating_margin": {"operating_income", "revenue"}, "net_margin": {"net_income", "revenue"},
    "gross_margin": {"gross_profit", "revenue"}, "margin_generic": {"revenue"},
    "tax_rate": {"income_tax", "pretax_income"}, "eps": {"net_income"}, "eps_diluted": {"net_income"},
    "free_cash_flow": {"operating_cash_flow", "capex"}, "gross_profit": {"revenue", "cost_of_revenue"},
    "working_capital": {"assets", "liabilities"},
}


def _canon(number: str) -> str:
    try:
        d = Decimal(number.replace(",", ""))
    except InvalidOperation:
        return number
    return format(d.normalize(), "f")


def numbers_in(text: str) -> list[tuple[str, bool]]:
    """[(canonical value, is_negative)] -- '(256)', '-256' and '−256' are negative; '$41,238' -> '41238'."""
    return [(_canon(m.group(3)), bool(m.group(2)) or (bool(m.group(1)) and bool(m.group(4))))
            for m in _NUM.finditer(text)]


def _claims_negative_in_words(claim: str, start: int) -> bool:
    """Is there a loss/decline word shortly before the number (or right after it)?"""
    return bool(_NEGATIVE_WORDS.search(claim[max(0, start - 60):start + 25]))


def check_sign_and_currency(claim: str, premise: str) -> str | None:
    """Sign: a value that is negative in the evidence ("(21,998)") must be stated as negative in
    the claim, by sign or in words ("a loss of 21,998"); a value stated as negative must be negative
    in the evidence. Currency: a currency named in the claim must be the evidence's currency."""
    evidence = numbers_in(premise)
    for m in _NUM.finditer(claim):
        value = _canon(m.group(3))
        claim_negative = bool(m.group(2)) or (bool(m.group(1)) and bool(m.group(4)))
        signs = {neg for v, neg in evidence if v == value}
        if not signs:
            continue                                  # presence is checked elsewhere
        if claim_negative and True not in signs:
            return f"claim states {value} as negative but the evidence does not"
        if not claim_negative and signs == {True} and not _claims_negative_in_words(claim, m.start()):
            return f"evidence shows {value} as negative (e.g. '({m.group(3)})'); the claim states it as positive"
    claim_cur = {c for c, rx in _CURRENCIES.items() if rx.search(claim)}
    evidence_cur = {c for c, rx in _CURRENCIES.items() if rx.search(premise)}
    if claim_cur and evidence_cur and not claim_cur & evidence_cur:
        return f"claim currency {sorted(claim_cur)} differs from the evidence currency {sorted(evidence_cur)}"
    return None


# A generic word in the claim ("earnings", "profit") is consistent with any specific member of its
# family: the claim is vaguer, not wrong. A DIFFERENT specific metric is never consistent.
GENERIC_FAMILY: dict[str, set[str]] = {
    "earnings_generic": {"net_income", "operating_income", "pretax_income", "eps", "eps_diluted", "retained_earnings"},
    "income_generic": {"net_income", "operating_income", "pretax_income"},
    "profit_generic": {"net_income", "operating_income", "gross_profit", "pretax_income"},
    "loss_generic": {"net_income", "operating_income", "pretax_income"},
    "expenses_generic": {"operating_expenses", "cost_of_revenue", "interest_expense", "rnd", "income_tax"},
    "margin_generic": {"gross_margin", "operating_margin", "net_margin"},
}


def _claim_concepts(claim: str) -> set[str]:
    """Metrics the claim talks about, plus the operands of any derived metric it names."""
    named = metric_concepts(claim)
    concepts = set(named)
    for c in named:
        concepts |= GENERIC_FAMILY.get(c, set())
        concepts |= DERIVED_FROM.get(c, set())     # only for metrics the claim NAMES: "profit" must
    return concepts                                 # not pull in revenue via gross profit


_STOP = {"and", "the", "of", "for", "from", "with", "total", "other", "net", "to", "in", "on", "by", "per"}


def _own_label(label: str) -> str:
    """'Costs and expenses: > Insurance and Other: > Interest expense (benefit)' -> 'Interest expense'.
    The group path and parentheticals ("(loss)", "(benefit)") say nothing about WHICH metric it is."""
    own = label.split(" > ")[-1]
    return re.sub(r"\s*\([^)]*\)", "", own).strip(" *:") or own


def _label_matches_claim(label: str, claim: str) -> bool:
    """Does the claim talk about this row? Known financial concepts must overlap; for labels with
    no known concept ("Insurance-underwriting", "Reference voltage") at least half of the label's
    content words must appear in the claim."""
    label = _own_label(label) if " > " in label or "(" in label else label
    label_concepts = metric_concepts(label)
    if label_concepts:
        return bool(label_concepts & _claim_concepts(claim))
    words = {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", label.lower()) if w not in _STOP}
    claim_words = {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", claim.lower())}
    return not words or len(words & claim_words) * 2 >= len(words)


@dataclass
class OperandSource:
    label: str          # row label (tables) or the containing sentence (prose)
    column: str         # column header ("Years ended Dec 31, 2023") or "" for prose
    document: str
    is_table_row: bool = False
    cell_value_count: int = 1


def operand_sources(value: str, checks: list[CitationCheck]) -> list[OperandSource]:
    """Where a number occurs in the CITED chunks: which row/column (tables) or sentence (prose)."""
    out = []
    for chk in checks:
        m = chk.node.metadata
        doc = m.get("document", "")
        cells = m.get("row_cells")
        if cells:
            for col, cell in cells:
                cell_nums = {v for v, _ in numbers_in(cell) if not _YEARS.fullmatch(v)}
                if value in {v for v, _ in numbers_in(cell)}:
                    out.append(OperandSource(m.get("row_label", ""), col, doc,
                                             is_table_row=True, cell_value_count=len(cell_nums)))
        else:
            for sent in re.split(r"(?<=[.!?])\s+", chk.node.text):
                if value in {v for v, _ in numbers_in(sent)}:
                    out.append(OperandSource(sent, "", doc))
    return out


def check_value_semantics(claim: str, values: list[str], checks: list[CitationCheck],
                          derived: bool) -> tuple[str, str] | None:
    """Does each number mean what the claim says it means?

    For every value, at least one of its cited occurrences must (a) be in a row/sentence about a
    metric the claim names, (b) be in a column whose year the claim names (for a change claim the
    year before a named year also counts: "grew 9.4% in 2024" uses the 2023 column), and (c) when
    several documents are cited, belong to a document the claim names.
    Returns (status, reason): NUMERIC_MISMATCH when the value demonstrably means something else,
    UNSUPPORTED when its meaning cannot be established from the cited chunks.
    """
    claim_years = {int(y) for y in _YEARS.findall(claim)}
    period_change = re.search(r"\b(grew|growth|rose|fell|increased?|decreased?|declined?|improved|changed?)\b",
                              claim, re.I)
    allowed_years = set(claim_years)
    if derived and period_change and len(claim_years) == 1:
        allowed_years.add(next(iter(claim_years)) - 1)
    docs = {chk.node.metadata.get("document", "") for chk in checks}
    claim_l = claim.lower()
    for value in values:
        sources = operand_sources(value, checks)
        if not sources:
            return "UNSUPPORTED", f"cannot establish what {value} measures: not found in a cited row or sentence"
        problems = []
        for s in sources:
            col_years = {int(y) for y in _YEARS.findall(s.column)}
            if not s.column and not s.is_table_row and not metric_concepts(s.label) and derived:
                problems.append(("UNSUPPORTED", f"sentence containing {value} names no financial metric"))
            elif not _label_matches_claim(s.label, claim):
                problems.append(("NUMERIC_MISMATCH", f"{value} is '{s.label[:80]}', which the claim does not name"))
            elif s.is_table_row and claim_years and (s.cell_value_count > 1 or not s.column.strip()):
                problems.append(("UNSUPPORTED", f"ambiguous table extraction under column '{s.column or '<unlabelled>'}'; cannot verify year attribution"))
            elif claim_years and col_years and not col_years & allowed_years:
                problems.append(("NUMERIC_MISMATCH", f"value {value} belongs to column '{s.column}', not to {sorted(claim_years)}"))
            elif len(docs) > 1 and s.document and s.document.split()[0].lower().strip(",") not in claim_l:
                problems.append(("NUMERIC_MISMATCH", f"{value} comes from '{s.document}', which the claim does not name"))
            else:
                problems = []
                break                                    # one consistent reading is enough
        if problems:
            return problems[0]
    return None


_RATE_UNIT = re.compile(r"%|\b(?:percent(?:age)?(?:\s+points?)?|basis\s+points?|bps)\b", re.I)


def rate_unit(text: str) -> str | None:
    marker = _RATE_UNIT.search(text)
    if marker is None:
        return None
    words = marker.group().lower()
    if words == "bps" or words.startswith("basis"):
        return "basis points"
    return "percentage points" if "point" in words else "percent"


def check_table_units(claim: str, checks: list[CitationCheck]) -> str | None:
    for match in _NUM.finditer(claim):
        unit = "percent" if match.group(5) else None
        suffix = _RATE_UNIT.match(claim[match.end():].lstrip())
        if suffix:
            unit = rate_unit(suffix.group())
        if unit is None:
            continue
        value = _canon(match.group(3))
        possible_units = set()
        for check in checks:
            meta = check.node.metadata
            for column, cell in meta.get("row_cells", []):
                if value in {number for number, _ in numbers_in(cell)}:
                    possible_units.add(rate_unit(cell) or rate_unit(column) or rate_unit(meta.get("row_label", ""))
                                       or rate_unit(meta.get("units", "")))
        if possible_units and unit not in possible_units:
            return f"cited table value {value} has no matching {unit} unit"
    return None


def check_numbers(claim: str, premise: str, checks: list[CitationCheck]) -> tuple[str, str] | None:
    """Direct (non-derived) claim: every number and scale word must be in the evidence, with the
    right sign, currency, row and column. Returns (status, reason) or None if consistent."""
    evidence_values = {v for v, _ in numbers_in(premise)}
    claim_values = [v for v, _ in numbers_in(claim)]
    for value in claim_values:
        if value not in evidence_values:
            return "NUMERIC_MISMATCH", f"number {value} does not appear in the cited evidence"
    problem = check_sign_and_currency(claim, premise)
    if problem:
        return "NUMERIC_MISMATCH", problem
    for scale in {s.lower() for s in _SCALE.findall(claim)}:
        if not re.search(rf"\b{scale}s?\b", premise, re.IGNORECASE):
            return "NUMERIC_MISMATCH", f"claim says '{scale}' but the evidence units do not"
    # Row and column semantics: only for table rows (prose is left to NLI), and never for years.
    table_checks = [c for c in checks if c.node.metadata.get("row_cells")]
    values = [v for v in dict.fromkeys(claim_values) if not _YEARS.fullmatch(v)]
    unit_problem = check_table_units(claim, table_checks)
    if unit_problem:
        return "NUMERIC_MISMATCH", unit_problem
    if table_checks and values:
        result = check_value_semantics(claim, values, table_checks, derived=False)
        if result and (result[0] == "NUMERIC_MISMATCH" or "year attribution" in result[1]):
            return result
    return None


UNIT_CONSTANTS = {"100", "1000"}     # percent / thousands conversions need not be quoted

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le}


def _eval_expr(node: ast.AST) -> float | bool:
    """Evaluate a tiny arithmetic language: numbers, + - * /, parentheses, one comparison."""
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_expr(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_expr(node.left), _eval_expr(node.right))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _OPS:
        return _OPS[type(node.ops[0])](_eval_expr(node.left), _eval_expr(node.comparators[0]))
    raise ValueError("unsupported expression")


_CALC_NUM = re.compile(rf"(?<![\w.])({_MAGNITUDE})")


def _used_as_negative(expr: str, pos: int) -> bool:
    """Is the number at `pos` preceded by a UNARY minus ("-21,998", "(-21,998)", "5 * -3")?"""
    i = pos - 1
    while i >= 0 and expr[i] in " (":
        i -= 1
    if i < 0 or expr[i] != "-":
        return False
    j = i - 1
    while j >= 0 and expr[j] == " ":
        j -= 1
    return j < 0 or expr[j] in "(+-*/"


def check_comparison_direction(claim: str, lhs: str, checks: list[CitationCheck]) -> str | None:
    """Bind explicit comparisons to the companies and years on each side."""
    relation = re.search(r"\b(exceeded|higher than|greater than|lower than|less than|below|above)\b", claim, re.I)
    comparison = re.fullmatch(r"\s*([-−]?[$€£]?[\d,.]+)\s*([<>])\s*([-−]?[$€£]?[\d,.]+)\s*", lhs)
    if not relation or not comparison:
        return None
    left, operator_symbol, right = comparison.groups()
    higher, lower = (left, right) if operator_symbol == ">" else (right, left)
    subject, other = (lower, higher) if relation.group().lower() in {"lower than", "less than", "below"} else (higher, lower)
    names = {c.node.metadata.get("document", "").split(",")[0].lower() for c in checks}
    sides = (claim[:relation.start()], claim[relation.end():])
    compare_years = all(_YEARS.search(side) for side in sides)
    for phrase, amount in zip(sides, (subject, other)):
        canon_amount = _canon(re.sub(r"^[-−$€£]+", "", amount))
        sources = operand_sources(canon_amount, checks)
        named = {name for name in names if name and re.search(rf"\b{re.escape(name.split()[0])}\b", phrase.lower())}
        if len(names) > 1 and named:
            sources = [src for src in sources if src.document.split(",")[0].lower() in named]
            if not sources:
                return "comparison direction assigns the cited amounts to the wrong companies"
        if compare_years:
            years = set(_YEARS.findall(phrase))
            dated = [src for src in sources if _YEARS.search(src.column)]
            if dated and not any(years.intersection(_YEARS.findall(src.column)) for src in dated):
                return "comparison direction assigns the cited amounts to the wrong years"
    return None


def check_operands(claim: str, calculation: str, evidence: str,
                   checks: list[CitationCheck]) -> tuple[str, str] | None:
    """Correct arithmetic is not enough: each operand must have the evidence's SIGN and must MEAN
    what the claim says (right metric row, right year column, right company). Otherwise a claim
    like "net margin = 52,933 / 161,075" passes because both numbers occur somewhere in the
    evidence, although 52,933 is operating income."""
    lhs = calculation.partition("=")[0].replace("−", "-").replace("–", "-")
    evidence_nums = numbers_in(evidence)
    values = []
    for m in _CALC_NUM.finditer(lhs):
        op = _canon(m.group(1))
        if op in UNIT_CONSTANTS:
            continue
        values.append(op)
        signs = {neg for v, neg in evidence_nums if v == op}
        negative = _used_as_negative(lhs, m.start())
        if negative and True not in signs:
            return "NUMERIC_MISMATCH", f"operand {m.group(1)} is used as negative but is positive in the evidence"
        claim_pos = next((c.start() for c in _NUM.finditer(claim) if _canon(c.group(3)) == op), None)
        in_words = claim_pos is not None and _claims_negative_in_words(claim, claim_pos)
        if not negative and signs == {True} and not in_words:
            return "NUMERIC_MISMATCH", (f"operand {m.group(1)} is negative in the evidence "
                                        f"('({m.group(1)})') but is used as positive")
    direction = check_comparison_direction(claim, lhs, checks)
    if direction:
        return "NUMERIC_MISMATCH", direction
    return check_value_semantics(claim, list(dict.fromkeys(values)), checks, derived=True)


def _percent_numbers(text: str) -> list[re.Match]:
    """Numbers explicitly followed by a percentage unit, excluding percentage points."""
    matches = []
    for number in _NUM.finditer(text):
        suffix = _RATE_UNIT.match(text[number.end():].lstrip())
        if number.group(5) or (suffix and rate_unit(suffix.group()) == "percent"):
            matches.append(number)
    return matches


def _without_percent_factor(node: ast.AST) -> ast.AST:
    """Recognize an explicit percent conversion on either side of a multiplication."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for factor, operand in ((node.left, node.right), (node.right, node.left)):
            if isinstance(factor, ast.Constant) and factor.value == 100:
                return operand
    return node


def _percentage_value(expression: ast.AST) -> float | None:
    """Independently convert a simple financial ratio, including (new - old) / old, to percent."""
    ratio = _without_percent_factor(expression)
    if not isinstance(ratio, ast.BinOp) or not isinstance(ratio.op, ast.Div):
        return None
    numerator = _without_percent_factor(ratio.left)
    if ratio is not expression and numerator is not ratio.left:
        return None
    # Nested products or divisions can carry another conversion. Their units are ambiguous.
    for amount in (numerator, ratio.right):
        if any(isinstance(op, (ast.Mult, ast.Div, ast.Compare)) for op in ast.walk(amount)):
            return None
    return 100 * _eval_expr(numerator) / _eval_expr(ratio.right)


def _matches_percent(value: float, number: re.Match, text: str) -> bool:
    magnitude = Decimal(number.group(3).replace(",", ""))
    negative = number.group(2) or (number.group(1) and number.group(4))
    if negative or (value < 0 and _claims_negative_in_words(text, number.start())):
        magnitude = -magnitude
    tolerance = 0.5 * 10 ** magnitude.as_tuple().exponent + 1e-9
    return abs(value - float(magnitude)) <= tolerance


def check_calculation(claim: str, calculation: str, evidence: str) -> str | None:
    """Derived claim check. Every operand must be a quoted number, the arithmetic must reproduce
    the stated result (to its stated precision), and the claim may only use operands or that result."""
    lhs, _, rhs = calculation.partition("=")
    lhs = lhs.replace("−", "-").replace("–", "-")
    operands = [_canon(m.group(3)) for m in _NUM.finditer(lhs)]
    evidence_values = {v for v, _ in numbers_in(evidence)}
    if not operands:
        return "calculation has no numbers"
    missing = [o for o in operands if o not in evidence_values and o not in UNIT_CONSTANTS]
    if missing:
        return f"calculation operand(s) {missing} are not in the cited evidence"
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", lhs).replace("$", "").replace("%", "")
    try:
        expression = ast.parse(expr.strip(), mode="eval").body
        value = _eval_expr(expression)
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return f"calculation is not valid arithmetic ({e})"
    allowed = set(operands)
    if isinstance(value, bool):
        if not value:
            return "comparison in calculation is false"
    else:
        stated = rhs.strip()
        m = _NUM.search(stated)
        if not m:
            return "calculation has no stated result"
        claim_rates = _percent_numbers(claim)
        stated_rates = _percent_numbers(stated)
        if claim_rates or stated_rates:
            if "%" in lhs:
                return "cannot establish a derived percentage from operands with embedded percent signs"
            percentage = _percentage_value(expression)
            if percentage is None:
                return "cannot establish a percentage from the supplied calculation"
            for rate in claim_rates:
                if not _matches_percent(percentage, rate, claim):
                    return f"cited calculation gives {percentage:.6g}%, inconsistent with the claimed percentage"
                allowed.add(_canon(rate.group(3)))
            if stated_rates:
                value = percentage
        result = Decimal(m.group(3).replace(",", ""))
        decimals = max(-result.as_tuple().exponent, 0)
        if m.group(2) or (m.group(1) and m.group(4)):      # "= -4,900" / "= (4,900)": keep the sign
            result = -result
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        if abs(value - float(result)) > tolerance:
            return f"calculation gives {value:.6g}, not the stated {stated}"
        canon_res = _canon(m.group(3))
        allowed.add(canon_res)
        if value < 0:
            for cm in _NUM.finditer(claim):
                if _canon(cm.group(3)) == canon_res:
                    claim_neg = bool(cm.group(2)) or (bool(cm.group(1)) and bool(cm.group(4)))
                    if not claim_neg and not _claims_negative_in_words(claim, cm.start()):
                        return f"calculated result is negative ({stated}) but the claim states it as positive"
    extra = [v for v, _ in numbers_in(claim) if v not in allowed and v not in evidence_values]
    if extra:
        return f"claim number(s) {extra} are neither cited nor the calculated result"
    return None


# --------------------------------------------------------------------------- #
# 4. NLI verifier
# --------------------------------------------------------------------------- #
ClaimStatus = Literal["SUPPORTED", "DERIVED", "UNCITED", "INVALID_CITATION", "NUMERIC_MISMATCH",
                      "CONTRADICTED", "UNSUPPORTED"]
PASSING: set[str] = {"SUPPORTED", "DERIVED"}


@dataclass
class ClaimVerdict:
    text: str
    citations: list[Citation]
    status: ClaimStatus
    reason: str
    entailment: float | None = None
    contradiction: float | None = None
    neutral: float | None = None
    premise: str | None = None
    calculation: str | None = None
    invalid_citations: int = 0


@dataclass
class VerifiedAnswer:
    status: Literal["verified", "partial", "rejected", "abstained"]
    answer: str
    claims: list[ClaimVerdict]
    references: list[dict]
    timings_ms: dict[str, float] = field(default_factory=dict)   # per call: safe under concurrency

    @property
    def answered(self) -> bool:
        return self.status in ("verified", "partial")

    @property
    def passed(self) -> list[ClaimVerdict]:
        return [c for c in self.claims if c.status in PASSING]

    @property
    def faithfulness(self) -> float | None:
        return len(self.passed) / len(self.claims) if self.claims else None


@lru_cache(maxsize=1)
def load_nli_model(model_name: str = NLI_MODEL):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class FaithfulnessVerifier:
    """Citation integrity -> numeric checks -> NLI, per claim. All NLI pairs go in one batch."""

    def __init__(self, nli_model: str = NLI_MODEL, entailment_threshold: float = ENTAILMENT_THRESHOLD,
                 contradiction_threshold: float = CONTRADICTION_THRESHOLD, nli_cross_encoder=None) -> None:
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.nli = nli_cross_encoder if nli_cross_encoder is not None else load_nli_model(nli_model)
        config = getattr(getattr(self.nli, "model", None), "config", None)
        id2label = getattr(config, "id2label", None)
        labels = {str(v).lower(): int(k) for k, v in (id2label or {}).items()}
        if not {"entailment", "contradiction", "neutral"} <= labels.keys():
            # Never assume a label order: a wrong order silently swaps "supported" and "contradicted".
            raise ValueError(f"NLI model config lacks entailment/neutral/contradiction labels: {id2label}")
        self.label_to_idx = labels

    def verify(self, response: GroundedResponse, retrieved: list[NodeWithScore],
               known_ids: set[str] | None = None) -> VerifiedAnswer:
        if response.insufficient_evidence or not response.claims:
            dropped = [ClaimVerdict(c.text, c.citations, "UNSUPPORTED", "model declared insufficient evidence")
                       for c in response.claims]
            return VerifiedAnswer("abstained", "Insufficient evidence in the indexed documents to answer.",
                                  dropped, [])
        supplied = {chunk_id(n.node): n.node for n in retrieved}
        verdicts: list[ClaimVerdict] = []
        nli_jobs: list[tuple[int, str]] = []                        # (verdict index, premise)
        timings: dict[str, float] = {}

        t = time.perf_counter()
        for claim in response.claims:
            v = ClaimVerdict(claim.text, claim.citations, "UNSUPPORTED", "", calculation=claim.calculation)
            verdicts.append(v)
            if not claim.citations:
                v.status, v.reason = "UNCITED", "claim has no citation"
                continue
            checks = [validate_citation(c, supplied, known_ids) for c in claim.citations]
            bad = [f"{c.citation.chunk_id}: {c.reason}" for c in checks if not c.valid]
            if bad:
                # Rejected, never repaired: a claim with any invalid citation is not shown.
                v.status, v.reason, v.invalid_citations = "INVALID_CITATION", "; ".join(bad), len(bad)
                continue
            # Joint premise: a claim may need several citations together (e.g. a comparison).
            v.premise = " ".join(dict.fromkeys(evidence_window(c) for c in checks))
            if claim.calculation:
                problem = check_calculation(claim.text, claim.calculation, v.premise)
                if problem:
                    v.status, v.reason = "NUMERIC_MISMATCH", problem
                    continue
                semantic = check_operands(claim.text, claim.calculation, v.premise, checks)
                if semantic is None:
                    sc = check_sign_and_currency(claim.text, v.premise)
                    semantic = ("NUMERIC_MISMATCH", sc) if sc else None
                if semantic:
                    v.status, v.reason = semantic
                    continue
                v.status, v.reason = "DERIVED", ("arithmetic reproduced; operands match the claim's metrics, "
                                                 "years and signs (NLI not applicable)")
                continue
            problem = check_numbers(claim.text, v.premise, checks)
            if problem:
                v.status, v.reason = problem
                continue
            nli_jobs.append((len(verdicts) - 1, v.premise))
        timings["citation_validation"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        if nli_jobs:
            logits = np.asarray(self.nli.predict([(p, verdicts[i].text) for i, p in nli_jobs],
                                                 show_progress_bar=False), dtype=np.float64)
            probs = _softmax(logits.reshape(len(nli_jobs), -1))
            for (i, _), p in zip(nli_jobs, probs):
                v = verdicts[i]
                v.entailment = float(p[self.label_to_idx["entailment"]])
                v.contradiction = float(p[self.label_to_idx["contradiction"]])
                v.neutral = float(p[self.label_to_idx["neutral"]])
                if v.contradiction >= self.contradiction_threshold and v.contradiction > v.entailment:
                    v.status, v.reason = "CONTRADICTED", f"NLI contradiction {v.contradiction:.2f}"
                elif v.entailment >= self.entailment_threshold and v.entailment > v.contradiction:
                    v.status, v.reason = "SUPPORTED", f"NLI entailment {v.entailment:.2f}"
                else:
                    v.status, v.reason = "UNSUPPORTED", (f"NLI insufficient (entail {v.entailment:.2f}, "
                                                         f"neutral {v.neutral:.2f})")
        timings["nli"] = (time.perf_counter() - t) * 1000
        answer = build_answer(verdicts)
        answer.timings_ms = timings
        return answer


def build_answer(verdicts: list[ClaimVerdict]) -> VerifiedAnswer:
    """The displayed answer is assembled ONLY from passing claims, with numbered references."""
    refs: list[dict] = []
    ref_no: dict[tuple, int] = {}
    sentences = []
    for v in verdicts:
        if v.status not in PASSING:
            continue
        marks = []
        for c in v.citations:
            key = (c.chunk_id, c.page_number)
            if key not in ref_no:
                ref_no[key] = len(refs) + 1
                refs.append({"ref": ref_no[key], "chunk_id": c.chunk_id, "page_number": c.page_number,
                             "evidence_quote": c.evidence_quote})
            marks.append(f"[{ref_no[key]}]")
        sentences.append(f"{v.text.rstrip()} {''.join(dict.fromkeys(marks))}")
    passed = sum(v.status in PASSING for v in verdicts)
    if passed == 0:
        return VerifiedAnswer("rejected", "Insufficient verified evidence: every generated claim failed "
                              "citation or faithfulness checks.", verdicts, [])
    status = "verified" if passed == len(verdicts) else "partial"
    return VerifiedAnswer(status, " ".join(sentences), verdicts, refs)


# --------------------------------------------------------------------------- #
# 5. End-to-end pipeline (used by the API and the benchmark)
# --------------------------------------------------------------------------- #
@dataclass
class PipelineResult:
    question: str
    status: str                       # verified | partial | rejected | abstained | retrieval_only | generation_failed
    answer: str | None
    claims: list[ClaimVerdict]
    references: list[dict]
    sources: list[NodeWithScore]
    cache_hit: bool = False
    cache_similarity: float | None = None
    cache_matched_query: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    error_kind: str | None = None

    @property
    def answered(self) -> bool:
        return self.status in ("verified", "partial")

    @property
    def insufficient_evidence(self) -> bool:
        return self.status in ("rejected", "abstained")


def known_entities(nodes: Iterable[BaseNode]) -> list[str]:
    """First word of each company name + ticker, from the document labels (for cache guards)."""
    out = set()
    for label in {n.metadata.get("document", "") for n in nodes}:
        name = re.split(r"[,(|]", label)[0].strip()
        if name:
            out.add(name.split()[0])
        out.update(re.findall(r"\(([A-Z]{2,5})\)", label))
    return sorted(out)


class GroundedRAGPipeline:
    """cache lookup -> BM25 + dense -> RRF top-20 -> rerank top-4 -> structured generation
    -> citation validation -> NLI -> cache store (verified answers only)."""

    def __init__(self, index: RerankedHybridIndex, verifier: FaithfulnessVerifier, llm=None,
                 cache: RedisSemanticCache | None = None, max_concurrent_inference: int | None = None) -> None:
        self.index, self.verifier, self.llm, self.cache = index, verifier, llm, cache
        self.known_ids = {chunk_id(n) for n in index.corpus.nodes}
        # CPU-bound models: limit concurrent inference so threads don't oversubscribe the cores.
        limit = max_concurrent_inference
        if limit is None:
            limit = int(os.getenv("MAX_CONCURRENT_INFERENCE", "2"))
        if limit < 1:
            raise ValueError("MAX_CONCURRENT_INFERENCE must be positive")
        self._inference = threading.BoundedSemaphore(limit)

    def scope(self, document_ids: Iterable[str] | None) -> CacheScope:
        version = PIPELINE_VERSION
        if isinstance(self.index, RerankedHybridIndex) and self.index.reranker is None:
            version += "/no-rerank"
        return CacheScope(version, self.index.corpus.version, tuple(sorted(set(document_ids or []))))

    def answer(self, question: str, document_ids: Iterable[str] | None = None,
               use_cache: bool = True) -> PipelineResult:
        timings: dict[str, float] = {}
        t_total = time.perf_counter()
        document_ids = sorted(set(document_ids or [])) or None
        scope = self.scope(document_ids)

        t = time.perf_counter()
        with self._inference:
            timings["embedding_queue"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            qvec = self.index.embed_model.get_query_embedding(question)
        timings["query_embedding"] = (time.perf_counter() - t) * 1000

        if use_cache and self.cache is not None and self.cache.enabled:
            t = time.perf_counter()
            hit = self.cache.lookup(question, np.asarray(qvec, dtype=np.float32), scope)
            timings["cache_lookup"] = (time.perf_counter() - t) * 1000
            if hit is not None:
                result = result_from_cache(question, hit.payload, self.index.corpus)
                result.cache_hit, result.cache_similarity = True, hit.similarity
                result.cache_matched_query = hit.matched_query
                timings["total"] = (time.perf_counter() - t_total) * 1000
                result.timings_ms = timings
                return result

        with self._inference:
            trace = self.index.retrieve_with_trace(QueryBundle(query_str=question, embedding=qvec),
                                                   TOP_K, document_ids)
        timings.update(trace.timings_ms)
        result = PipelineResult(question, "retrieval_only", None, [], [], trace.final)
        if self.llm is None:
            timings["total"] = (time.perf_counter() - t_total) * 1000
            result.timings_ms = timings
            return result

        gen = generate_structured_answer(self.llm, question, trace.final)
        timings["generation"] = gen.latency_ms
        if gen.response is None:
            result.status, result.error, result.error_kind = "generation_failed", gen.error, gen.error_kind
            timings["total"] = (time.perf_counter() - t_total) * 1000
            result.timings_ms = timings
            return result

        with self._inference:
            verified = self.verifier.verify(gen.response, trace.final, self.known_ids)
        timings.update(verified.timings_ms)
        result.status, result.answer = verified.status, verified.answer
        result.claims, result.references = verified.claims, verified.references

        # Cache policy: only fully verified answers (every claim passed). Partial answers,
        # abstentions and failures are recomputed next time.
        if use_cache and self.cache is not None and verified.status == "verified":
            t = time.perf_counter()
            self.cache.store(question, np.asarray(qvec, dtype=np.float32), scope, result_to_payload(result))
            timings["cache_store"] = (time.perf_counter() - t) * 1000
        timings["total"] = (time.perf_counter() - t_total) * 1000
        result.timings_ms = timings
        return result


def result_to_payload(r: PipelineResult) -> dict:
    return {"status": r.status, "answer": r.answer, "references": r.references,
            "claims": [{**asdict(c), "citations": [x.model_dump() for x in c.citations]} for c in r.claims],
            "sources": [[chunk_id(n.node), n.score] for n in r.sources]}


def result_from_cache(question: str, payload: dict, corpus: Corpus) -> PipelineResult:
    by_id = {chunk_id(n): n for n in corpus.nodes}
    claims = [ClaimVerdict(**{**c, "citations": [Citation(**x) for x in c["citations"]]}) for c in payload["claims"]]
    sources = [NodeWithScore(node=by_id[cid], score=s) for cid, s in payload["sources"] if cid in by_id]
    return PipelineResult(question, payload["status"], payload["answer"], claims, payload["references"], sources)


def build_index(pdf_paths: list[Path]) -> RerankedHybridIndex:
    """Build the corpus, or reload it when a persistent Qdrant already holds this exact corpus version.

    Persistent modes (QDRANT_URL / QDRANT_PATH) keep a docstore + manifest in LARP_STORAGE_DIR so a
    restart skips re-embedding; a changed PDF changes the corpus version and forces a rebuild.
    """
    setting = os.getenv("RERANK_ENABLED", "true").strip().lower()
    if setting not in {"true", "false"}:
        raise ValueError("RERANK_ENABLED must be true or false")
    index = RerankedHybridIndex(rerank_enabled=setting == "true")
    persistent = bool(os.getenv("QDRANT_URL") or os.getenv("QDRANT_PATH"))
    store_dir = Path(os.getenv("LARP_STORAGE_DIR", ROOT / "storage"))
    manifest_path = store_dir / "manifest.json"
    version = corpus_version(pdf_paths)
    if persistent and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("corpus_version") == version and index.dense.count() == manifest.get("nodes"):
            docstore = SimpleDocumentStore.from_persist_path(str(store_dir / "docstore.json"))
            nodes = sorted((n for n in docstore.docs.values() if n.metadata.get("content_type") != "table"),
                           key=lambda n: n.metadata["chunk_id"])
            index.dense.attach()
            index.attach_corpus(Corpus([], nodes, docstore, version))
            log.info("reloaded corpus %s (%d nodes) from %s", version, len(nodes), store_dir)
            return index
    index.build_from_pdfs(pdf_paths)
    if persistent:
        store_dir.mkdir(parents=True, exist_ok=True)
        index.corpus.docstore.persist(str(store_dir / "docstore.json"))
        manifest_path.write_text(json.dumps({"corpus_version": version, "nodes": len(index.corpus.nodes),
                                             "collection": index.dense.collection}), encoding="utf-8")
    return index


# --------------------------------------------------------------------------- #
# 6. Evaluation
# --------------------------------------------------------------------------- #
def evaluate_grounded(pipeline: GroundedRAGPipeline, eval_path: Path, llm_delay: float = 0.0,
                      contexts_out: dict | None = None) -> dict:
    """Quality run with the cache DISABLED, so every question exercises the full pipeline."""
    items = json.loads(eval_path.read_text(encoding="utf-8"))["items"]
    rows: list[dict] = []
    stage_ms: dict[str, list[float]] = {}
    for item in items:
        res = pipeline.answer(item["user_input"], use_cache=False)
        if contexts_out is not None:
            contexts_out[item["user_input"]] = [llm_text(n.node) for n in res.sources]
        for k, v in res.timings_ms.items():
            stage_ms.setdefault(k, []).append(v)
        row = {"id": item["id"], "category": item["category"], "answerable": item.get("answerable", True),
               "split": item.get("split"), **retrieval_metrics(item, res.sources), "status": res.status}
        if res.status == "generation_failed":
            row["llm_error"] = f"{res.error_kind}: {res.error}"
        elif res.status != "retrieval_only":
            citations = [c for v in res.claims for c in v.citations]
            row.update(
                answer=res.answer, claims=len(res.claims), claims_passed=sum(v.status in PASSING for v in res.claims),
                citations=len(citations),
                citations_valid=len(citations) - sum(v.invalid_citations for v in res.claims),
                uncited_claims=sum(v.status == "UNCITED" for v in res.claims),
                rejected_claims=[{"text": v.text, "status": v.status, "reason": v.reason}
                                 for v in res.claims if v.status not in PASSING],
            )
            row["answer_score"], row["distractor_hit"], row["refused"] = score_answer(
                res.answer if res.answered else "insufficient evidence", item)
        if llm_delay:
            time.sleep(llm_delay)
        rows.append(row)

    summary = retrieval_summary(rows, stage_ms.get("total", []))
    summary.pop("retrieval_p50_ms"), summary.pop("retrieval_p95_ms")
    graded = [r for r in rows if "answer_score" in r]
    answerable = [r for r in graded if r["answerable"]]
    unanswerable = [r for r in graded if not r["answerable"]]
    n_claims = sum(r["claims"] for r in graded)
    n_cit = sum(r["citations"] for r in graded)
    summary.update({
        "llm_answered": f"{len(graded)}/{len(rows)}",
        "generation_failures": sum(r["status"] == "generation_failed" for r in rows),
        "answer_accuracy": _mean([r["answer_score"] for r in graded]),
        "answer_coverage": _mean([r["status"] in ("verified", "partial") for r in answerable]),
        "correct_abstention_rate": _mean([r["status"] in ("rejected", "abstained") for r in unanswerable]),
        "false_refusals": sum(r["refused"] for r in answerable),
        "distractor_hits": sum(r["distractor_hit"] for r in graded),
        "citation_validity_rate": (sum(r["citations_valid"] for r in graded) / n_cit) if n_cit else None,
        "unsupported_claim_rate": (1 - sum(r["claims_passed"] for r in graded) / n_claims) if n_claims else None,
        "claims_total": n_claims,
    })
    for k, v in stage_ms.items():
        summary[f"{k}_p50_ms"] = percentile(v, 50)
        if k in ("total", "rerank", "generation", "nli"):
            summary[f"{k}_p95_ms"] = percentile(v, 95)
    summary["retrieval_p50_ms"] = percentile([sum(t) for t in zip(*(stage_ms.get(k, []) for k in
                                              ("bm25", "dense", "rrf", "rerank")))], 50)
    return {"summary": summary, "by_category": by_category(rows), "questions": rows}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_verify_demo(verifier: FaithfulnessVerifier) -> None:
    """Offline demo of every claim status on one hand-built table row (no LLM needed)."""
    from rag_core import make_node
    row = make_node(
        "Net income | Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238",
        chunk_id="demo:p3:table:01:row:12", document_id="demo", source_filename="demo.pdf",
        document_version="0", page_numbers=[3], page_spans=[[3, 0, 80]], content_type="table_row",
        chunk_index=12, visible={"document": "Corvane Systems, Inc. (CRVN)", "table": "CONSOLIDATED STATEMENTS "
                                 "OF OPERATIONS", "units": "presented in millions of U.S. dollars"},
        extra={"row_label": "Net income", "row_cells": [["Years ended Dec 31, 2024", "45,103"],
                                                        ["Years ended Dec 31, 2023", "41,238"]]})
    cite = lambda q, page=3, cid="demo:p3:table:01:row:12": [Citation(chunk_id=cid, page_number=page, evidence_quote=q)]
    response = GroundedResponse(claims=[
        Claim(text="Corvane Systems' net income for fiscal 2023 was $41,238 million.",
              citations=cite("Years ended Dec 31, 2023: 41,238")),
        Claim(text="Corvane Systems' net income for fiscal 2023 was $45,103 million.",
              citations=cite("Years ended Dec 31, 2024: 45,103")),
        Claim(text="Corvane Systems' net income grew from 41,238 to 45,103, an increase of 9.4%.",
              citations=cite("Years ended Dec 31, 2024: 45,103 | Years ended Dec 31, 2023: 41,238"),
              calculation="(45,103 - 41,238) / 41,238 * 100 = 9.4"),
        Claim(text="Corvane Systems' net income for fiscal 2023 was $41,238 million.",
              citations=cite("Years ended Dec 31, 2023: 41,238", page=9)),
        Claim(text="Corvane Systems' net income for fiscal 2023 was $41,238 million.",
              citations=cite("Net income was 41,238 in 2023")),
        Claim(text="Corvane's CEO is Jane Doe.", citations=[]),
    ])
    verified = verifier.verify(response, [NodeWithScore(node=row, score=1.0)])
    print(f"\nVERIFICATION DEMO   [NLI={NLI_MODEL}, entail>={verifier.entailment_threshold}]")
    print("-" * 100)
    for v in verified.claims:
        print(f"  [{v.status:<16}] {v.text}\n      {v.reason}")
    print("-" * 100)
    print(f"  status={verified.status}  answer: {verified.answer}")


def make_pipeline(pdfs: list[Path], llm, use_cache: bool = True) -> GroundedRAGPipeline:
    index = build_index(pdfs)
    cache = RedisSemanticCache(embedder=index.embed_model, known_entities=known_entities(index.corpus.nodes)) \
        if use_cache else None
    return GroundedRAGPipeline(index, FaithfulnessVerifier(), llm, cache)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: grounded citations + NLI verification")
    add_common_args(parser)
    parser.add_argument("--demo-verify", action="store_true", help="offline verification demo")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.demo_verify:
        run_verify_demo(FaithfulnessVerifier())
        return

    eval_path, pdfs = EVAL_SETS[args.eval]
    llm = None if args.retrieval_only else build_llm_client(args.provider)
    print(f"[1/2] Building pipeline over {len(pdfs)} documents (LLM={getattr(llm, 'model', None)}) ...")
    t0 = time.perf_counter()
    pipeline = make_pipeline(pdfs, llm, use_cache=False)
    build_ms = (time.perf_counter() - t0) * 1000

    if args.ask:
        res = pipeline.answer(args.ask, use_cache=False)
        print(f"status={res.status}  timings={ {k: round(v) for k, v in res.timings_ms.items()} }")
        for n in res.sources:
            print(f"  source {chunk_id(n.node):<44} pages={node_pages(n.node)} score={n.score:.3f}")
        for v in res.claims:
            print(f"  [{v.status:<16}] {v.text}  ({v.reason})")
        print(f"\nAnswer: {res.answer}")
        if res.error:
            print(f"Error: {res.error_kind}: {res.error}")
        return

    if llm is None:
        raise SystemExit("[X] Phase 5 evaluation needs an LLM (set GEMINI_API_KEY) -- or use --demo-verify")
    print(f"[2/2] Evaluating against {eval_path.name} ...")
    report = evaluate_grounded(pipeline, eval_path, args.llm_delay)
    config = {"eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(pipeline.index.corpus.nodes),
              "index_build_ms": build_ms, "mode": f"grounded+NLI ({llm.model})", "chunking": "structured (Phase 2)",
              "retrieval": f"hybrid BM25+dense (RRF top {RERANK_CANDIDATES}) -> "
                           f"{RERANK_MODEL if pipeline.index.reranker is not None else 'fused'} top {TOP_K}",
              "verifier": NLI_MODEL, "entailment_threshold": ENTAILMENT_THRESHOLD, "cache": "disabled",
              "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model,
              "corpus_version": pipeline.index.corpus.version, **run_metadata()}
    print_report(report, config, title="PHASE 5 -- GROUNDED CITATIONS + NLI VERIFICATION")
    print(f"\nSaved -> {save_results('phase5_grounded', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
