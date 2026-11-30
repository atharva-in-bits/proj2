"""
Phase 4: Cross-encoder reranking (20 -> 4) and a Redis semantic cache.

Reranking: the top-20 RRF candidates are re-scored by `BAAI/bge-reranker-base`, which reads
the query and the passage TOGETHER (a cross-encoder), unlike the bi-encoder used for search.
It is wrapped as a LlamaIndex `BaseNodePostprocessor`; the scoring logic stays explicit.

Semantic cache: a cached answer is reused when a new query is
  (1) in the same cache scope   -- same pipeline version, corpus version and document filter,
  (2) guard-compatible          -- same years, quarters, numbers, identifiers, entities, negation,
  (3) semantically close        -- cosine(query embeddings) >= threshold.
Scope is part of the Redis KEY, so an answer computed over old documents or another document
filter is unreachable by construction, not just filtered out.

Run:
  python phase4_rerank_cache.py --demo-cache
  python phase4_rerank_cache.py --retrieval-only
  python phase4_rerank_cache.py --ask "What was Corvane's net income in 2023?" --show-chunks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable
from urllib.parse import urlsplit

import numpy as np
import redis
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from pydantic import Field, PrivateAttr

from phase1_naive_rag import (
    EVAL_SETS, ROOT, TOP_K, add_common_args, build_llm_client, evaluate, print_report, run_metadata,
    retrieval_metrics, save_results,
)
from phase3_hybrid_rag import CANDIDATES, RRF_K, HybridIndex
from rag_core import EMBED_MODEL, chunk_id, llm_text, node_pages

log = logging.getLogger("larp.phase4")

RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = CANDIDATES          # 20 fused candidates in
RERANK_MAX_LENGTH = 512                 # XLM-R position limit; longer pairs are truncated (passage tail)

CACHE_NAMESPACE = "larp:semcache:"
DEFAULT_CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", os.getenv("REDIS_TTL_SECONDS", "3600")))
DEFAULT_CACHE_THRESHOLD = float(os.getenv("CACHE_THRESHOLD", "0.94"))
DEFAULT_CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))


# --------------------------------------------------------------------------- #
# Cross-encoder reranker
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_cross_encoder(model_name: str = RERANK_MODEL):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, max_length=RERANK_MAX_LENGTH)


def rerank_text(node) -> str:
    """Passage shown to the cross-encoder: document, table title (or section), raw text.

    The units caption is left out: it says nothing about relevance but adds ~20 tokens to every
    pair. Measured on eval v2 (D-016): vs the full header, fact recall 0.841 -> 0.884, MRR 0.826 ->
    0.837, rerank latency -16%. (Chosen after looking at that eval, so treat it as tuned on it.)
    """
    m = node.metadata
    return "\n".join(x for x in (m.get("document"), m.get("table") or m.get("section"), node.text) if x)


class CrossEncoderReranker(BaseNodePostprocessor):
    """LlamaIndex node postprocessor: score (query, passage) pairs in one batch, keep the top_n.

    Metadata is untouched: the same node objects come out, only their score changes to the
    cross-encoder relevance.
    """

    model_name: str = Field(default=RERANK_MODEL)
    top_n: int = Field(default=TOP_K)
    batch_size: int = Field(default=32)
    _model: Any = PrivateAttr()

    def __init__(self, model_name: str = RERANK_MODEL, top_n: int = TOP_K, model: Any = None,
                 batch_size: int = 32) -> None:
        super().__init__(model_name=model_name, top_n=top_n, batch_size=batch_size)
        self._model = model if model is not None else load_cross_encoder(model_name)

    @classmethod
    def class_name(cls) -> str:
        return "CrossEncoderReranker"

    def _postprocess_nodes(self, nodes: list[NodeWithScore],
                           query_bundle: QueryBundle | None = None) -> list[NodeWithScore]:
        if query_bundle is None:
            raise ValueError("CrossEncoderReranker needs the query")
        if not nodes:
            return []
        pairs = [(query_bundle.query_str, rerank_text(n.node)) for n in nodes]
        scores = np.asarray(self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False),
                            dtype=np.float64).reshape(-1)
        ranked = sorted(zip(nodes, scores), key=lambda x: (-x[1], x[0].node.node_id))
        return [NodeWithScore(node=n.node, score=float(s)) for n, s in ranked[:self.top_n]]


@dataclass
class RetrievalTrace:
    """Everything one retrieval produced, for the API response and the benchmark."""
    final: list[NodeWithScore]
    candidates: list[NodeWithScore]               # fused results before optional reranking
    timings_ms: dict[str, float] = field(default_factory=dict)


class RerankedHybridIndex(HybridIndex):
    """Retrieve fused hybrid candidates and optionally rescore them with a cross-encoder."""

    def __init__(self, dense=None, reranker: CrossEncoderReranker | None = None,
                 candidates: int = RERANK_CANDIDATES, *, rerank_enabled: bool = True) -> None:
        super().__init__(dense)
        self.reranker = (reranker or CrossEncoderReranker()) if rerank_enabled else None
        self.candidates = candidates

    def diagnose(self, item: dict) -> dict:
        """Report each candidate's rank within the retained list at each stage."""
        bundle = QueryBundle(item["user_input"])
        hybrid = self.hybrid_retriever(None, self.candidates)
        fused = hybrid.retrieve(bundle)
        stages = {**hybrid.candidate_lists, "fused": fused}
        if self.reranker is not None:
            # Reuse the loaded model; keep all candidates for inspection instead of truncating at four.
            inspect = self.reranker.model_copy(update={"top_n": len(fused)})
            stages["reranked"] = inspect.postprocess_nodes(fused, query_bundle=bundle)
        candidates = {}
        for stage, hits in stages.items():
            for rank, hit in enumerate(hits, 1):
                cid = chunk_id(hit.node)
                if cid not in candidates:
                    metrics = retrieval_metrics(item, [hit])
                    candidates[cid] = {"pages": node_pages(hit.node), "page_hit": metrics.get("page_hit"),
                                       "facts_present": [fact for fact in item.get("key_facts", [])
                                                         if fact not in metrics.get("facts_missing", [])],
                                       "ranks": {}}
                candidates[cid]["ranks"][stage] = rank
        return {"id": item["id"], "question": item["user_input"], "candidates": candidates}

    def retrieve_with_trace(self, query: str | QueryBundle, k: int = TOP_K,
                            document_ids: Iterable[str] | None = None) -> RetrievalTrace:
        bundle = query if isinstance(query, QueryBundle) else QueryBundle(query)
        hybrid = self.hybrid_retriever(document_ids, self.candidates)
        candidates = hybrid.retrieve(bundle)
        if self.reranker is None:
            return RetrievalTrace(candidates[:k], candidates, {**hybrid.timings_ms, "rerank": 0.0})
        t = time.perf_counter()
        final = self.reranker.postprocess_nodes(candidates, query_bundle=bundle)[:k]
        timings = {**hybrid.timings_ms, "rerank": (time.perf_counter() - t) * 1000}
        return RetrievalTrace(final, candidates, timings)

    def search(self, question, k: int = TOP_K, document_ids=None) -> list[NodeWithScore]:
        return self.retrieve_with_trace(question, k, document_ids).final


# --------------------------------------------------------------------------- #
# Guard signature: what must match EXACTLY for two queries to share an answer
# --------------------------------------------------------------------------- #
_YEAR = re.compile(r"(?<![\d,.])(?:19|20)\d{2}(?!\d|,\d|\.\d)")   # "in 2023." is a year; "2,023" / "20.23" are not
_FISCAL_SHORT = re.compile(r"\bfy\s*'?(\d{2})(?!\d)", re.IGNORECASE)           # FY23 -> 2023
_QUARTER = re.compile(r"\bq([1-4])\b|\b(first|second|third|fourth)\s+quarter\b", re.IGNORECASE)
_CODE = re.compile(r"\b(?=[A-Za-z0-9._-]*\d)(?=[A-Za-z0-9._-]*[A-Za-z])[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)+\b")
_UPPER_ID = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")                    # ERR_CONNECTION_RESET
_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?%?")
_TICKER = re.compile(r"\b[A-Z]{2,5}\b")
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+(?:['’]s)?\b")
_NEGATION = re.compile(r"\b(?:not|no|never|without|except|excluding|neither|nor)\b|n['’]t\b", re.IGNORECASE)
_QUARTER_WORDS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
# Capitalized words that carry no entity meaning (question words, sentence starters).
_NOT_ENTITIES = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "was",
                 "were", "did", "does", "do", "can", "could", "tell", "give", "list", "show", "compare",
                 "describe", "explain", "summarize", "please", "the", "a", "an", "in", "for", "of", "and",
                 "fiscal", "year", "quarter"}


# Financial meaning that embeddings blur. Measured with the BGE query embedder used here on
# "What was Corvane Systems X in 2023?" pairs (tests/test_integration.py::
# test_bge_similarity_alone_cannot_separate_incompatible_queries): operating vs net income 0.952,
# revenue vs profit 0.964, gross vs net profit 0.975 -- all ABOVE the 0.94 threshold, so similarity
# alone would serve the wrong answer. Increase vs decrease (0.930) and highest vs lowest (0.857)
# fall below it on that phrasing, but only just; guards make the result independent of phrasing.
# Each phrase maps to a canonical concept; synonyms share a concept so paraphrases still hit.
# Matching is longest-phrase-first, so "net income" is consumed before "income".
_METRIC_SYNONYMS: dict[str, str] = {
    # income statement
    "revenue": "revenue", "revenues": "revenue", "sales": "revenue", "net sales": "revenue",
    "turnover": "revenue", "top line": "revenue", "total revenue": "revenue", "total revenues": "revenue",
    "gross profit": "gross_profit", "gross margin": "gross_margin",
    "operating income": "operating_income", "operating profit": "operating_income",
    "income from operations": "operating_income", "operating earnings": "operating_income",
    "operating loss": "operating_income",
    "operating margin": "operating_margin", "operating expenses": "operating_expenses", "opex": "operating_expenses",
    "net income": "net_income", "net earnings": "net_income", "net profit": "net_income", "bottom line": "net_income",
    "net loss": "net_income", "net earnings (loss)": "net_income",
    "net margin": "net_margin", "profit margin": "net_margin",
    "pre-tax income": "pretax_income", "pretax income": "pretax_income", "income before taxes": "pretax_income",
    "income before income taxes": "pretax_income", "earnings before income taxes": "pretax_income",
    "ebitda": "ebitda", "ebit": "ebit",
    "eps": "eps", "earnings per share": "eps", "diluted eps": "eps_diluted", "diluted earnings per share": "eps_diluted",
    "cost of revenue": "cost_of_revenue", "cost of sales": "cost_of_revenue", "cost of goods sold": "cost_of_revenue",
    "cogs": "cost_of_revenue",
    "research and development": "rnd", "r&d": "rnd",
    "income tax": "income_tax", "income taxes": "income_tax", "tax expense": "income_tax", "tax rate": "tax_rate",
    "effective tax rate": "tax_rate", "interest expense": "interest_expense",
    "depreciation": "depreciation", "amortization": "amortization",
    # balance sheet / cash flow
    "total assets": "total_assets", "assets": "assets", "total liabilities": "total_liabilities",
    "liabilities": "liabilities", "shareholders' equity": "equity", "stockholders' equity": "equity",
    "shareholders equity": "equity", "total equity": "equity", "equity": "equity", "book value": "equity",
    "net worth": "equity",
    "cash and cash equivalents": "cash", "cash": "cash", "debt": "debt", "long-term debt": "long_term_debt",
    "borrowings": "debt", "inventory": "inventory", "inventories": "inventory", "goodwill": "goodwill",
    "accounts receivable": "receivables", "receivables": "receivables", "accounts payable": "payables",
    "retained earnings": "retained_earnings", "working capital": "working_capital",
    "operating cash flow": "operating_cash_flow", "cash flow from operations": "operating_cash_flow",
    "cash from operations": "operating_cash_flow", "free cash flow": "free_cash_flow", "cash flow": "cash_flow",
    "capital expenditures": "capex", "capital expenditure": "capex", "capex": "capex",
    "dividends": "dividends", "dividend": "dividends", "share repurchases": "buybacks", "buybacks": "buybacks",
    "buyback": "buybacks", "repurchases": "buybacks",
    # deliberately generic words: kept distinct from every specific metric above
    "income": "income_generic", "profit": "profit_generic", "profits": "profit_generic",
    "earnings": "earnings_generic", "margin": "margin_generic", "loss": "loss_generic", "losses": "loss_generic",
    "expenses": "expenses_generic", "costs": "expenses_generic",
}
_METRIC_RE = re.compile(r"(?<![\w-])(?:" + "|".join(
    re.escape(p) for p in sorted(_METRIC_SYNONYMS, key=len, reverse=True)) + r")(?![\w-])")
# Direction words: "highest" vs "lowest", "increase" vs "decrease". Comparatives share the
# superlative's polarity ("higher" ~ "highest").
_POLARITY_WORDS: dict[str, str] = {
    **dict.fromkeys(["highest", "largest", "biggest", "greatest", "maximum", "max", "most", "peak",
                     "higher", "larger", "bigger", "greater", "more", "best", "strongest"], "max"),
    **dict.fromkeys(["lowest", "smallest", "least", "minimum", "min", "fewest", "lower", "smaller",
                     "fewer", "less", "worst", "weakest"], "min"),
    **dict.fromkeys(["increase", "increased", "increases", "increasing", "grow", "grew", "grown", "growth",
                     "rise", "rose", "risen", "rising", "gain", "gained", "improve", "improved",
                     "improvement"], "up"),
    **dict.fromkeys(["decrease", "decreased", "decreases", "decreasing", "decline", "declined", "declining",
                     "fall", "fell", "fallen", "falling", "drop", "dropped", "reduce", "reduced", "reduction",
                     "shrink", "shrank", "deteriorate", "deteriorated"], "down"),
}
def metric_concepts(text: str) -> set[str]:
    """Canonical financial concepts named in `text` ("Net earnings (loss)" -> {"net_income"}).
    Shared by the cache guards and the Phase 5 operand-semantics check."""
    return {_METRIC_SYNONYMS[m] for m in _METRIC_RE.findall(text.lower().replace("’", "'"))}


# Deliberately NOT listed: "up", "down", "top", "bottom" -- too often idiomatic ("make up", "top of
# page"), and every extra word only lowers the hit rate.
_POLARITY_RE = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, _POLARITY_WORDS), key=len, reverse=True)) + r")\b")
# What KIND of number is asked for: a level, a change, a percentage/ratio.
_MEASURE_WORDS = {"percent": "percent", "percentage": "percent", "%": "percent", "ratio": "ratio",
                  "rate": "ratio", "per share": "per_share", "average": "average",
                  "change": "change", "difference": "change"}
_MEASURE_RE = re.compile(r"(?<!\w)(?:per share|percentage|percent|ratio|rate|average|change|difference|%)(?!\w)")
_PERIODICITY = {"quarterly": "quarter", "quarter": "quarter", "annual": "annual", "annually": "annual",
                "yearly": "annual", "full-year": "annual", "full year": "annual", "monthly": "month"}
_PERIODICITY_RE = re.compile(r"\b(?:quarterly|quarter|annual|annually|yearly|full-year|full year|monthly)\b")
_CURRENCY = {"$": "usd", "usd": "usd", "dollar": "usd", "dollars": "usd", "€": "eur", "eur": "eur",
             "euro": "eur", "euros": "eur", "£": "gbp", "gbp": "gbp", "pound": "gbp", "pounds": "gbp",
             "¥": "jpy", "yen": "jpy", "jpy": "jpy", "₹": "inr", "inr": "inr", "rupee": "inr", "rupees": "inr"}
_CURRENCY_RE = re.compile(r"[$€£¥₹]|\b(?:usd|dollars?|eur|euros?|gbp|pounds?|yen|jpy|inr|rupees?)\b")


# These qualifiers change the scope or accounting basis even when the metric is identical.
_FINANCIAL_QUALIFIERS = {
    "domestic": r"domestic", "international": r"international|foreign",
    "continuing": r"continuing operations", "discontinued": r"discontinued operations",
    "adjusted": r"adjusted", "non_gaap": r"non[- ]gaap", "unadjusted": r"unadjusted", "gaap": r"gaap",
    "pro_forma": r"pro[- ]forma", "budget": r"budget(?:ed)?", "forecast": r"forecast(?:ed)?|projected",
    "services": r"services?", "products": r"products?", "software": r"software", "hardware": r"hardware",
    "cloud": r"cloud", "subscription": r"subscriptions?",
}
_QUALIFIER_PATTERNS = {name: re.compile(rf"\b(?:{pattern})\b") for name, pattern in _FINANCIAL_QUALIFIERS.items()}


def extract_guard_signature(query: str, known_entities: Iterable[str] = ()) -> dict[str, Any]:
    """Exact-match features of a query. Two queries may share a cache entry only if ALL match.

    Embeddings place "Apple FY2023 revenue" and "Apple FY2024 revenue" very close together,
    so years, numbers, identifiers and entities are compared exactly instead. The same holds for
    financial meaning: metric (operating vs net income, revenue vs profit), direction (highest vs
    lowest, increase vs decrease), measure (level vs percentage vs change), periodicity and currency.
    A guard mismatch only ever causes a cache MISS, so being strict is the safe direction; the cost
    is a lower hit rate for paraphrases that use words outside the synonym tables.
    """
    years = set(_YEAR.findall(query)) | {f"20{m}" for m in _FISCAL_SHORT.findall(query)}
    quarters = {q or _QUARTER_WORDS[w.lower()] for q, w in _QUARTER.findall(query)}
    codes = {c.lower() for c in _CODE.findall(query) + _UPPER_ID.findall(query)}
    numbers = {n.replace(",", "") for n in _NUMBER.findall(query)} - years
    numbers -= {d for c in codes for d in re.findall(r"\d+", c)}            # digits inside ids
    # "EPS", "EBITDA", "USD" look like tickers but are metric/currency words, guarded below.
    tickers = {t for t in _TICKER.findall(query) if t.lower() not in _METRIC_SYNONYMS and t.lower() not in _CURRENCY}
    words = query.split()
    entities = set()
    for i, w in enumerate(words):
        m = _CAPITALIZED.fullmatch(w.strip("?.,:;!\"()'’"))     # "Systems'" -> "Systems"
        if m and i > 0:                                                    # skip the sentence's first word
            base = re.sub(r"['’]s$", "", m.group(0)).lower()
            if base not in _NOT_ENTITIES:
                entities.add(base)
    lowered = query.lower()
    entities |= {e.lower() for e in known_entities if re.search(rf"\b{re.escape(e.lower())}\b", lowered)}
    plain = lowered.replace("’", "'")
    metrics = {_METRIC_SYNONYMS[m] for m in _METRIC_RE.findall(plain)}
    measure = {_MEASURE_WORDS[w] for w in _MEASURE_RE.findall(plain)}
    if metrics & {"eps", "eps_diluted"}:
        measure.add("per_share")                    # "EPS" == "earnings per share"
    return {
        "years": sorted(years), "quarters": sorted(quarters), "numbers": sorted(numbers),
        "codes": sorted(codes), "tickers": sorted(tickers), "entities": sorted(entities),
        "qualifiers": sorted(name for name, pattern in _QUALIFIER_PATTERNS.items() if pattern.search(plain)),
        "negated": bool(_NEGATION.search(query)),
        "metrics": sorted(metrics),
        "polarity": sorted({_POLARITY_WORDS[w] for w in _POLARITY_RE.findall(plain)}),
        "measure": sorted(measure),
        "periodicity": sorted({_PERIODICITY[w] for w in _PERIODICITY_RE.findall(plain)}),
        "currency": sorted({_CURRENCY[c] for c in _CURRENCY_RE.findall(plain)}),
    }


# Kept for backward compatibility with the old Phase 4 API.
def extract_guard_tokens(query: str) -> list[str]:
    sig = extract_guard_signature(query)
    return sorted(set(sig["years"] + sig["numbers"] + sig["codes"]))


# --------------------------------------------------------------------------- #
# Redis semantic cache
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CacheScope:
    """Everything an answer depends on besides the question itself."""
    pipeline_version: str
    corpus_version: str
    document_ids: tuple[str, ...] = ()

    def prefix(self, namespace: str) -> str:
        docs = hashlib.sha256(",".join(sorted(self.document_ids)).encode()).hexdigest()[:10]
        return f"{namespace}{self.pipeline_version}:{self.corpus_version}:{docs}:"


@dataclass
class CacheHit:
    payload: dict
    similarity: float
    matched_query: str
    age_s: float


def _redact(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{host}{port}{parts.path}"


def connect_cache_backend() -> tuple[Any | None, str]:
    """Pick the cache backend from configuration.

    CACHE_BACKEND = redis      real Redis, startup fails if unreachable (production)
                  = fakeredis  in-process FakeRedis, labelled as a local demo
                  = disabled   no cache
                  = auto       (default) Redis if reachable; otherwise FakeRedis in
                               development, or no cache when APP_ENV=production
    Redis location: REDIS_URL, or REDIS_HOST / REDIS_PORT / REDIS_DB.
    """
    backend = os.getenv("CACHE_BACKEND", "auto").lower()
    if backend == "disabled":
        return None, "disabled"
    if backend == "fakeredis":
        import fakeredis
        return fakeredis.FakeRedis(decode_responses=True), "fakeredis (in-process local demo)"
    url = os.getenv("REDIS_URL") or (f"redis://{os.getenv('REDIS_HOST', 'localhost')}:"
                                     f"{os.getenv('REDIS_PORT', '6379')}/{os.getenv('REDIS_DB', '0')}")
    try:
        client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1.0,
                                      socket_timeout=1.0, max_connections=16, health_check_interval=30)
        client.ping()
        return client, f"redis {_redact(url)}"
    except redis.RedisError as e:
        if backend == "redis":
            raise RuntimeError(f"CACHE_BACKEND=redis but {_redact(url)} is unreachable: {e}") from e
        if os.getenv("APP_ENV", "development").lower() == "production":
            log.warning("Redis unreachable at %s; semantic cache DISABLED", _redact(url))
            return None, "disabled (redis unreachable)"
        import fakeredis
        return fakeredis.FakeRedis(decode_responses=True), "fakeredis (redis unreachable; local demo fallback)"


class RedisSemanticCache:
    """Similarity cache over Redis strings + one sorted-set index per scope.

    Lookup is a LINEAR scan over at most `max_entries` cached embeddings of one scope
    (one MGET round trip). That is fine for hundreds to low thousands of entries; beyond
    that, a vector index (e.g. Redis Stack / RediSearch HNSW) would be needed.
    Any Redis error makes the cache behave as a miss -- the pipeline never fails because
    of the cache, and never serves something it could not validate.
    """

    def __init__(self, embedder=None, threshold: float = DEFAULT_CACHE_THRESHOLD,
                 ttl_seconds: int = DEFAULT_CACHE_TTL, namespace: str = CACHE_NAMESPACE,
                 max_entries: int = DEFAULT_CACHE_MAX_ENTRIES, client: Any = "auto",
                 backend_label: str | None = None, known_entities: Iterable[str] = ()) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.namespace = namespace
        self.max_entries = max_entries
        self.known_entities = tuple(known_entities)
        if client == "auto":
            self.client, self.backend_label = connect_cache_backend()
        else:
            self.client, self.backend_label = client, backend_label or type(client).__name__
        self.errors = 0

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self.embedder.get_query_embedding(query), dtype=np.float32)

    def _index_key(self, scope: CacheScope) -> str:
        return scope.prefix(self.namespace) + "__index__"

    def _entry_key(self, scope: CacheScope, query: str) -> str:
        digest = hashlib.sha256(" ".join(query.lower().split()).encode()).hexdigest()[:16]
        return scope.prefix(self.namespace) + digest

    def _fail(self, op: str, e: Exception) -> None:
        self.errors += 1
        log.warning("semantic cache %s failed (%s: %s); bypassing cache", op, type(e).__name__, e)

    def lookup(self, query: str, query_vec: np.ndarray, scope: CacheScope) -> CacheHit | None:
        if not self.enabled:
            return None
        try:
            index_key = self._index_key(scope)
            keys = self.client.zrevrange(index_key, 0, self.max_entries - 1)
            if not keys:
                return None
            raws = self.client.mget(keys)
            expired = [k for k, raw in zip(keys, raws) if raw is None]
            if expired:
                self.client.zrem(index_key, *expired)        # TTL already removed the value
        except redis.RedisError as e:
            self._fail("lookup", e)
            return None

        guards = extract_guard_signature(query, self.known_entities)
        now = time.time()
        best: tuple[float, dict] | None = None
        for raw in raws:
            if raw is None:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            # Defence in depth: the key prefix already encodes the scope.
            if (entry.get("pipeline_version"), entry.get("corpus_version"), tuple(entry.get("document_ids", []))) != \
                    (scope.pipeline_version, scope.corpus_version, tuple(scope.document_ids)):
                continue
            if now - entry["created_at"] > entry["ttl_seconds"]:
                continue
            if entry["guards"] != guards:
                continue
            sim = float(np.dot(query_vec, np.asarray(entry["embedding"], dtype=np.float32)))
            if sim >= self.threshold and (best is None or sim > best[0]):
                best = (sim, entry)
        if best is None:
            return None
        sim, entry = best
        return CacheHit(entry["payload"], sim, entry["query"], now - entry["created_at"])

    def store(self, query: str, query_vec: np.ndarray, scope: CacheScope, payload: dict) -> bool:
        if not self.enabled:
            return False
        now = time.time()
        entry = {
            "query": query, "embedding": [round(float(x), 6) for x in query_vec],
            "guards": extract_guard_signature(query, self.known_entities),
            "payload": payload, "created_at": now, "ttl_seconds": self.ttl_seconds,
            "threshold": self.threshold, "pipeline_version": scope.pipeline_version,
            "corpus_version": scope.corpus_version, "document_ids": list(scope.document_ids),
        }
        key, index_key = self._entry_key(scope, query), self._index_key(scope)
        try:
            pipe = self.client.pipeline()
            pipe.set(key, json.dumps(entry), ex=self.ttl_seconds)
            pipe.zadd(index_key, {key: now})
            pipe.expire(index_key, self.ttl_seconds * 2)
            pipe.execute()
            overflow = self.client.zcard(index_key) - self.max_entries
            if overflow > 0:                                   # bounded cache: evict the oldest
                oldest = self.client.zrange(index_key, 0, overflow - 1)
                self.client.delete(*oldest)
                self.client.zrem(index_key, *oldest)
            return True
        except redis.RedisError as e:
            self._fail("store", e)
            return False

    def clear(self) -> int:
        if not self.enabled:
            return 0
        try:
            keys = list(self.client.scan_iter(match=f"{self.namespace}*", count=500))
            return int(self.client.delete(*keys)) if keys else 0
        except redis.RedisError as e:
            self._fail("clear", e)
            return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_cache_demo(index: RerankedHybridIndex, cache: RedisSemanticCache) -> None:
    """Cold miss -> exact hit -> paraphrase hit -> year-guard miss -> company miss -> scope miss.
    The demo caches retrieval results (chunk ids) in its own namespace; the API caches
    verified answers only."""
    cache.clear()
    scope = CacheScope("phase4-demo", index.corpus.version)
    probes = [
        ("Cold miss", "What was Corvane Systems' net income in fiscal 2023?", scope),
        ("Exact repeat (hit)", "What was Corvane Systems' net income in fiscal 2023?", scope),
        ("Paraphrase (hit)", "Tell me the 2023 net income for Corvane Systems", scope),
        ("Year guard (miss)", "What was Corvane Systems' net income in fiscal 2024?", scope),
        ("Company guard (miss)", "What was Nimbus Dynamics' net income in fiscal 2023?", scope),
        ("Other doc scope (miss)", "What was Corvane Systems' net income in fiscal 2023?",
         CacheScope("phase4-demo", index.corpus.version, ("nimbus_dynamics_NMBD_10k",))),
    ]
    print(f"\nSEMANTIC CACHE DEMO   [backend={cache.backend_label}, threshold={cache.threshold}]")
    print("-" * 100)
    for label, q, sc in probes:
        t0 = time.perf_counter()
        vec = cache.embed_query(q)
        hit = cache.lookup(q, vec, sc)
        if hit is None:
            trace = index.retrieve_with_trace(q, document_ids=sc.document_ids or None)
            cache.store(q, vec, sc, {"chunk_ids": [chunk_id(n.node) for n in trace.final]})
            status = "MISS (hybrid + rerank)" if index.reranker is not None else "MISS (hybrid)"
            top = chunk_id(trace.final[0].node) if trace.final else "-"
        else:
            status, top = f"HIT sim={hit.similarity:.4f} <- '{hit.matched_query}'", hit.payload["chunk_ids"][0]
        print(f"  [{label:<22}] {(time.perf_counter() - t0) * 1000:7.1f} ms | {status} | top={top}")
    print("-" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: cross-encoder reranking + Redis semantic cache")
    add_common_args(parser)
    parser.set_defaults(repeats=3)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True,
                        help="rescore fused candidates with the cross-encoder (default: enabled)")
    parser.add_argument("--demo-cache", action="store_true", help="run the semantic cache hit/miss demo and exit")
    parser.add_argument("--diagnose", nargs="+", metavar="QUESTION_ID",
                        help="print evidence ranks for selected evaluation questions as JSON")
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    retrieval = f"hybrid BM25+dense (RRF k={RRF_K}, top {RERANK_CANDIDATES})"
    if args.rerank:
        retrieval += f" -> {RERANK_MODEL}"
    if args.diagnose:
        items = {item["id"]: item for item in json.loads(eval_path.read_text(encoding="utf-8"))["items"]}
        unknown = set(args.diagnose) - items.keys()
        if unknown:
            parser.error(f"unknown question IDs for {args.eval}: {sorted(unknown)}")
    print(f"[1/3] Building index for {retrieval} ...", file=sys.stderr if args.diagnose else sys.stdout)
    index = RerankedHybridIndex(rerank_enabled=args.rerank)
    build_ms = index.build_from_pdfs(pdfs)

    if args.diagnose:
        diagnostics = [index.diagnose(items[qid]) for qid in args.diagnose]
        print(json.dumps(diagnostics, indent=2))
        return

    if args.demo_cache:
        cache = RedisSemanticCache(embedder=index.embed_model, namespace="larp:p4demo:",
                                   known_entities=[d.metadata["document"].split(",")[0] for d in index.corpus.documents])
        run_cache_demo(index, cache)
        return

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"retrieval+LLM ({llm.model})" if llm else "retrieval-only"
    if args.ask:
        trace = index.retrieve_with_trace(args.ask)
        print(f"  timings: { {k: round(v, 1) for k, v in trace.timings_ms.items()} }")
        for n in trace.final:
            score_type = "rerank" if args.rerank else "rrf"
            print(f"  {chunk_id(n.node):<44} pages={node_pages(n.node)}  {score_type}={n.score:.4f}")
            if args.show_chunks:
                print("    | " + llm_text(n.node).replace("\n", "\n    | "))
        return

    print(f"[2/3] Evaluating against {eval_path.name} ({mode}, repeats={args.repeats}) ...")
    report = evaluate(index, llm, args.repeats, eval_path, args.llm_delay)
    config = {"eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(index.corpus.nodes),
              "index_build_ms": build_ms, "mode": mode, "chunking": "structured (Phase 2)",
              "retrieval": f"{retrieval} top {TOP_K}", "rerank_enabled": args.rerank,
              "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None,
              "corpus_version": index.corpus.version, **run_metadata()}
    phase = "phase4_rerank" if args.rerank else "phase4_no_rerank"
    print_report(report, config, title=f"PHASE 4 -- {retrieval}")
    print(f"\nSaved -> {save_results(phase, config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
