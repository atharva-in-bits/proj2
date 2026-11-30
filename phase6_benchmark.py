"""
Phase 6: Multi-phase benchmark runner and RAGAS evaluation.

Same documents, same questions, same generator model for every phase; only the layer under
test changes. Quality runs never use the cache. Cache latency is measured in a separate
run (`--cache-run`) with a cold pass followed by a warm pass.

  --run        answer the eval with each phase (needs GEMINI_API_KEY)
  --ragas      grade saved answers with RAGAS: faithfulness, context recall, answer relevancy
  --cache-run  cold vs warm latency of the full pipeline with the semantic cache enabled
  (no flag)    rebuild docs/BENCHMARK.md from saved results (every eval set found)

  --eval v3    synthetic 4-company corpus (default)
  --eval rw    real public PDFs (fetch first: python scripts/fetch_real_world_corpus.py);
               reported separately and per split (dev / held_out), never pooled with synthetic

Results: results/benchmark/<eval>/p1..p5.json, cache_run.json

Run:
  python phase6_benchmark.py --eval v3 --run --ragas
  python phase6_benchmark.py --eval rw --run --phases p3 p4
  python phase6_benchmark.py --eval v3 --cache-run
  python phase6_benchmark.py
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import time
from pathlib import Path

from phase1_naive_rag import (
    EVAL_SETS, ROOT, TOP_K, NaiveVectorIndex, build_llm_client, evaluate, naive_corpus_chunks, percentile,
    run_metadata,
)
from rag_core import EMBED_MODEL, llm_text

BENCH_ROOT = ROOT / "results" / "benchmark"
REPORT_MD = ROOT / "docs" / "BENCHMARK.md"
EVAL_NAME = os.getenv("BENCH_EVAL", "v3")
BENCH_DIR = BENCH_ROOT / EVAL_NAME
EVAL_TITLES = {"v2": "Synthetic corpus, eval v2 (26 questions, 4 generated 10-Ks)",
               "v3": "Synthetic corpus, eval v3 (32 questions, 4 generated 10-Ks)",
               "rw": "Real-world corpus (public PDFs: Berkshire 10-K + letter, TI LM317 datasheet, Apple 10-K)"}
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CITATION_TAG = re.compile(r"\s*\[\d+\]")


# Imports are lazy so benchmarking a subset never loads unused models.
def build_p1(pdfs):
    index = NaiveVectorIndex()
    return index, index.build(naive_corpus_chunks(pdfs))


def build_p2(pdfs):
    from phase2_structured_rag import StructuredIndex
    index = StructuredIndex()
    return index, index.build_from_pdfs(pdfs)


def build_p3(pdfs):
    from phase3_hybrid_rag import HybridIndex
    index = HybridIndex()
    return index, index.build_from_pdfs(pdfs)


def build_p4(pdfs):
    from phase4_rerank_cache import RerankedHybridIndex
    index = RerankedHybridIndex()
    return index, index.build_from_pdfs(pdfs)


def build_p5(pdfs, llm):
    from phase5_grounded_citations import make_pipeline
    t0 = time.perf_counter()
    pipeline = make_pipeline(pdfs, llm, use_cache=False)
    return pipeline, (time.perf_counter() - t0) * 1000


PHASES = {
    "p1": "Naive 500-char chunks, dense search",
    "p2": "+ structure-aware nodes (Markdown tables, row chunks, semantic prose)",
    "p3": "+ hybrid BM25 + dense (RRF)",
    "p4": "+ cross-encoder reranker (20 -> 4)",
    "p5": "+ cited JSON claims, citation checks, NLI verification",
}


class RecordingIndex:
    """Wraps any index and remembers what it returned for each question (RAGAS needs the text)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.contexts: dict[str, list[str]] = {}

    def search(self, question: str, k: int = TOP_K):
        hits = self.inner.search(question, k)
        self.contexts[question] = [llm_text(n.node) for n in hits]
        return hits


def run_phase(name: str, llm, repeats: int, llm_delay: float) -> Path:
    eval_path, pdfs = EVAL_SETS[EVAL_NAME]
    print(f"\n=== {name}: {PHASES[name]} ===")
    t0 = time.perf_counter()
    if name == "p5":
        from phase5_grounded_citations import NLI_MODEL, evaluate_grounded
        pipeline, build_ms = build_p5(pdfs, llm)
        contexts: dict[str, list[str]] = {}
        report = evaluate_grounded(pipeline, eval_path, llm_delay, contexts_out=contexts)
        extra = {"verifier": NLI_MODEL, "num_chunks": len(pipeline.index.corpus.nodes),
                 "corpus_version": pipeline.index.corpus.version}
    else:
        index, build_ms = {"p1": build_p1, "p2": build_p2, "p3": build_p3, "p4": build_p4}[name](pdfs)
        recorder = RecordingIndex(index)
        report = evaluate(recorder, llm, repeats, eval_path, llm_delay)
        contexts = recorder.contexts
        corpus = getattr(index, "corpus", None)
        extra = {"num_chunks": len(corpus.nodes) if corpus else None,
                 "corpus_version": corpus.version if corpus else None}
    print(f"    answered {report['summary'].get('llm_answered')} in {time.perf_counter() - t0:.0f} s")

    items = {i["id"]: i for i in json.loads(eval_path.read_text(encoding="utf-8"))["items"]}
    for row in report["questions"]:
        item = items[row["id"]]
        row["user_input"], row["reference"] = item["user_input"], item["reference"]
        row["contexts"] = contexts.get(item["user_input"], [])

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    path = BENCH_DIR / f"{name}.json"
    meta = {"phase": name, "description": PHASES[name], "eval": EVAL_NAME, "dataset_size": len(items),
            "index_build_ms": build_ms, "llm_model": getattr(llm, "model", None),
            "mode": "retrieval+LLM" if llm is not None else "retrieval-only (no answers generated)",
            "embed_model": EMBED_MODEL, "top_k": TOP_K,
            "cache": "disabled", "seeds": "none (deterministic retrieval; LLM sampling is provider default)",
            **extra, **run_metadata()}
    path.write_text(json.dumps({**meta, **report}, indent=2), encoding="utf-8")
    print(f"    saved -> {path.relative_to(ROOT)}")
    return path


def cache_run(llm, llm_delay: float) -> Path:
    """Cold pass (empty cache) then warm pass (same questions) through the full pipeline."""
    from phase4_rerank_cache import RedisSemanticCache
    from phase5_grounded_citations import GroundedRAGPipeline, make_pipeline
    eval_path, pdfs = EVAL_SETS[EVAL_NAME]
    pipeline: GroundedRAGPipeline = make_pipeline(pdfs, llm, use_cache=True)
    cache: RedisSemanticCache = pipeline.cache
    cache.clear()
    items = json.loads(eval_path.read_text(encoding="utf-8"))["items"]
    passes = {}
    for label in ("cold", "warm"):
        rows = []
        for item in items:
            r = pipeline.answer(item["user_input"], use_cache=True)
            rows.append({"id": item["id"], "status": r.status, "cache_hit": r.cache_hit,
                         "total_ms": r.timings_ms.get("total")})
            if llm_delay and not r.cache_hit:
                time.sleep(llm_delay)
        totals = [x["total_ms"] for x in rows if x["total_ms"] is not None]
        hit_totals = [x["total_ms"] for x in rows if x["cache_hit"]]
        passes[label] = {"hit_rate": sum(x["cache_hit"] for x in rows) / len(rows),
                         "total_p50_ms": percentile(totals, 50), "total_p95_ms": percentile(totals, 95),
                         "hit_p50_ms": percentile(hit_totals, 50) if hit_totals else None, "rows": rows}
    out = {"eval": EVAL_NAME, "backend": cache.backend_label, "threshold": cache.threshold,
           "note": "only fully verified answers are cached, so warm hit rate <= share of verified cold answers",
           "llm_model": llm.model, **passes, **run_metadata()}
    path = BENCH_DIR / "cache_run.json"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"cold p50 {passes['cold']['total_p50_ms']:.0f} ms | warm p50 {passes['warm']['total_p50_ms']:.0f} ms | "
          f"warm hit rate {passes['warm']['hit_rate']:.2f} -> {path.relative_to(ROOT)}")
    return path


def cache_layer_run() -> Path:
    """Cache-layer latency WITHOUT an LLM (for when no generator is available).

    Real BGE query embeddings, the real cache code and guards, the real hybrid + cross-encoder
    retrieval on a miss. The cached payload is the retrieved chunk ids (like the Phase 4 demo), not a
    verified answer, so this measures what a hit SAVES in retrieval; the full-pipeline run
    (`--cache-run`) additionally saves the LLM call and verification.
    """
    from phase4_rerank_cache import CacheScope, RedisSemanticCache
    from phase5_grounded_citations import PIPELINE_VERSION, build_index, known_entities
    from rag_core import chunk_id
    eval_path, pdfs = EVAL_SETS[EVAL_NAME]
    index = build_index(pdfs)
    cache = RedisSemanticCache(embedder=index.embed_model, namespace="larp:bench-cache-layer:",
                               known_entities=known_entities(index.corpus.nodes))
    cache.clear()
    scope = CacheScope(PIPELINE_VERSION + "/cache-layer-bench", index.corpus.version)
    items = json.loads(eval_path.read_text(encoding="utf-8"))["items"]
    passes = {}
    for label in ("cold", "warm"):
        rows = []
        for item in items:
            q = item["user_input"]
            t0 = time.perf_counter()
            vec = cache.embed_query(q)
            hit = cache.lookup(q, vec, scope)
            if hit is None:
                trace = index.retrieve_with_trace(q)
                cache.store(q, vec, scope, {"chunk_ids": [chunk_id(n.node) for n in trace.final]})
            rows.append({"id": item["id"], "cache_hit": hit is not None, "total_ms": (time.perf_counter() - t0) * 1000})
        totals = [x["total_ms"] for x in rows]
        hit_totals = [x["total_ms"] for x in rows if x["cache_hit"]]
        passes[label] = {"hit_rate": sum(x["cache_hit"] for x in rows) / len(rows),
                         "total_p50_ms": percentile(totals, 50), "total_p95_ms": percentile(totals, 95),
                         "hit_p50_ms": percentile(hit_totals, 50) if hit_totals else None, "rows": rows}
    cache.clear()
    out = {"eval": EVAL_NAME, "kind": "cache layer only (no LLM): embed + lookup, and hybrid + rerank on a miss",
           "backend": cache.backend_label, "threshold": cache.threshold,
           "note": "payload = retrieved chunk ids; no generation or verification is timed in either pass",
           **passes, **run_metadata()}
    path = BENCH_DIR / "cache_layer_run.json"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[cache layer] cold p50 {passes['cold']['total_p50_ms']:.0f} ms | warm p50 "
          f"{passes['warm']['total_p50_ms']:.0f} ms | warm hit rate {passes['warm']['hit_rate']:.2f} "
          f"[{cache.backend_label}] -> {path.relative_to(ROOT)}")
    return path


# --------------------------------------------------------------------------- #
# RAGAS
# --------------------------------------------------------------------------- #
def build_ragas_metrics():
    """RAGAS 0.4.x collections API, judge = Gemini via its OpenAI-compatible endpoint.
    'AnswerRelevancy' is the 0.4.x class for Response/Answer Relevancy."""
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    # Each metric can send multiple judge requests. Limit actual HTTP requests, including retries.
    from openai import DefaultAsyncHttpxClient

    rpm = int(os.getenv("RAGAS_REQUESTS_PER_MINUTE", "0"))
    if rpm < 0:
        raise ValueError("RAGAS_REQUESTS_PER_MINUTE must be nonnegative")
    lock = asyncio.Lock()
    next_start = 0.0

    async def pace_request(request):
        nonlocal next_start
        async with lock:
            await asyncio.sleep(max(0.0, next_start - time.monotonic()))
            next_start = time.monotonic() + 60 / rpm

    transport = DefaultAsyncHttpxClient(event_hooks={"request": [pace_request]} if rpm else {})
    client = AsyncOpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_OPENAI_URL,
                         http_client=transport, max_retries=5)
    judge_model = os.getenv("RAGAS_JUDGE_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    judge = llm_factory(judge_model, provider="openai", client=client, max_tokens=2048)
    embeddings = HuggingFaceEmbeddings(model=EMBED_MODEL)
    return judge_model, {
        "faithfulness": Faithfulness(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
    }


async def grade_row(row: dict, metrics: dict, gate: asyncio.Semaphore) -> dict:
    answer = CITATION_TAG.sub("", row.get("answer") or "").strip()
    q, ctx, ref = row["user_input"], row["contexts"], row["reference"]
    calls = {
        "faithfulness": lambda: metrics["faithfulness"].ascore(user_input=q, response=answer, retrieved_contexts=ctx),
        "context_recall": lambda: metrics["context_recall"].ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
        "answer_relevancy": lambda: metrics["answer_relevancy"].ascore(user_input=q, response=answer),
    }
    scores, errors = {}, {}
    for name, call in calls.items():
        if name not in metrics:
            continue
        async with gate:
            try:
                score = float((await call()).value)
                if not math.isfinite(score):
                    raise ValueError("judge returned a non-finite score")
                scores[name] = score
            except Exception as e:  # isolate judge failures per metric
                scores[name], errors[name] = None, f"{type(e).__name__}: {str(e)[:120]}"
    return {"scores": scores, "errors": errors}


async def grade_phase(path: Path, metrics: dict, judge_model: str, concurrency: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in data["questions"] if r["answerable"] and r.get("answer") and r.get("contexts")]
    if concurrency < 1:
        raise ValueError("judge concurrency must be positive")
    if not rows:
        print(f"  {path}: no saved answers with contexts to grade")
        return
    gate = asyncio.Semaphore(concurrency)
    same_judge = data.get("ragas", {}).get("judge_model") == judge_model
    for row in rows:
        if same_judge:
            # Earlier runs stored NaN for judge failures. Retry these like JSON nulls.
            for name, score in row.get("ragas", {}).items():
                if score is not None and not math.isfinite(score):
                    row["ragas"][name] = None
        else:
            row.pop("ragas", None)
            row.pop("ragas_errors", None)
    pending = [row for row in rows if any(row.get("ragas", {}).get(m) is None for m in metrics)]
    print(f"  grading {data['phase']} ({len(pending)} of {len(rows)} rows pending) ...", flush=True)
    for start in range(0, len(pending), concurrency):
        batch = pending[start:start + concurrency]
        jobs = [grade_row(row, {m: metric for m, metric in metrics.items()
                                if row.get("ragas", {}).get(m) is None}, gate) for row in batch]
        for row, result in zip(batch, await asyncio.gather(*jobs)):
            row.setdefault("ragas", {}).update(result["scores"])
            if result["errors"]:
                row["ragas_errors"] = result["errors"]
            else:
                row.pop("ragas_errors", None)
        complete = sum(all(r.get("ragas", {}).get(m) is not None for m in metrics) for r in rows)
        data["ragas"] = {"judge_model": judge_model, "eligible_rows": len(rows), "graded_rows": complete,
                         "failed_scores": sum(len(r.get("ragas_errors", {})) for r in rows)}
        for metric in metrics:
            values = [r["ragas"][metric] for r in rows if r.get("ragas", {}).get(metric) is not None]
            data["ragas"][metric] = sum(values) / len(values) if values else None
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
        print(f"    {data['phase']}: {complete}/{len(rows)} fully graded", flush=True)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
COLUMNS = [  # (header, (section, key), format)
    ("page hit", ("summary", "page_hit@k"), "{:.2f}"),
    ("recall@4", ("summary", "recall@k"), "{:.2f}"),
    ("MRR@4", ("summary", "mrr@k"), "{:.2f}"),
    ("fact recall", ("summary", "fact_recall@k"), "{:.2f}"),
    ("answer acc", ("summary", "answer_accuracy"), "{:.2f}"),
    ("coverage", ("summary", "answer_coverage"), "{:.2f}"),
    ("correct abstain", ("summary", "correct_abstention_rate"), "{:.2f}"),
    ("false refusals", ("summary", "false_refusals"), "{:d}"),
    ("distractors", ("summary", "distractor_hits"), "{:d}"),
    ("citation valid", ("summary", "citation_validity_rate"), "{:.2f}"),
    ("unsupported claims", ("summary", "unsupported_claim_rate"), "{:.2f}"),
    ("RAGAS faithful", ("ragas", "faithfulness"), "{:.2f}"),
    ("RAGAS ctx recall", ("ragas", "context_recall"), "{:.2f}"),
    ("RAGAS relevancy", ("ragas", "answer_relevancy"), "{:.2f}"),
    ("retrieval P50 ms", ("summary", "retrieval_p50_ms"), "{:.0f}"),
    ("LLM P50 ms", ("summary", "llm_p50_ms"), "{:.0f}"),
]


def _cell(data: dict, section: str, key: str, fmt: str) -> str:
    v = data.get(section, {}).get(key)
    if v is None and key == "llm_p50_ms":
        v = data.get("summary", {}).get("generation_p50_ms")
    return "-" if v is None else fmt.format(v)


def _rows_mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _f(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def split_table(results: dict[str, dict]) -> list[str]:
    """Per-split quality for the real-world set (dev = inspected while fixing the parser)."""
    md = ["", "**By split** (dev = documents inspected while fixing extraction bugs; held_out = parser frozen "
          "before its first use on that document)", "",
          "| Phase | split | n | page hit | recall@4 | MRR@4 | fact recall | answer acc |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, d in results.items():
        for split in ("dev", "held_out"):
            rows = [r for r in d["questions"] if r.get("split") == split]
            ans = [r for r in rows if r["answerable"]]
            md.append(f"| {name} | {split} | {len(rows)} | {_f(_rows_mean(ans, 'page_hit'))} | "
                      f"{_f(_rows_mean(ans, 'recall_at_k'))} | {_f(_rows_mean(ans, 'mrr'))} | "
                      f"{_f(_rows_mean(ans, 'fact_recall'))} | {_f(_rows_mean(rows, 'answer_score'))} |")
    return md


def paired_delta(a: list[dict], b: list[dict], key: str, n_boot: int = 2000, seed: int = 7) -> dict:
    """Paired per-question difference b - a with a seeded bootstrap 95% CI and win/loss counts."""
    pa = {r["id"]: r.get(key) for r in a}
    pairs = [(pa[r["id"]], r.get(key)) for r in b
             if r["id"] in pa and pa[r["id"]] is not None and r.get(key) is not None]
    if not pairs:
        return {}
    diffs = [float(y) - float(x) for x, y in pairs]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"n": len(diffs), "mean": sum(diffs) / len(diffs), "ci_lo": boots[int(0.025 * n_boot)],
            "ci_hi": boots[int(0.975 * n_boot) - 1], "wins": sum(d > 0 for d in diffs),
            "losses": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs)}


def rerank_study(results: dict[str, dict]) -> list[str]:
    """Does the cross-encoder (p4) beat hybrid RRF (p3) enough to pay for its latency?"""
    if "p3" not in results or "p4" not in results:
        return []
    a, b = results["p3"]["questions"], results["p4"]["questions"]
    a_ans, b_ans = [r for r in a if r["answerable"]], [r for r in b if r["answerable"]]
    md = ["", "**Reranker study: p4 (hybrid + cross-encoder) minus p3 (hybrid only), paired per question**", "",
          "| metric | mean delta | 95% bootstrap CI | p4 better | p4 worse | tie |", "|---|---:|---:|---:|---:|---:|"]
    for key, label, rows_a, rows_b in [("mrr", "MRR@4", a_ans, b_ans), ("recall_at_k", "recall@4", a_ans, b_ans),
                                       ("fact_recall", "fact recall", a_ans, b_ans),
                                       ("answer_score", "answer acc", a, b)]:
        d = paired_delta(rows_a, rows_b, key)
        if d:
            md.append(f"| {label} | {d['mean']:+.3f} | [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] | {d['wins']} | "
                      f"{d['losses']} | {d['ties']} |")
    s3, s4 = results["p3"]["summary"], results["p4"]["summary"]
    md += ["", f"Retrieval latency P50 {s3.get('retrieval_p50_ms', 0):.0f} ms -> {s4.get('retrieval_p50_ms', 0):.0f} ms, "
               f"P95 {s3.get('retrieval_p95_ms', 0):.0f} ms -> {s4.get('retrieval_p95_ms', 0):.0f} ms "
               "(CPU, bge-reranker-base on 20 pairs). A CI that contains 0 means this eval cannot tell the two "
               "apart at this sample size."]
    return md


def eval_section(eval_name: str) -> list[str]:
    bench = BENCH_ROOT / eval_name
    results = {}
    for name in PHASES:
        path = bench / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
    if not results:
        return []
    headers = [h for h, _, _ in COLUMNS]
    first = next(iter(results.values()))
    md = [f"## {EVAL_TITLES.get(eval_name, eval_name)}", "",
          f"Eval `{first.get('eval')}` ({first.get('dataset_size', '?')} questions). Same documents, same "
          "questions and the same generator for every phase; quality runs never use the cache.", "",
          "| Phase | What it adds | " + " | ".join(headers) + " |", "|---|---|" + "---:|" * len(headers)]
    retrieval_keys = {"page_hit@k", "recall@k", "mrr@k", "fact_recall@k", "retrieval_p50_ms"}
    for n, d in results.items():
        cells = [_cell(d, sec, k, f) for _, (sec, k), f in COLUMNS]
        if d.get("mode", "").startswith("retrieval-only"):   # no answers: answer metrics are not 0, they are absent
            cells = [c if k in retrieval_keys else "-" for c, (_, (_, k), _) in zip(cells, COLUMNS)]
        md.append(f"| {n} | {PHASES[n]} | " + " | ".join(cells) + " |")
        print(f"[{eval_name}] {n:<4} " + "  ".join(f"{h}={c}" for h, c in zip(headers, cells)))
    if any(r.get("split") for d in results.values() for r in d["questions"]):
        md += split_table(results)
    md += rerank_study(results)
    md += ["", "**Run provenance**", ""]
    for n, d in results.items():
        if d.get("mode", "").startswith("retrieval-only"):
            md.append(f"- `{n}`: {d.get('date_utc')} · commit `{d.get('git_commit')}`"
                      f"{' (dirty)' if d.get('git_dirty') else ''} · **retrieval-only** (no answers: generator "
                      f"unavailable) · corpus `{d.get('corpus_version')}`")
            continue
        rg = d.get("ragas", {})
        failed = [r["id"] for r in d["questions"] if r.get("llm_error")]
        md.append(f"- `{n}`: {d.get('date_utc')} · commit `{d.get('git_commit')}`{' (dirty)' if d.get('git_dirty') else ''}"
                  f" · generator `{d.get('llm_model')}` · judge `{rg.get('judge_model', '-')}` "
                  f"({rg.get('graded_rows', 0)} rows graded, {rg.get('failed_scores', 0)} failed scores)"
                  f" · answered {d['summary'].get('llm_answered', '-')}"
                  + (f" · LLM errors on {failed}" if failed else "") + f" · corpus `{d.get('corpus_version')}`")
    for fname, title in (("cache_run.json", "Semantic cache: cold vs warm (full Phase 5 pipeline, separate run)"),
                         ("cache_layer_run.json", "Semantic cache layer: cold vs warm (no LLM; embed + lookup, "
                                                  "hybrid + rerank on a miss)")):
        cache_path = bench / fname
        if not cache_path.exists():
            continue
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        md += ["", f"**{title}**", "",
               "| pass | hit rate | total P50 ms | total P95 ms | hit P50 ms |", "|---|---:|---:|---:|---:|"]
        for p in ("cold", "warm"):
            x = c[p]
            hit_ms = "-" if x["hit_p50_ms"] is None else f"{x['hit_p50_ms']:.1f}"
            md.append(f"| {p} | {x['hit_rate']:.2f} | {x['total_p50_ms']:.0f} | {x['total_p95_ms']:.0f} | {hit_ms} |")
        md += ["", f"Backend: **{c['backend']}**, threshold {c['threshold']}. {c['note']}. Run {c.get('date_utc')}."]
    return md + [""]


def print_and_write_table() -> None:
    sections = []
    for eval_name in ("v3", "rw", "v2"):
        sections += eval_section(eval_name)
    if not sections:
        print("No benchmark results yet -- run with --run first.")
        return
    md = ["# Benchmark", "",
          "Generated by `phase6_benchmark.py` from `results/benchmark/<eval>/*.json`. Every number was measured by "
          "that script on the code at the commit shown in the provenance lines. Earlier runs are archived in "
          "`results/legacy_47b7704/` and `results/archive_pre_stabilization/` and are not mixed in.", "",
          "Synthetic and real-world results are separate sections: different documents and questions, so their "
          "numbers must not be averaged or compared with each other.", "", *sections,
          "`-` = not applicable to that phase (citation metrics need Phase 5's structured claims) or not measured "
          "(see provenance). Metric definitions: `docs/EVALUATION.md`.", ""]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_MD.relative_to(ROOT)}")


def main() -> None:
    global EVAL_NAME, BENCH_DIR
    parser = argparse.ArgumentParser(description="Phase 6: benchmark all phases + RAGAS")
    parser.add_argument("--run", action="store_true", help="answer the eval with each phase (uses the LLM)")
    parser.add_argument("--ragas", action="store_true", help="grade saved answers with RAGAS (uses Gemini)")
    parser.add_argument("--cache-run", action="store_true", help="cold/warm latency with the semantic cache")
    parser.add_argument("--phases", nargs="+", choices=list(PHASES), default=list(PHASES))
    parser.add_argument("--repeats", type=int, default=3, help="retrieval repeats per question (latency stats)")
    parser.add_argument("--llm-delay", type=float, default=0.0, help="seconds between answer calls")
    parser.add_argument("--concurrency", type=int, default=4, help="parallel RAGAS judge calls")
    parser.add_argument("--eval", choices=list(EVAL_SETS), default=EVAL_NAME, help="eval set (default v3)")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="with --run: no LLM (answer metrics are not produced, result files say so); "
                             "with --cache-run: time the cache layer without generation")
    args = parser.parse_args()
    EVAL_NAME, BENCH_DIR = args.eval, BENCH_ROOT / args.eval

    if args.retrieval_only and (args.run or args.cache_run):
        if args.run:
            for name in args.phases:
                run_phase(name, None, args.repeats, 0.0)
        if args.cache_run:
            cache_layer_run()
    elif args.run or args.cache_run:
        llm = build_llm_client()
        if llm is None:
            raise SystemExit("[X] The benchmark needs an LLM -- set GEMINI_API_KEY in .env")
        if args.run:
            for name in args.phases:
                run_phase(name, llm, args.repeats, args.llm_delay)
        if args.cache_run:
            cache_run(llm, args.llm_delay)

    if args.ragas:
        if not os.getenv("GEMINI_API_KEY"):
            raise SystemExit("[X] RAGAS uses Gemini as the judge -- set GEMINI_API_KEY in .env")
        judge_model, metrics = build_ragas_metrics()
        print(f"\nRAGAS grading with judge={judge_model}")

        async def grade_all() -> None:   # one event loop for the shared AsyncOpenAI client
            for name in args.phases:
                path = BENCH_DIR / f"{name}.json"
                if path.exists():
                    await grade_phase(path, metrics, judge_model, args.concurrency)
                else:
                    print(f"  (skip {name}: no answers yet -- run with --run)")
        asyncio.run(grade_all())

    print_and_write_table()


if __name__ == "__main__":
    main()
