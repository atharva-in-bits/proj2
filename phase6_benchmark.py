"""
Phase 6: Multi-phase benchmark runner and RAGAS evaluation.

Same documents, same questions, same generator model for every phase; only the layer under
test changes. Quality runs never use the cache. Cache latency is measured in a separate
run (`--cache-run`) with a cold pass followed by a warm pass.

  --run        answer the eval with each phase (needs GEMINI_API_KEY)
  --ragas      grade saved answers with RAGAS: faithfulness, context recall, answer relevancy
  --cache-run  cold vs warm latency of the full pipeline with the semantic cache enabled
  (no flag)    rebuild docs/BENCHMARK.md from saved results

Run:
  python phase6_benchmark.py --run --ragas
  python phase6_benchmark.py --run --phases p1 p3
  python phase6_benchmark.py --cache-run
  python phase6_benchmark.py
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
from pathlib import Path

from phase1_naive_rag import (
    EVAL_SETS, ROOT, TOP_K, NaiveVectorIndex, build_llm_client, evaluate, naive_corpus_chunks, percentile,
    run_metadata,
)
from rag_core import EMBED_MODEL, llm_text

BENCH_DIR = ROOT / "results" / "benchmark"
REPORT_MD = ROOT / "docs" / "BENCHMARK.md"
EVAL_NAME = os.getenv("BENCH_EVAL", "v2")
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
            "index_build_ms": build_ms, "llm_model": llm.model, "embed_model": EMBED_MODEL, "top_k": TOP_K,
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

    client = AsyncOpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_OPENAI_URL, max_retries=5)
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
        async with gate:
            try:
                scores[name] = float((await call()).value)
            except Exception as e:  # isolate judge failures per metric
                scores[name], errors[name] = float("nan"), f"{type(e).__name__}: {str(e)[:120]}"
    return {"scores": scores, "errors": errors}


async def grade_phase(path: Path, metrics: dict, judge_model: str, concurrency: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in data["questions"] if r["answerable"] and r.get("answer") and r.get("contexts")]
    gate = asyncio.Semaphore(concurrency)
    print(f"  grading {data['phase']} ({len(rows)} answers) ...")
    results = await asyncio.gather(*(grade_row(r, metrics, gate) for r in rows))
    for r, res in zip(rows, results):
        r["ragas"] = res["scores"]
        if res["errors"]:
            r["ragas_errors"] = res["errors"]
    data["ragas"] = {"judge_model": judge_model, "graded_rows": len(rows),
                     "failed_scores": sum(len(r.get("ragas_errors", {})) for r in rows),
                     **{m: _nanmean([r["ragas"][m] for r in rows]) for m in metrics}}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _nanmean(values: list[float]) -> float | None:
    clean = [v for v in values if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else None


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


def print_and_write_table() -> None:
    rows = []
    for name in PHASES:
        path = BENCH_DIR / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append((name, data, [_cell(data, s, k, f) for _, (s, k), f in COLUMNS]))
    if not rows:
        print("No benchmark results yet -- run with --run first.")
        return
    headers = [h for h, _, _ in COLUMNS]
    for name, _, cells in rows:
        print(f"{name:<4} " + "  ".join(f"{h}={c}" for h, c in zip(headers, cells)))

    first = rows[0][1]
    md = [f"# Benchmark: eval {EVAL_NAME} ({first.get('dataset_size', '?')} questions, 4 companies)", "",
          "Generated by `phase6_benchmark.py` from `results/benchmark/*.json`. Every number below was measured by "
          "that script; nothing is copied from earlier runs (those are archived in `results/legacy_47b7704/`).", "",
          "| Phase | What it adds | " + " | ".join(headers) + " |", "|---|---|" + "---:|" * len(headers)]
    md += [f"| {n} | {PHASES[n]} | " + " | ".join(c) + " |" for n, _, c in rows]
    md += ["", "**Run provenance**", ""]
    for n, d, _ in rows:
        rg = d.get("ragas", {})
        md.append(f"- `{n}`: {d.get('date_utc')} · commit `{d.get('git_commit')}`{' (dirty)' if d.get('git_dirty') else ''}"
                  f" · generator `{d.get('llm_model')}` · judge `{rg.get('judge_model', '-')}` "
                  f"({rg.get('graded_rows', 0)} rows graded, {rg.get('failed_scores', 0)} failed scores)"
                  f" · LLM failures: {d['summary'].get('llm_answered', '-')} answered · {d.get('platform')}")
    cache_path = BENCH_DIR / "cache_run.json"
    if cache_path.exists():
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        md += ["", "**Semantic cache (full pipeline, separate run)**", "",
               "| pass | hit rate | total P50 ms | total P95 ms | hit P50 ms |", "|---|---:|---:|---:|---:|"]
        for p in ("cold", "warm"):
            x = c[p]
            hit_ms = "-" if x["hit_p50_ms"] is None else f"{x['hit_p50_ms']:.0f}"
            md.append(f"| {p} | {x['hit_rate']:.2f} | {x['total_p50_ms']:.0f} | {x['total_p95_ms']:.0f} | {hit_ms} |")
        md += ["", f"Backend: {c['backend']}, threshold {c['threshold']}. {c['note']}."]
    md += ["", "See `docs/EVALUATION.md` for metric definitions and fairness rules.", ""]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_MD.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: benchmark all phases + RAGAS")
    parser.add_argument("--run", action="store_true", help="answer the eval with each phase (uses the LLM)")
    parser.add_argument("--ragas", action="store_true", help="grade saved answers with RAGAS (uses Gemini)")
    parser.add_argument("--cache-run", action="store_true", help="cold/warm latency with the semantic cache")
    parser.add_argument("--phases", nargs="+", choices=list(PHASES), default=list(PHASES))
    parser.add_argument("--repeats", type=int, default=3, help="retrieval repeats per question (latency stats)")
    parser.add_argument("--llm-delay", type=float, default=0.0, help="seconds between answer calls")
    parser.add_argument("--concurrency", type=int, default=4, help="parallel RAGAS judge calls")
    args = parser.parse_args()

    if args.run or args.cache_run:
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
