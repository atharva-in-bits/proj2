"""
Phase 6: Multi-phase benchmark runner and RAGAS evaluation suite.

Supports separate generation (`--run`) and RAGAS LLM-as-judge scoring (`--ragas`)
passes, writing consolidated metrics to `docs/BENCHMARK.md`.

Run:
  python phase6_benchmark.py --run --ragas
  python phase6_benchmark.py --run --phases p1 p3
  python phase6_benchmark.py --ragas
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
    EVAL_SETS, ROOT, Chunk, NaiveVectorIndex, build_llm_client, evaluate, naive_corpus_chunks,
)

BENCH_DIR = ROOT / "results" / "benchmark"
REPORT_MD = ROOT / "docs" / "BENCHMARK.md"
EVAL_NAME = "v2"
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CITATION_TAG = re.compile(r"\s*\[chunk \d+, p\.\d+\]")


# Lazy imports avoid loading unused ML models when benchmarking a subset of phases.
def build_p1(pdfs):
    index = NaiveVectorIndex()
    return index, index.build(naive_corpus_chunks(pdfs))


def build_p2(pdfs):
    from phase2_structured_rag import structured_corpus_chunks
    index = NaiveVectorIndex()
    return index, index.build(structured_corpus_chunks(pdfs))


def build_p3(pdfs):
    from phase3_hybrid_rag import HybridIndex, labelled_corpus_chunks
    index = HybridIndex()
    return index, index.build(labelled_corpus_chunks(pdfs))


def build_p4(pdfs):
    from phase3_hybrid_rag import labelled_corpus_chunks
    from phase4_rerank_cache import RerankedHybridIndex
    index = RerankedHybridIndex()
    return index, index.build(labelled_corpus_chunks(pdfs))


PHASES = {
    "p1": ("Naive 500-char chunks, dense search", build_p1),
    "p2": ("+ structure-aware chunks", build_p2),
    "p3": ("+ company labels, hybrid BM25+dense (RRF)", build_p3),
    "p4": ("+ cross-encoder reranker", build_p4),
    "p5": ("+ cited JSON answers, NLI fact-check", build_p4),    # same retrieval as p4
}


class RecordingIndex:
    """Wraps any index and remembers what it returned for each question (RAGAS needs the text)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.contexts: dict[str, list[str]] = {}

    def search(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        hits = self.inner.search(question, k)
        self.contexts[question] = [c.text for c, _ in hits]
        return hits


def run_phase(name: str, llm, repeats: int, llm_delay: float) -> Path:
    eval_path, pdfs = EVAL_SETS[EVAL_NAME]
    desc, builder = PHASES[name]
    print(f"\n=== {name}: {desc} ===")
    index, build_ms = builder(pdfs)
    recorder = RecordingIndex(index)

    t0 = time.perf_counter()
    if name == "p5":
        from phase5_grounded_citations import FaithfulnessVerifier, evaluate_grounded
        report = evaluate_grounded(recorder, llm, FaithfulnessVerifier(), eval_path, llm_delay)
    else:
        report = evaluate(recorder, llm, repeats, eval_path, llm_delay)
    print(f"    answered {report['summary'].get('llm_answered')} in {time.perf_counter() - t0:.0f} s")

    questions = {i["id"]: i for i in json.loads(eval_path.read_text(encoding="utf-8"))["items"]}
    for row in report["questions"]:
        item = questions[row["id"]]
        row["user_input"] = item["user_input"]
        row["reference"] = item["reference"]
        row["contexts"] = recorder.contexts.get(item["user_input"], [])

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    path = BENCH_DIR / f"{name}.json"
    path.write_text(json.dumps({"phase": name, "description": desc, "index_build_ms": build_ms,
                                "llm_model": llm.model, **report}, indent=2), encoding="utf-8")
    print(f"    saved -> {path.relative_to(ROOT)}")
    return path


def build_ragas_metrics():
    """Initialize RAGAS metrics backed by Gemini's OpenAI-compatible endpoint."""
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    client = AsyncOpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_OPENAI_URL, max_retries=5)
    judge_model = os.getenv("RAGAS_JUDGE_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    judge = llm_factory(judge_model, provider="openai", client=client, max_tokens=2048)
    embeddings = HuggingFaceEmbeddings(model="BAAI/bge-small-en-v1.5")
    return judge_model, {
        "faithfulness": Faithfulness(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
    }


async def grade_row(row: dict, metrics: dict, gate: asyncio.Semaphore) -> dict:
    """Compute RAGAS metrics for a single answered, answerable evaluation item."""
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
            except Exception as e:
                # Isolate judge failures per metric so remaining evaluations still complete.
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
    data["ragas"] = {"judge_model": judge_model, **{
        m: _nanmean([r["ragas"][m] for r in rows]) for m in metrics}}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _nanmean(values: list[float]) -> float | None:
    clean = [v for v in values if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else None


COLUMNS = [  # (column header, (json section, key), format string)
    ("page hit", ("summary", "page_hit@k"), "{:.2f}"),
    ("fact recall", ("summary", "fact_recall@k"), "{:.2f}"),
    ("answer acc", ("summary", "answer_accuracy"), "{:.2f}"),
    ("distractors", ("summary", "distractor_hits"), "{:d}"),
    ("false refusals", ("summary", "false_refusals"), "{:d}"),
    ("RAGAS faithful", ("ragas", "faithfulness"), "{:.2f}"),
    ("RAGAS ctx recall", ("ragas", "context_recall"), "{:.2f}"),
    ("RAGAS relevancy", ("ragas", "answer_relevancy"), "{:.2f}"),
    ("retrieval P50 ms", ("summary", "retrieval_p50_ms"), "{:.0f}"),
    ("retrieval P95 ms", ("summary", "retrieval_p95_ms"), "{:.0f}"),
    ("LLM P50 ms", ("summary", "llm_p50_ms"), "{:.0f}"),
]


def comparison_rows() -> list[tuple[str, str, list[str]]]:
    rows = []
    for name, (desc, _) in PHASES.items():
        path = BENCH_DIR / f"{name}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        for _, (section, key), fmt in COLUMNS:
            v = data.get(section, {}).get(key)
            cells.append("-" if v is None else fmt.format(v))
        rows.append((name, desc, cells))
    return rows


def print_and_write_table() -> None:
    rows = comparison_rows()
    if not rows:
        print("No benchmark results yet -- run with --run first.")
        return
    headers = [h for h, _, _ in COLUMNS]
    print("\n" + "=" * 140)
    print(f"{'phase':<6}" + "".join(f"{h:>12}" for h in ["page hit", "fact rec", "answer", "distract",
                                                           "false ref", "R:faith", "R:ctxrec", "R:relev",
                                                           "ret P50", "ret P95", "LLM P50"]))
    print("-" * 140)
    for name, desc, cells in rows:
        print(f"{name:<6}" + "".join(f"{c:>12}" for c in cells) + f"   {desc}")
    print("=" * 140)

    md = ["# Benchmark: all phases on eval v2 (26 questions, 4 companies)", "",
          f"Generated by `phase6_benchmark.py` on {time.strftime('%Y-%m-%d %H:%M')}.", "",
          "| Phase | What it adds | " + " | ".join(headers) + " |",
          "|---|---|" + "---:|" * len(headers)]
    md += [f"| {n} | {d} | " + " | ".join(c) + " |" for n, d, c in rows]
    md += ["", "**How to read it**", "",
           "- **page hit / fact recall**: did search bring back the right page / the exact figures?",
           "- **answer acc**: our own grader (exact figures present, or a correct refusal for unanswerable questions).",
           "- **distractors**: answers that quoted a trap figure (wrong year, wrong company).",
           "- **RAGAS**: an LLM judge (Gemini) grading faithfulness, context recall and answer relevancy, "
           "on answerable questions only.",
           "- **Latency**: retrieval runs locally on CPU, LLM time is the Gemini call.", ""]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_MD.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: benchmark all phases + RAGAS")
    parser.add_argument("--run", action="store_true", help="answer the eval with each phase (uses Gemini)")
    parser.add_argument("--ragas", action="store_true", help="grade saved answers with RAGAS (uses Gemini)")
    parser.add_argument("--phases", nargs="+", choices=list(PHASES), default=list(PHASES))
    parser.add_argument("--repeats", type=int, default=3, help="retrieval repeats per question (latency stats)")
    parser.add_argument("--llm-delay", type=float, default=0.0, help="seconds between answer calls")
    parser.add_argument("--concurrency", type=int, default=4, help="parallel RAGAS judge calls")
    args = parser.parse_args()

    if args.run:
        llm = build_llm_client()
        if llm is None:
            raise SystemExit("[X] The benchmark needs an LLM -- set GEMINI_API_KEY in .env")
        for name in args.phases:
            run_phase(name, llm, args.repeats, args.llm_delay)

    if args.ragas:
        if not os.getenv("GEMINI_API_KEY"):
            raise SystemExit("[X] RAGAS uses Gemini as the judge -- set GEMINI_API_KEY in .env")
        judge_model, metrics = build_ragas_metrics()
        print(f"\nRAGAS grading with judge={judge_model}")

        # Reuse a single event loop so the shared AsyncOpenAI client stays bound to one loop.
        async def grade_all() -> None:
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
