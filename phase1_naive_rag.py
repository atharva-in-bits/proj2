"""
Phase 1: Naive RAG baseline.

Pipeline: PDFs -> raw text -> fixed-size character chunks (LlamaIndex TextNodes)
-> dense embeddings (BAAI/bge-small-en-v1.5) -> Qdrant via LlamaIndex -> top-k -> optional LLM answer.

This file also holds the shared LLM adapters and the evaluation loop used by every phase.

Run:
  python phase1_naive_rag.py
  python phase1_naive_rag.py --eval v1
  python phase1_naive_rag.py --retrieval-only
  python phase1_naive_rag.py --ask "What was Corvane's net income in 2023?" --show-chunks
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
from llama_index.core.schema import NodeWithScore, TextNode

from rag_core import (
    EMBED_MODEL, DenseIndex, chunk_id, doc_id, file_version, llm_text, make_node,
    node_pages,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

EVAL_SETS = {
    "v1": (ROOT / "data" / "eval_dataset.json", [ROOT / "data" / "sample_10k.pdf"]),
    "v2": (ROOT / "data" / "eval_dataset_v2.json", sorted((ROOT / "data" / "corpus").glob("*.pdf"))),
    "v3": (ROOT / "data" / "eval_dataset_v3.json", sorted((ROOT / "data" / "corpus").glob("*.pdf"))),
    # Real public PDFs (fetch first: python scripts/fetch_real_world_corpus.py). Kept separate from
    # the synthetic sets: different documents, different questions, never mixed in one score.
    "rw": (ROOT / "data" / "eval_real_world.json", sorted((ROOT / "data" / "real_world" / "corpus").glob("*.pdf"))),
}
DEFAULT_EVAL = "v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

REFUSAL_PATTERN = re.compile(
    r"i don't know|i do not know|not (?:contain|provide|mention|include|state|specif|disclose|available)"
    r"|no information|cannot (?:determine|find|answer)|unable to (?:determine|find|answer)"
    r"|insufficient evidence",
    re.IGNORECASE,
)

Retrieved = list[NodeWithScore]


def NEGATIVE_ANSWER(fact: str) -> re.Pattern:
    """Pattern that accepts `fact` only when the answer states it as negative."""
    f = re.escape(fact)
    words = (r"loss|losses|lost|negative|deficit|decline|declined|decrease|decreased|fell|drop|dropped|"
             r"benefit|used|outflow|spent|reduction|down")
    return re.compile(rf"\(\s*\$?\s*{f}|[-−–]\s*\$?\s*{f}|(?:{words})\b[^.]{{0,60}}{f}|{f}[^.]{{0,40}}\b(?:{words})",
                      re.IGNORECASE)


def load_pages(pdf_path: Path) -> list[str]:
    """Extract raw page text in PDF content-stream order without layout parsing."""
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text() for page in doc]


def naive_chunk(pages: list[str], pdf_path: Path, size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP) -> list[TextNode]:
    """Slice concatenated document text into overlapping fixed-width windows while tracking page spans."""
    document_id, version = pdf_path.stem, file_version(pdf_path)
    full_text = ""
    page_ranges: list[tuple[int, int, int]] = []          # (page_no, start, end)
    for page_no, text in enumerate(pages, start=1):
        start = len(full_text)
        full_text += text + "\n"
        page_ranges.append((page_no, start, len(full_text)))

    nodes: list[TextNode] = []
    step = size - overlap
    for start in range(0, len(full_text), step):
        end = min(start + size, len(full_text))
        text = full_text[start:end]
        if text.strip():
            spans = [[p, max(s, start) - start, min(e, end) - start] for p, s, e in page_ranges
                     if s < end and e > start]
            nodes.append(make_node(
                text, chunk_id=f"{document_id}:naive:{len(nodes):03d}", document_id=document_id,
                source_filename=pdf_path.name, document_version=version,
                page_numbers=[sp[0] for sp in spans], page_spans=spans,
                content_type="naive", chunk_index=len(nodes),
            ))
        if end == len(full_text):
            break
    return nodes


def naive_corpus_chunks(pdf_paths: list[Path]) -> list[TextNode]:
    """Chunk each document independently; ids are unique because they include the document id."""
    nodes: list[TextNode] = []
    for path in pdf_paths:
        nodes += naive_chunk(load_pages(path), path)
    return nodes


class NaiveVectorIndex:
    """Dense-only retrieval over Qdrant (through LlamaIndex)."""

    def __init__(self, dense: DenseIndex | None = None) -> None:
        self.dense = dense or DenseIndex()

    @property
    def embed_model(self):
        return self.dense.embed_model

    def build(self, nodes: list[TextNode]) -> float:
        """Embed every node and upsert into Qdrant. Returns build time in ms."""
        t0 = time.perf_counter()
        self.dense.build(nodes=nodes)
        return (time.perf_counter() - t0) * 1000

    def search(self, question: str, k: int = TOP_K, document_ids=None) -> Retrieved:
        return self.dense.search(question, k, document_ids)


# --------------------------------------------------------------------------- #
# Step 3: Generation -- the LLM answers from the retrieved chunks only
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You answer questions about companies' annual reports using ONLY the provided context "
    "excerpts. Each excerpt is labelled with its source document. Quote numbers exactly as they "
    "appear in the context. If the context does not contain the answer, say \"I don't know\". "
    "Keep the answer to one or two sentences."
)


class LLMUnavailable(Exception):
    """Transient provider failure (rate limit, 5xx, transport error)."""


class ClaudeLLM:
    """Anthropic Messages API adapter (reads ANTHROPIC_API_KEY)."""

    def __init__(self) -> None:
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")

    def complete(self, system: str, user: str) -> str:
        import anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except anthropic.AuthenticationError:
            raise SystemExit("[X] ANTHROPIC_API_KEY was rejected. Fix it in .env or use --retrieval-only.")
        except anthropic.RateLimitError:
            raise LLMUnavailable("rate limited (429)")
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise LLMUnavailable(f"server error ({e.status_code})")
            raise SystemExit(f"[X] Claude request failed ({e.status_code}): {e.message}")
        except anthropic.APIConnectionError:
            raise LLMUnavailable("network error")
        if response.stop_reason == "refusal":
            return "<refused>"
        return "".join(b.text for b in response.content if b.type == "text").strip()


class GeminiLLM:
    """Google Gemini API adapter (reads GEMINI_API_KEY)."""

    def __init__(self) -> None:
        from google import genai
        from google.genai import types
        self.client = genai.Client(http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(
                attempts=4, initial_delay=2.0, max_delay=30.0,
                http_status_codes=[429, 500, 502, 503, 504],
            ),
        ))
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    def complete(self, system: str, user: str) -> str:
        import httpx2
        from google.genai import errors, types
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=4096,
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
        except errors.ClientError as e:
            if e.code in (401, 403):
                raise SystemExit("[X] GEMINI_API_KEY was rejected. Fix it in .env or use --retrieval-only.")
            if e.code == 429:
                raise LLMUnavailable("rate limited (429) after retries")
            raise SystemExit(f"[X] Gemini request failed ({e.code}): {e.message}")
        except errors.ServerError as e:
            raise LLMUnavailable(f"server error ({e.code}) after retries")
        except httpx2.TransportError as e:
            # Catch HTTP/2 transport failures raised below the SDK error layer.
            raise LLMUnavailable(f"network error: {type(e).__name__}")
        return (response.text or "<empty response>").strip()


def build_llm_client(provider: str | None = None):
    """Select an LLM provider from CLI flag, LLM_PROVIDER, or configured API keys; returns None if unconfigured."""
    provider = provider or os.getenv("LLM_PROVIDER")
    if provider is None:
        if os.getenv("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider = "claude"
        else:
            return None
    return {"gemini": GeminiLLM, "claude": ClaudeLLM}[provider]()


def format_context(retrieved: Retrieved) -> str:
    """Context block shown to the LLM: a citation header per chunk, then its LLM-visible content."""
    return "\n\n".join(
        f"[chunk_id={chunk_id(n.node)} | document={doc_id(n.node)} | pages={node_pages(n.node)}]\n"
        f"{llm_text(n.node)}"
        for n in retrieved
    )


def generate_answer(llm, question: str, retrieved: Retrieved) -> tuple[str | None, float, str | None]:
    """Generate a free-text response from retrieved chunks, returning `(answer, latency_ms, error)`."""
    t0 = time.perf_counter()
    try:
        answer = llm.complete(SYSTEM_PROMPT, f"Context:\n{format_context(retrieved)}\n\nQuestion: {question}")
        return answer, (time.perf_counter() - t0) * 1000, None
    except LLMUnavailable as e:
        return None, (time.perf_counter() - t0) * 1000, str(e)


# --------------------------------------------------------------------------- #
# Step 4: Evaluation
# --------------------------------------------------------------------------- #
def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def score_answer(answer: str, item: dict) -> tuple[float, bool, bool]:
    """Returns (score, distractor_hit, refused)."""
    refused = bool(REFUSAL_PATTERN.search(answer))
    distractor_hit = any(d in answer for d in item.get("distractors", []))
    if not item.get("answerable", True):
        return (1.0 if refused and not distractor_hit else 0.0), distractor_hit, refused
    # Derived questions are graded on the computed result (not printed in the PDF) plus the inputs.
    facts = item["key_facts"] + item.get("derived_facts", [])
    found = [f.lower() in answer.lower() for f in facts]
    # A negative fact ("(67,899)") only counts if the answer keeps the sign: brackets, a minus, or a
    # loss/decline word. "Gains of 67,899" for a loss of 67,899 is wrong, not half right.
    for k, f in enumerate(facts):
        if found[k] and f in item.get("negative_facts", []):
            found[k] = bool(NEGATIVE_ANSWER(f).search(answer))
    return sum(found) / len(facts), distractor_hit, refused


def retrieval_metrics(item: dict, retrieved: Retrieved) -> dict:
    """Retrieval-quality fields for one eval item (shared by every phase's evaluator).

    Relevant evidence = the (document, page) pairs in the item's ground truth.
      page_hit     any retrieved chunk lies on a relevant page
      recall@k     fraction of relevant (document, page) pairs covered by the top k
      mrr          1 / rank of the first relevant chunk (0 if none)
      fact_recall  fraction of exact key facts present in the context the LLM sees
    """
    row = {"retrieved": [f"{chunk_id(n.node)}:p{node_pages(n.node)}" for n in retrieved]}
    if not item.get("answerable", True):
        return row
    context_norm = " ".join(" ".join(llm_text(n.node) for n in retrieved).split())
    expected_docs = item.get("expected_docs") or sorted({doc_id(n.node) for n in retrieved})
    relevant = {(d, p) for d in expected_docs for p in item["expected_pages"]}
    covered: set[tuple[str, int]] = set()
    first_rank = None
    for rank, n in enumerate(retrieved, start=1):
        hits = {(doc_id(n.node), p) for p in node_pages(n.node)} & relevant
        if hits and first_rank is None:
            first_rank = rank
        covered |= hits
    facts_found = [f for f in item["key_facts"] if f in context_norm]
    row.update(
        page_hit=bool(covered),
        recall_at_k=len(covered) / len(relevant) if relevant else None,
        mrr=1.0 / first_rank if first_rank else 0.0,
        fact_recall=len(facts_found) / len(item["key_facts"]),
        facts_missing=[f for f in item["key_facts"] if f not in facts_found],
    )
    return row


def retrieval_summary(rows: list[dict], retrieval_ms: list[float]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    return {
        "questions": len(rows),
        "page_hit@k": _mean([r["page_hit"] for r in answerable]),
        "recall@k": _mean([r["recall_at_k"] for r in answerable if r["recall_at_k"] is not None]),
        "mrr@k": _mean([r["mrr"] for r in answerable]),
        "fact_recall@k": _mean([r["fact_recall"] for r in answerable]),
        "retrieval_p50_ms": percentile(retrieval_ms, 50),
        "retrieval_p95_ms": percentile(retrieval_ms, 95),
    }


def by_category(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        cat_rows = [r for r in rows if r["category"] == cat]
        out[cat] = {
            "n": len(cat_rows),
            "fact_recall": _mean([r["fact_recall"] for r in cat_rows if r["answerable"]]),
            "answer_accuracy": _mean([r["answer_score"] for r in cat_rows if "answer_score" in r]),
        }
    return out


def evaluate(index, llm, repeats: int, eval_path: Path, llm_delay: float = 0.0) -> dict:
    items = json.loads(eval_path.read_text(encoding="utf-8"))["items"]
    per_question, retrieval_ms, llm_ms = [], [], []

    for item in items:
        q = item["user_input"]
        # Repeat retrieval to obtain stable P50/P95 latency measurements.
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            retrieved = index.search(q)
            retrieval_ms.append((time.perf_counter() - t0) * 1000)

        row = {"id": item["id"], "category": item["category"], "answerable": item.get("answerable", True),
               "split": item.get("split"), **retrieval_metrics(item, retrieved)}

        if llm is not None:
            answer, ms, error = generate_answer(llm, q, retrieved)
            if error:
                # Exclude transient provider errors from accuracy and latency aggregates.
                row["llm_error"] = error
            else:
                llm_ms.append(ms)
                row["answer"] = answer
                row["answer_score"], row["distractor_hit"], row["refused"] = score_answer(answer, item)
            if llm_delay:
                time.sleep(llm_delay)
        per_question.append(row)

    summary = retrieval_summary(per_question, retrieval_ms)
    answered = [r for r in per_question if "answer" in r]
    if llm is not None:
        summary["llm_answered"] = f"{len(answered)}/{len(per_question)}"
        if answered:
            summary["answer_accuracy"] = _mean([r["answer_score"] for r in answered])
            summary["distractor_hits"] = sum(r["distractor_hit"] for r in answered)
            summary["false_refusals"] = sum(r["refused"] for r in answered if r["answerable"])
            # Same definitions as Phase 5, so every phase reports coverage and abstention:
            # coverage = answerable questions that got an answer (no refusal);
            # correct abstention = unanswerable questions that were refused without a trap figure.
            summary["answer_coverage"] = _mean([not r["refused"] for r in answered if r["answerable"]])
            summary["correct_abstention_rate"] = _mean([r["answer_score"] for r in answered if not r["answerable"]])
            summary["llm_p50_ms"] = percentile(llm_ms, 50)
            summary["llm_p95_ms"] = percentile(llm_ms, 95)
    return {"summary": summary, "by_category": by_category(per_question), "questions": per_question}


def run_metadata() -> dict:
    """Provenance recorded with every result file, so numbers can be traced to code and machine."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                    text=True, timeout=5).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    return {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "git_dirty": dirty,
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
    }


def _fmt(v) -> str:
    return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def print_report(report: dict, config: dict, title: str = "PHASE 1 -- NAIVE RAG BASELINE") -> None:
    print("\n" + "=" * 96)
    print(f"{title}   [eval {config['eval']}]")
    print("=" * 96)
    print(f"docs={config['num_docs']}  chunks={config['num_chunks']}  chunking={config['chunking']}  "
          f"top_k={config['top_k']}  index_build={config['index_build_ms']:.0f} ms  mode={config['mode']}")
    print("-" * 96)
    print(f"{'question':<40}{'page_hit':<10}{'recall':<8}{'answer':<8}notes")
    for r in report["questions"]:
        hit = "-" if "page_hit" not in r else ("YES" if r["page_hit"] else "no")
        notes = []
        if r.get("facts_missing"):
            notes.append(f"missing {r['facts_missing']}")
        if r.get("distractor_hit"):
            notes.append("DISTRACTOR!")
        if r.get("llm_error"):
            notes.append(f"NOT SCORED ({r['llm_error']})")
        print(f"{r['id']:<40}{hit:<10}{_fmt(r.get('fact_recall')):<8}{_fmt(r.get('answer_score')):<8}"
              f"{'; '.join(notes)}")
        if "answer" in r:
            print(f"    -> {r['answer'][:140]}")
    print("-" * 96)
    print(f"{'category':<22}{'n':>4}{'fact_recall':>14}{'answer_acc':>14}")
    for cat, v in report["by_category"].items():
        print(f"{cat:<22}{v['n']:>4}{_fmt(v['fact_recall']):>14}{_fmt(v['answer_accuracy']):>14}")
    print("-" * 96)
    for k, v in report["summary"].items():
        print(f"  {k:<24} {v:.3f}" if isinstance(v, float) else f"  {k:<24} {v}")
    print("=" * 96)


def results_path(phase: str, eval_name: str, with_llm: bool) -> Path:
    """Retrieval-only runs get their own file so they can never overwrite an LLM run."""
    return RESULTS_DIR / f"{phase}_{eval_name}{'' if with_llm else '_retrieval'}.json"


def save_results(phase: str, config: dict, report: dict) -> Path:
    path = results_path(phase, config["eval"], with_llm=config["llm_model"] is not None)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"config": config, **report}, indent=2), encoding="utf-8")
    return path


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--eval", choices=sorted(EVAL_SETS), default=DEFAULT_EVAL, help="which eval set")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM call")
    parser.add_argument("--provider", choices=["gemini", "claude"], help="force an LLM provider")
    parser.add_argument("--repeats", type=int, default=20, help="retrieval repeats per question for latency stats")
    parser.add_argument("--llm-delay", type=float, default=0.0, help="seconds to wait between LLM calls")
    parser.add_argument("--ask", type=str, help="ask a single ad-hoc question instead of running the eval")
    parser.add_argument("--show-chunks", action="store_true", help="print retrieved chunk text (with --ask)")


def run_ask(index, llm, question: str, show_chunks: bool) -> None:
    retrieved = index.search(question)
    for n in retrieved:
        print(f"  {chunk_id(n.node):<44} pages={node_pages(n.node)}  score={n.score:.3f}")
        if show_chunks:
            print("    | " + llm_text(n.node).replace("\n", "\n    | "))
    if llm:
        answer, ms, error = generate_answer(llm, question, retrieved)
        print(f"\nAnswer ({ms:.0f} ms): {answer if answer is not None else 'FAILED -- ' + error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: naive RAG baseline")
    add_common_args(parser)
    args = parser.parse_args()
    eval_path, pdfs = EVAL_SETS[args.eval]

    print(f"[1/3] Loading + chunking {len(pdfs)} document(s) ...")
    chunks = naive_corpus_chunks(pdfs)

    print(f"[2/3] Loading embedding model {EMBED_MODEL} and indexing {len(chunks)} nodes ...")
    index = NaiveVectorIndex()
    build_ms = index.build(chunks)

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"retrieval+LLM ({llm.model})" if llm else "retrieval-only"
    if llm is None and not args.retrieval_only:
        print("      (no GEMINI_API_KEY / ANTHROPIC_API_KEY in .env -> running retrieval-only)")

    if args.ask:
        run_ask(index, llm, args.ask, args.show_chunks)
        return

    print(f"[3/3] Evaluating against {eval_path.name} ({mode}) ...")
    report = evaluate(index, llm, args.repeats, eval_path, args.llm_delay)
    config = {"eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(chunks),
              "index_build_ms": build_ms, "mode": mode,
              "chunking": f"naive {CHUNK_SIZE}/{CHUNK_OVERLAP} chars", "top_k": TOP_K,
              "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None, **run_metadata()}
    print_report(report, config)
    print(f"Saved -> {save_results('phase1_naive', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
