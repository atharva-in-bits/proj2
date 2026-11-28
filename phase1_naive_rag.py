"""
Phase 1: Naive RAG baseline.

Pipeline: PDFs -> raw text -> fixed-size character chunks -> dense embeddings
(BAAI/bge-small-en-v1.5) -> in-memory Qdrant -> top-k search -> optional LLM answer.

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
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

EVAL_SETS = {
    "v1": (ROOT / "data" / "eval_dataset.json", [ROOT / "data" / "sample_10k.pdf"]),
    "v2": (ROOT / "data" / "eval_dataset_v2.json", sorted((ROOT / "data" / "corpus").glob("*.pdf"))),
}
DEFAULT_EVAL = "v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4
COLLECTION = "rag_chunks"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# BGE asymmetric retrieval requires this prefix on queries only, not indexed passages.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

REFUSAL_PATTERN = re.compile(
    r"i don't know|i do not know|not (?:contain|provide|mention|include|state|specif|disclose|available)"
    r"|no information|cannot (?:determine|find|answer)|unable to (?:determine|find|answer)",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    chunk_id: int
    text: str
    pages: list[int]      # 1-based source page numbers spanned by this chunk
    start_char: int
    doc_id: str = ""


def load_pages(pdf_path: Path) -> list[str]:
    """Extract raw page text in PDF content-stream order without layout parsing."""
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text() for page in doc]


def naive_chunk(pages: list[str], doc_id: str = "", start_id: int = 0,
                size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Slice concatenated document text into overlapping fixed-width windows while tracking page spans."""
    full_text = ""
    page_ranges: list[tuple[int, int, int]] = []          # (page_no, start, end)
    for page_no, text in enumerate(pages, start=1):
        start = len(full_text)
        full_text += text + "\n"
        page_ranges.append((page_no, start, len(full_text)))

    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, len(full_text), step):
        end = min(start + size, len(full_text))
        text = full_text[start:end]
        if text.strip():
            pages_hit = [p for p, s, e in page_ranges if s < end and e > start]
            chunks.append(Chunk(start_id + len(chunks), text, pages_hit, start, doc_id))
        if end == len(full_text):
            break
    return chunks


def naive_corpus_chunks(pdf_paths: list[Path]) -> list[Chunk]:
    """Chunk each document independently with globally unique chunk IDs."""
    chunks: list[Chunk] = []
    for path in pdf_paths:
        chunks += naive_chunk(load_pages(path), doc_id=path.stem, start_id=len(chunks))
    return chunks


class NaiveVectorIndex:
    """Dense vector index backed by Qdrant."""

    def __init__(self, embed_model_name: str = EMBED_MODEL) -> None:
        self.embedder = SentenceTransformer(embed_model_name)
        self.dim = self.embedder.get_embedding_dimension()
        self.qdrant = QdrantClient(location=os.getenv("QDRANT_LOCATION", ":memory:"))

    def build(self, chunks: list[Chunk]) -> float:
        """Embed every chunk and upsert into Qdrant. Returns build time in ms."""
        t0 = time.perf_counter()
        if self.qdrant.collection_exists(COLLECTION):
            self.qdrant.delete_collection(COLLECTION)
        self.qdrant.create_collection(
            COLLECTION, vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE)
        )
        vectors = self.embedder.encode([c.text for c in chunks], normalize_embeddings=True,
                                       batch_size=32, show_progress_bar=False)
        self.qdrant.upsert(
            COLLECTION,
            points=[PointStruct(id=c.chunk_id, vector=v.tolist(), payload=asdict(c))
                    for c, v in zip(chunks, vectors)],
        )
        return (time.perf_counter() - t0) * 1000

    def search(self, question: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        """Embed the question, return the k nearest chunks with cosine scores."""
        qvec = self.embedder.encode(BGE_QUERY_PREFIX + question, normalize_embeddings=True)
        hits = self.qdrant.query_points(COLLECTION, query=qvec.tolist(), limit=k).points
        return [(Chunk(**h.payload), h.score) for h in hits]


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


def generate_answer(llm, question: str, retrieved: list[tuple[Chunk, float]]) -> tuple[str | None, float, str | None]:
    """Generate a response from retrieved chunks, returning `(answer, latency_ms, error)`."""
    context = "\n\n".join(
        f"[source: {c.doc_id} | page {c.pages} | chunk {c.chunk_id}]\n{c.text}" for c, _ in retrieved
    )
    t0 = time.perf_counter()
    try:
        answer = llm.complete(SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {question}")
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
    facts = item["key_facts"]
    return sum(f.lower() in answer.lower() for f in facts) / len(facts), distractor_hit, refused


def evaluate(index, llm, repeats: int, eval_path: Path, llm_delay: float = 0.0) -> dict:
    items = json.loads(eval_path.read_text(encoding="utf-8"))["items"]
    per_question, retrieval_ms, llm_ms = [], [], []

    for item in items:
        q = item["user_input"]
        answerable = item.get("answerable", True)
        # Repeat retrieval to obtain stable P50/P95 latency measurements.
        for _ in range(repeats):
            t0 = time.perf_counter()
            retrieved = index.search(q)
            retrieval_ms.append((time.perf_counter() - t0) * 1000)

        context_norm = " ".join(" ".join(c.text for c, _ in retrieved).split())
        locations = {(c.doc_id, p) for c, _ in retrieved for p in c.pages}
        expected_docs = item.get("expected_docs")

        row = {
            "id": item["id"], "category": item["category"], "answerable": answerable,
            "retrieved": [f"{c.doc_id}:p{c.pages}" for c, _ in retrieved],
        }
        if answerable:
            facts_found = [f for f in item["key_facts"] if f in context_norm]
            row["page_hit"] = any((expected_docs is None or d in expected_docs) and p in item["expected_pages"]
                                  for d, p in locations)
            row["fact_recall"] = len(facts_found) / len(item["key_facts"])
            row["facts_missing"] = [f for f in item["key_facts"] if f not in facts_found]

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

    answerable_rows = [r for r in per_question if r["answerable"]]
    summary = {
        "questions": len(per_question),
        "page_hit@k": _mean([r["page_hit"] for r in answerable_rows]),
        "fact_recall@k": _mean([r["fact_recall"] for r in answerable_rows]),
        "retrieval_p50_ms": percentile(retrieval_ms, 50),
        "retrieval_p95_ms": percentile(retrieval_ms, 95),
    }
    answered = [r for r in per_question if "answer" in r]
    if llm is not None:
        summary["llm_answered"] = f"{len(answered)}/{len(per_question)}"
        if answered:
            summary["answer_accuracy"] = _mean([r["answer_score"] for r in answered])
            summary["distractor_hits"] = sum(r["distractor_hit"] for r in answered)
            summary["false_refusals"] = sum(r["refused"] for r in answered if r["answerable"])
            summary["llm_p50_ms"] = percentile(llm_ms, 50)
            summary["llm_p95_ms"] = percentile(llm_ms, 95)

    by_category: dict[str, dict] = {}
    for cat in dict.fromkeys(r["category"] for r in per_question):
        rows = [r for r in per_question if r["category"] == cat]
        by_category[cat] = {
            "n": len(rows),
            "fact_recall": _mean([r["fact_recall"] for r in rows if r["answerable"]]),
            "answer_accuracy": _mean([r["answer_score"] for r in rows if "answer_score" in r]),
        }
    return {"summary": summary, "by_category": by_category, "questions": per_question}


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
    for c, score in retrieved:
        print(f"  chunk {c.chunk_id:>3}  {c.doc_id}  pages={c.pages}  score={score:.3f}")
        if show_chunks:
            print("    | " + c.text.replace("\n", "\n    | "))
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

    print(f"[2/3] Loading embedding model {EMBED_MODEL} and indexing {len(chunks)} chunks ...")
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
              "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None}
    print_report(report, config)
    print(f"Saved -> {save_results('phase1_naive', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
