"""
Phase 5: Grounded citation enforcement and NLI faithfulness verification.

Enforces a Pydantic `GroundedResponse` schema mapping every atomic claim to
`[chunk_id, page_number]` citations, then gates output through structural citation
validation and NLI entailment scoring (`cross-encoder/nli-deberta-v3-small`).

Run:
  python phase5_grounded_citations.py --demo-verify
  python phase5_grounded_citations.py --ask "What was Corvane's net income in 2023?" --show-chunks
  python phase5_grounded_citations.py --eval v2 --llm-delay 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import CrossEncoder

from phase1_naive_rag import (
    EMBED_MODEL, EVAL_SETS, ROOT, TOP_K,
    Chunk, LLMUnavailable, add_common_args, build_llm_client,
    percentile, print_report, save_results, score_answer, _mean,
)
from phase3_hybrid_rag import labelled_corpus_chunks
from phase4_rerank_cache import RERANK_CANDIDATES, RERANK_MODEL, RerankedHybridIndex

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
ENTAILMENT_THRESHOLD = 0.50

STRUCTURED_SYSTEM_PROMPT = (
    "You answer questions about companies' annual reports using ONLY the provided context excerpts. "
    "Return valid JSON matching the GroundedResponse schema. "
    "Break your answer into short, atomic factual claims. Every claim MUST include at least one "
    "citation with the exact integer chunk_id and exact integer page_number from the excerpt header. "
    "Quote numbers exactly as they appear in the context. "
    "If the context does not contain the answer, set answered=false, explain briefly in refusal_reason, "
    "and return claims=[]."
)


class CitationSpan(BaseModel):
    chunk_id: int = Field(..., description="Exact chunk_id from the retrieved context header")
    page_number: int = Field(..., description="Exact 1-based page number from that chunk's pages")


class CitedClaim(BaseModel):
    sentence: str = Field(..., min_length=1, description="One atomic factual claim")
    citations: list[CitationSpan] = Field(default_factory=list)


class GroundedResponse(BaseModel):
    answered: bool = Field(..., description="False if the context lacks the information")
    refusal_reason: str | None = Field(default=None, description="Reason when answered=false")
    claims: list[CitedClaim] = Field(default_factory=list)


ClaimStatus = Literal["SUPPORTED", "UNGROUNDED_CITATION", "CONTRADICTED", "UNSUPPORTED"]


@dataclass
class VerifiedClaimResult:
    sentence: str
    citations: list[CitationSpan]
    status: ClaimStatus
    entailment_prob: float
    contradiction_prob: float
    neutral_prob: float
    reason: str


@dataclass
class VerifiedAnswer:
    answered: bool
    verified_text: str
    claims: list[VerifiedClaimResult]
    rejected_claims: list[VerifiedClaimResult]
    faithfulness_score: float
    all_supported: bool
    raw_response: GroundedResponse


def format_grounded_context(retrieved: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for c, _ in retrieved:
        blocks.append(
            f"[chunk_id={c.chunk_id} | page_numbers={c.pages} | doc_id={c.doc_id}]\n{c.text}"
        )
    return "\n\n".join(blocks)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def generate_structured_answer(
    llm,
    question: str,
    retrieved: list[tuple[Chunk, float]],
) -> tuple[GroundedResponse | None, float, str | None]:
    """
    Call the LLM requesting JSON conforming to GroundedResponse.
    Uses Gemini's native response_schema when available; falls back to JSON prompt + Pydantic validation.
    """
    context = format_grounded_context(retrieved)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
    t0 = time.perf_counter()

    try:
        if hasattr(llm, "client") and llm.__class__.__name__ == "GeminiLLM":
            import httpx2
            from google.genai import errors, types
            try:
                response = llm.client.models.generate_content(
                    model=llm.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=STRUCTURED_SYSTEM_PROMPT,
                        max_output_tokens=2048,
                        response_mime_type="application/json",
                        response_schema=GroundedResponse,
                        thinking_config=types.ThinkingConfig(thinking_level="low"),
                    ),
                )
                raw_text = (response.text or "").strip()
            except errors.ClientError as e:
                if e.code in (401, 403):
                    raise SystemExit("[X] GEMINI_API_KEY was rejected.")
                if e.code == 429:
                    raise LLMUnavailable("rate limited (429) after retries")
                raise SystemExit(f"[X] Gemini request failed ({e.code}): {e.message}")
            except errors.ServerError as e:
                raise LLMUnavailable(f"server error ({e.code}) after retries")
            except httpx2.TransportError as e:
                raise LLMUnavailable(f"network error: {type(e).__name__}")
        else:
            schema_hint = json.dumps(GroundedResponse.model_json_schema())
            raw_text = llm.complete(
                f"{STRUCTURED_SYSTEM_PROMPT}\nJSON Schema:\n{schema_hint}",
                user_prompt,
            )
    except LLMUnavailable as e:
        return None, (time.perf_counter() - t0) * 1000, str(e)

    latency_ms = (time.perf_counter() - t0) * 1000
    try:
        parsed = GroundedResponse.model_validate_json(_strip_json_fences(raw_text))
        return parsed, latency_ms, None
    except (ValidationError, ValueError) as e:
        return GroundedResponse(
            answered=False,
            refusal_reason=f"Invalid structured JSON from LLM: {type(e).__name__}",
            claims=[],
        ), latency_ms, None


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _premise_windows(premise: str) -> list[str]:
    """
    Build sentence-level premise windows alongside the full chunk.
    MNLI models are trained on 1-2 sentence premises and score multi-sentence
    paragraphs as 'neutral' even when one sentence directly entails the claim.
    """
    prefix_m = re.match(r"^(\[[^\]]+\]\s*)+", premise)
    prefix = prefix_m.group(0).strip() if prefix_m else ""
    body = premise[len(prefix):].strip() if prefix else premise
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", body) if s.strip()]
    windows = [premise]
    for s in sents:
        if s not in windows:
            windows.append(s)
        if prefix:
            with_header = f"{prefix} {s}"
            if with_header not in windows:
                windows.append(with_header)
    return windows


class FaithfulnessVerifier:
    """
    Verifies every claim against retrieved chunks:
      1. Citation Integrity: chunk_id must be in retrieved chunks and page_number in chunk.pages.
      2. NLI Check: premise (cited chunk text or sentence window) must ENTAIL hypothesis (claim.sentence).
    """

    def __init__(
        self,
        nli_model: str = NLI_MODEL,
        entailment_threshold: float = ENTAILMENT_THRESHOLD,
        nli_cross_encoder: CrossEncoder | None = None,
    ) -> None:
        self.entailment_threshold = entailment_threshold
        self.nli = nli_cross_encoder if nli_cross_encoder is not None else CrossEncoder(nli_model)
        id2label = getattr(getattr(self.nli, "model", None), "config", None)
        mapping = getattr(id2label, "id2label", {0: "contradiction", 1: "entailment", 2: "neutral"})
        self.label_to_idx = {str(v).lower(): int(k) for k, v in mapping.items()}

    def _score_nli(self, premises: list[str], hypothesis: str) -> dict[str, float]:
        windows: list[str] = []
        for p in premises:
            for w in _premise_windows(p):
                if w not in windows:
                    windows.append(w)
        if len(premises) > 1:
            joined = " ".join(premises)
            if joined not in windows:
                windows.insert(0, joined)

        batch_logits = np.asarray(
            self.nli.predict([(w, hypothesis) for w in windows], show_progress_bar=False)
        )
        scored = []
        for logits in batch_logits:
            probs = _softmax(logits.astype(np.float64))
            scored.append({
                "contradiction": float(probs[self.label_to_idx["contradiction"]]),
                "entailment": float(probs[self.label_to_idx["entailment"]]),
                "neutral": float(probs[self.label_to_idx["neutral"]]),
            })

        best_entail = max(scored, key=lambda x: x["entailment"])
        if best_entail["entailment"] >= self.entailment_threshold:
            return best_entail
        best_contra = max(scored, key=lambda x: x["contradiction"])
        if best_contra["contradiction"] > best_entail["entailment"] and best_contra["contradiction"] >= 0.5:
            return best_contra
        return best_entail

    def verify(
        self,
        response: GroundedResponse,
        retrieved: list[tuple[Chunk, float]],
    ) -> VerifiedAnswer:
        chunk_by_id = {c.chunk_id: c for c, _ in retrieved}

        if not response.answered or not response.claims:
            reason = response.refusal_reason or "I don't know based on the provided context."
            return VerifiedAnswer(
                answered=False,
                verified_text=f"I don't know. ({reason})" if response.refusal_reason else "I don't know.",
                claims=[],
                rejected_claims=[],
                faithfulness_score=1.0,
                all_supported=True,
                raw_response=response,
            )

        results: list[VerifiedClaimResult] = []
        supported_sentences: list[str] = []
        rejected: list[VerifiedClaimResult] = []

        for claim in response.claims:
            if not claim.citations:
                res = VerifiedClaimResult(
                    sentence=claim.sentence,
                    citations=[],
                    status="UNGROUNDED_CITATION",
                    entailment_prob=0.0,
                    contradiction_prob=0.0,
                    neutral_prob=1.0,
                    reason="Claim has no citations.",
                )
                results.append(res)
                rejected.append(res)
                continue

            invalid_spans: list[str] = []
            premises: list[str] = []
            for span in claim.citations:
                chunk = chunk_by_id.get(span.chunk_id)
                if chunk is None:
                    invalid_spans.append(f"chunk_id={span.chunk_id} not in retrieved context")
                elif span.page_number not in chunk.pages:
                    invalid_spans.append(
                        f"page_number={span.page_number} not in chunk {span.chunk_id} pages={chunk.pages}"
                    )
                else:
                    premises.append(chunk.text)

            if invalid_spans or not premises:
                res = VerifiedClaimResult(
                    sentence=claim.sentence,
                    citations=claim.citations,
                    status="UNGROUNDED_CITATION",
                    entailment_prob=0.0,
                    contradiction_prob=0.0,
                    neutral_prob=1.0,
                    reason="; ".join(invalid_spans),
                )
                results.append(res)
                rejected.append(res)
                continue

            probs = self._score_nli(premises, claim.sentence)
            entail_p = probs["entailment"]
            contra_p = probs["contradiction"]
            neut_p = probs["neutral"]

            if contra_p >= entail_p and contra_p >= neut_p:
                status: ClaimStatus = "CONTRADICTED"
                reason = f"NLI contradiction ({contra_p:.2f})"
            elif entail_p >= self.entailment_threshold and entail_p >= neut_p:
                status = "SUPPORTED"
                reason = f"NLI entailed ({entail_p:.2f})"
            else:
                status = "UNSUPPORTED"
                reason = f"NLI neutral/low entailment (entail={entail_p:.2f}, neutral={neut_p:.2f})"

            res = VerifiedClaimResult(
                sentence=claim.sentence,
                citations=claim.citations,
                status=status,
                entailment_prob=entail_p,
                contradiction_prob=contra_p,
                neutral_prob=neut_p,
                reason=reason,
            )
            results.append(res)
            if status == "SUPPORTED":
                cites = ", ".join(f"[chunk {s.chunk_id}, p.{s.page_number}]" for s in claim.citations)
                supported_sentences.append(f"{claim.sentence} {cites}")
            else:
                rejected.append(res)

        faithfulness = len(supported_sentences) / len(results) if results else 1.0
        if supported_sentences:
            verified_text = " ".join(supported_sentences)
            answered = True
        else:
            verified_text = "I don't know. All generated claims failed citation or faithfulness verification."
            answered = False

        return VerifiedAnswer(
            answered=answered,
            verified_text=verified_text,
            claims=results,
            rejected_claims=rejected,
            faithfulness_score=faithfulness,
            all_supported=(len(rejected) == 0),
            raw_response=response,
        )


def evaluate_grounded(
    index: RerankedHybridIndex,
    llm,
    verifier: FaithfulnessVerifier,
    eval_path: Path,
    llm_delay: float = 0.0,
) -> dict:
    items = json.loads(eval_path.read_text(encoding="utf-8"))["items"]
    per_question, retrieval_ms, llm_ms, verify_ms = [], [], [], []

    for item in items:
        q = item["user_input"]
        answerable = item.get("answerable", True)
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
            raw_resp, gen_ms, error = generate_structured_answer(llm, q, retrieved)
            if error:
                row["llm_error"] = error
            else:
                llm_ms.append(gen_ms)
                tv = time.perf_counter()
                verified = verifier.verify(raw_resp, retrieved)
                verify_ms.append((time.perf_counter() - tv) * 1000)
                row["answer"] = verified.verified_text
                row["faithfulness_score"] = verified.faithfulness_score
                row["rejected_claims"] = [
                    {"sentence": rc.sentence, "status": rc.status, "reason": rc.reason}
                    for rc in verified.rejected_claims
                ]
                row["answer_score"], row["distractor_hit"], row["refused"] = score_answer(
                    verified.verified_text, item
                )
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
            summary["mean_faithfulness"] = _mean([r["faithfulness_score"] for r in answered])
            summary["total_rejected_claims"] = sum(len(r["rejected_claims"]) for r in answered)
            summary["distractor_hits"] = sum(r["distractor_hit"] for r in answered)
            summary["false_refusals"] = sum(r["refused"] for r in answered if r["answerable"])
            summary["llm_p50_ms"] = percentile(llm_ms, 50)
            summary["verify_p50_ms"] = percentile(verify_ms, 50)

    by_category: dict[str, dict] = {}
    for cat in dict.fromkeys(r["category"] for r in per_question):
        rows = [r for r in per_question if r["category"] == cat]
        by_category[cat] = {
            "n": len(rows),
            "fact_recall": _mean([r["fact_recall"] for r in rows if r["answerable"]]),
            "answer_accuracy": _mean([r["answer_score"] for r in rows if "answer_score" in r]),
        }
    return {"summary": summary, "by_category": by_category, "questions": per_question}


def run_verify_demo(verifier: FaithfulnessVerifier) -> None:
    """Offline demo showing citation integrity + NLI filtering on synthetic claims."""
    sample_chunks = [
        (Chunk(
            chunk_id=41,
            text="[Corvane Systems, Inc. (CRVN) | Form 10-K] CONSOLIDATED STATEMENTS OF OPERATIONS | Net income | Years ended Dec 31, 2024: 51,200 | Years ended Dec 31, 2023: 45,103",
            pages=[3],
            start_char=0,
            doc_id="corvane_systems_CRVN_10k",
        ), 0.99),
    ]
    mock_response = GroundedResponse(
        answered=True,
        claims=[
            CitedClaim(
                sentence="Corvane Systems reported net income of 45,103 million in fiscal 2023.",
                citations=[CitationSpan(chunk_id=41, page_number=3)],
            ),
            CitedClaim(
                sentence="Corvane Systems reported net income of 99,999 million in fiscal 2023.",
                citations=[CitationSpan(chunk_id=41, page_number=3)],
            ),
            CitedClaim(
                sentence="Corvane Systems' CEO is Jane Doe.",
                citations=[CitationSpan(chunk_id=41, page_number=3)],
            ),
            CitedClaim(
                sentence="Revenue grew 12% due to European expansion.",
                citations=[CitationSpan(chunk_id=999, page_number=8)],
            ),
        ],
    )
    verified = verifier.verify(mock_response, sample_chunks)
    print(f"\nSTAGE 4 VERIFICATION DEMO   [model={NLI_MODEL}, threshold={verifier.entailment_threshold}]")
    print("-" * 96)
    for c in verified.claims:
        print(f"  [{c.status:<20}] {c.sentence}")
        print(f"      reason={c.reason}  (entail={c.entailment_prob:.2f}, contra={c.contradiction_prob:.2f}, neutral={c.neutral_prob:.2f})")
    print("-" * 96)
    print(f"  faithfulness_score: {verified.faithfulness_score:.2f}  ({len(verified.claims) - len(verified.rejected_claims)}/{len(verified.claims)} supported)")
    print(f"  verified_text:      {verified.verified_text}")
    print("-" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 (Stage 4): grounded citations + NLI faithfulness check")
    add_common_args(parser)
    parser.add_argument("--demo-verify", action="store_true", help="run offline NLI + citation verification demo")
    args = parser.parse_args()

    print(f"[1/4] Loading NLI Faithfulness Verifier ({NLI_MODEL}) ...")
    verifier = FaithfulnessVerifier()

    if args.demo_verify:
        run_verify_demo(verifier)
        return

    eval_path, pdfs = EVAL_SETS[args.eval]
    print(f"[2/4] Structured parsing + company labels for {len(pdfs)} document(s) ...")
    chunks = labelled_corpus_chunks(pdfs)

    print(f"[3/4] Building RerankedHybridIndex ({RERANK_MODEL}) ...")
    index = RerankedHybridIndex()
    build_ms = index.build(chunks)

    llm = None if args.retrieval_only else build_llm_client(args.provider)
    mode = f"grounded+NLI ({llm.model})" if llm else "retrieval-only"

    if args.ask:
        retrieved = index.search(args.ask)
        for c, score in retrieved:
            print(f"  chunk {c.chunk_id:>3}  {c.doc_id}  pages={c.pages}  rerank_score={score:.4f}")
            if args.show_chunks:
                print("    | " + c.text.replace("\n", "\n    | "))
        if llm:
            raw_resp, gen_ms, error = generate_structured_answer(llm, args.ask, retrieved)
            if error:
                print(f"\nLLM FAILED: {error}")
                return
            verified = verifier.verify(raw_resp, retrieved)
            print(f"\nVerified Answer ({gen_ms:.0f} ms LLM, faithfulness={verified.faithfulness_score:.2f}):")
            print(f"  {verified.verified_text}")
            if verified.rejected_claims:
                print("\nFlagged / Rejected Claims:")
                for rc in verified.rejected_claims:
                    print(f"  - [{rc.status}] {rc.sentence} ({rc.reason})")
        return

    print(f"[4/4] Evaluating grounded pipeline against {eval_path.name} ({mode}) ...")
    report = evaluate_grounded(index, llm, verifier, eval_path, args.llm_delay)
    config = {
        "eval": args.eval, "num_docs": len(pdfs), "num_chunks": len(chunks),
        "index_build_ms": build_ms, "mode": mode,
        "chunking": "structured + company label",
        "retrieval": f"hybrid BM25+dense (RRF top {RERANK_CANDIDATES}) -> {RERANK_MODEL} top {TOP_K}",
        "verifier": NLI_MODEL,
        "top_k": TOP_K, "embed_model": EMBED_MODEL, "llm_model": llm.model if llm else None,
    }
    print_report(report, config, title="PHASE 5 (STAGE 4) -- GROUNDED CITATIONS + NLI FAITHFULNESS")
    print(f"\nSaved -> {save_results('phase5_grounded', config, report).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
