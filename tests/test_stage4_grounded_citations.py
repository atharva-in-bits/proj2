"""Unit tests for Stage 4 grounded citation enforcement and NLI faithfulness verification."""
from types import SimpleNamespace

from phase1_naive_rag import Chunk
from phase5_grounded_citations import (
    CitationSpan,
    CitedClaim,
    FaithfulnessVerifier,
    GroundedResponse,
)


def _sample_chunks() -> list[tuple[Chunk, float]]:
    return [
        (
            Chunk(
                chunk_id=41,
                text=(
                    "[Corvane Systems, Inc. (CRVN) | Form 10-K] CONSOLIDATED STATEMENTS OF OPERATIONS "
                    "| Net income | Years ended Dec 31, 2024: 51,200 | Years ended Dec 31, 2023: 45,103"
                ),
                pages=[3],
                start_char=0,
                doc_id="corvane_systems_CRVN_10k",
            ),
            0.98,
        ),
        (
            Chunk(
                chunk_id=72,
                text=(
                    "[Corvane Systems, Inc. (CRVN) | Form 10-K] Note 9 - Debt | Senior facility code "
                    "TLF-2029-C carries a fixed interest rate of 4.65%."
                ),
                pages=[5],
                start_char=0,
                doc_id="corvane_systems_CRVN_10k",
            ),
            0.91,
        ),
    ]


class _FakeNLI:
    """Deterministic NLI stub mimicking cross-encoder/nli-deberta-v3-small logits."""

    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

    def predict(self, pairs, show_progress_bar=False):
        out = []
        for premise, hypothesis in pairs:
            if "45,103" in premise and "45,103" in hypothesis:
                out.append([-4.5, 3.8, 0.5])      # entailment
            elif "45,103" in premise and "99,999" in hypothesis:
                out.append([5.2, -3.1, -2.0])     # contradiction
            else:
                out.append([0.2, -3.5, 4.4])      # neutral / unsupported
        return out


def test_supported_claim_passes():
    verifier = FaithfulnessVerifier(nli_cross_encoder=_FakeNLI())
    resp = GroundedResponse(
        answered=True,
        claims=[
            CitedClaim(
                sentence="Corvane Systems reported net income of 45,103 million in fiscal 2023.",
                citations=[CitationSpan(chunk_id=41, page_number=3)],
            )
        ],
    )
    verified = verifier.verify(resp, _sample_chunks())
    assert verified.answered is True
    assert verified.all_supported is True
    assert verified.faithfulness_score == 1.0
    assert "[chunk 41, p.3]" in verified.verified_text


def test_hallucinated_chunk_id_is_rejected():
    verifier = FaithfulnessVerifier(nli_cross_encoder=_FakeNLI())
    resp = GroundedResponse(
        answered=True,
        claims=[
            CitedClaim(
                sentence="Corvane Systems reported net income of 45,103 million in fiscal 2023.",
                citations=[CitationSpan(chunk_id=999, page_number=3)],
            )
        ],
    )
    verified = verifier.verify(resp, _sample_chunks())
    assert verified.answered is False
    assert verified.faithfulness_score == 0.0
    assert verified.rejected_claims[0].status == "UNGROUNDED_CITATION"


def test_wrong_page_number_is_rejected():
    verifier = FaithfulnessVerifier(nli_cross_encoder=_FakeNLI())
    resp = GroundedResponse(
        answered=True,
        claims=[
            CitedClaim(
                sentence="Corvane Systems reported net income of 45,103 million in fiscal 2023.",
                citations=[CitationSpan(chunk_id=41, page_number=9)],
            )
        ],
    )
    verified = verifier.verify(resp, _sample_chunks())
    assert verified.answered is False
    assert verified.rejected_claims[0].status == "UNGROUNDED_CITATION"


def test_contradicted_and_neutral_claims_filtered_while_keeping_supported():
    verifier = FaithfulnessVerifier(nli_cross_encoder=_FakeNLI())
    resp = GroundedResponse(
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
                citations=[CitationSpan(chunk_id=72, page_number=5)],
            ),
        ],
    )
    verified = verifier.verify(resp, _sample_chunks())
    assert verified.answered is True
    assert verified.all_supported is False
    assert abs(verified.faithfulness_score - (1 / 3)) < 1e-6
    assert len(verified.rejected_claims) == 2
    assert verified.rejected_claims[0].status == "CONTRADICTED"
    assert verified.rejected_claims[1].status == "UNSUPPORTED"
    assert "45,103" in verified.verified_text
    assert "99,999" not in verified.verified_text
    assert "Jane Doe" not in verified.verified_text


def test_clean_refusal_passes():
    verifier = FaithfulnessVerifier(nli_cross_encoder=_FakeNLI())
    resp = GroundedResponse(
        answered=False,
        refusal_reason="2021 revenue is not present in the excerpts.",
        claims=[],
    )
    verified = verifier.verify(resp, _sample_chunks())
    assert verified.answered is False
    assert verified.all_supported is True
    assert verified.faithfulness_score == 1.0
    assert "I don't know" in verified.verified_text


def test_multisentence_paragraph_entails_via_sentence_window():
    class _SentWindowNLI:
        model = SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

        def predict(self, pairs, show_progress_bar=False):
            out = []
            for premise, _ in pairs:
                if "Overview." in premise:
                    out.append([-1.0, -3.0, 4.0])    # whole paragraph looks neutral
                elif "Project Helios" in premise:
                    out.append([-3.0, 4.0, -1.0])    # matching sentence entails
                else:
                    out.append([-1.0, -3.0, 4.0])
            return out

    para_chunk = (
        Chunk(
            chunk_id=10,
            text="[Nimbus (NMBD)] Overview. Project Helios cuts power by 40%. R&D rose 4.9%.",
            pages=[1],
            start_char=0,
            doc_id="nimbus_dynamics_NMBD_10k",
        ),
        0.95,
    )
    verifier = FaithfulnessVerifier(nli_cross_encoder=_SentWindowNLI())
    resp = GroundedResponse(
        answered=True,
        claims=[
            CitedClaim(
                sentence="Project Helios cuts power by 40%.",
                citations=[CitationSpan(chunk_id=10, page_number=1)],
            )
        ],
    )
    verified = verifier.verify(resp, [para_chunk])
    assert verified.answered is True
    assert verified.faithfulness_score == 1.0
