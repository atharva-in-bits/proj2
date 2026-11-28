"""Smoke tests for FastAPI endpoints in api.py without loading ML models."""
import asyncio
from types import SimpleNamespace

import httpx

import api
from phase1_naive_rag import Chunk
from phase5_grounded_citations import CitationSpan, VerifiedAnswer, VerifiedClaimResult


class _StubIndex:
    def search(self, question: str, k: int = 4):
        return [
            (
                Chunk(
                    chunk_id=24,
                    text="[Corvane Systems, Inc. (CRVN)] Net income 2023: 41,238",
                    pages=[3],
                    start_char=0,
                    doc_id="corvane_systems_CRVN_10k",
                ),
                0.99,
            )
        ]


class _StubCache:
    def __init__(self):
        self.backend_label = "stub://memory"
        self.stored = {}

    def embed_query(self, q: str):
        return [1.0, 0.0]

    def lookup(self, q: str, query_vec=None):
        if "2023 net income" in q.lower() and self.stored:
            return SimpleNamespace(
                similarity=0.96,
                matched_query=next(iter(self.stored)),
                answer=next(iter(self.stored.values())),
            )
        return None

    def store(self, q: str, chunks, answer: str, query_vec=None):
        self.stored[q] = answer

    def clear(self) -> int:
        n = len(self.stored)
        self.stored.clear()
        return n


class _StubVerifier:
    def verify(self, raw, retrieved):
        claim = VerifiedClaimResult(
            sentence="Corvane's 2023 net income was 41,238.",
            citations=[CitationSpan(chunk_id=24, page_number=3)],
            status="SUPPORTED",
            entailment_prob=0.98,
            contradiction_prob=0.01,
            neutral_prob=0.01,
            reason="NLI entailed (0.98)",
        )
        return VerifiedAnswer(
            answered=True,
            verified_text="Corvane's 2023 net income was 41,238. [chunk 24, p.3]",
            claims=[claim],
            rejected_claims=[],
            faithfulness_score=1.0,
            all_supported=True,
            raw_response=raw,
        )


def _setup_state(monkeypatch):
    api.state.clear()
    api.state.update(
        index=_StubIndex(),
        num_chunks=224,
        cache=_StubCache(),
        verifier=_StubVerifier(),
        llm=SimpleNamespace(model="stub-llm"),
        startup_ms=10.0,
    )
    monkeypatch.setattr(api, "generate_structured_answer", lambda llm, q, r: (SimpleNamespace(), 12.0, None))


def test_health_query_cache_hit_and_clear(monkeypatch):
    _setup_state(monkeypatch)

    async def _run():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"
            assert h.json()["chunks_indexed"] == 224

            bad = await client.post("/query", json={"question": "hi"})
            assert bad.status_code == 422

            miss = await client.post("/query", json={"question": "What was Corvane's 2023 net income?"})
            assert miss.status_code == 200
            body1 = miss.json()
            assert body1["answered"] is True
            assert body1["cache"]["hit"] is False
            assert body1["faithfulness"] == 1.0
            assert body1["claims"][0]["citations"][0] == {"chunk_id": 24, "page_number": 3}

            hit = await client.post("/query", json={"question": "Tell me Corvane 2023 net income"})
            assert hit.status_code == 200
            body2 = hit.json()
            assert body2["cache"]["hit"] is True
            assert body2["cache"]["similarity"] == 0.96

            cleared = await client.delete("/cache")
            assert cleared.status_code == 200
            assert cleared.json() == {"cleared": 1}

    asyncio.run(_run())
