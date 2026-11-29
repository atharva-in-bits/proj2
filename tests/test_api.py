"""FastAPI endpoint tests with a stubbed pipeline (no models loaded)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
from llama_index.core.schema import NodeWithScore

import api
from phase5_grounded_citations import Citation, ClaimVerdict, PipelineResult
from rag_core import make_node, stable_uuid

ROW = make_node("Net income | Years ended Dec 31, 2023: 41,238", chunk_id="corvane:p3:table:01:row:12",
                document_id="corvane_systems_CRVN_10k", source_filename="c.pdf", document_version="v",
                page_numbers=[3], page_spans=[[3, 0, 45]], content_type="table_row", chunk_index=12,
                visible={"document": "Corvane Systems, Inc. (CRVN)"}, parent_id="corvane:p3:table:01")


class _StubCache:
    backend_label, errors = "stub://memory", 0

    def __init__(self):
        self.entries = 0

    def clear(self):
        n, self.entries = self.entries, 0
        return n


class _StubPipeline:
    def __init__(self):
        self.cache, self.llm = _StubCache(), SimpleNamespace(model="stub-llm")
        docstore = SimpleNamespace(get_node=lambda nid, raise_error=False: ROW if nid == stable_uuid(
            "corvane:p3:table:01:row:12") else None)
        self.index = SimpleNamespace(corpus=SimpleNamespace(nodes=[ROW], version="corpus-v1", docstore=docstore,
                                                            parent_of=lambda n: SimpleNamespace(text="### T\n| a |")))
        self.next_status, self.calls = "verified", []

    def answer(self, question, document_ids=None, use_cache=True):
        self.calls.append((question, document_ids, use_cache))
        claim = ClaimVerdict("Corvane's 2023 net income was 41,238.", [Citation(
            chunk_id="corvane:p3:table:01:row:12", page_number=3, evidence_quote="Years ended Dec 31, 2023: 41,238")],
            "SUPPORTED", "NLI entailment 0.98", entailment=0.98)
        hit = use_cache and len(self.calls) > 1
        if self.next_status == "generation_failed":
            return PipelineResult(question, "generation_failed", None, [], [], [], error="boom",
                                  error_kind=self.next_kind)
        return PipelineResult(question, "verified", "Corvane's 2023 net income was 41,238. [1]", [claim],
                              [{"ref": 1, "chunk_id": "corvane:p3:table:01:row:12", "page_number": 3,
                                "evidence_quote": "Years ended Dec 31, 2023: 41,238"}],
                              [NodeWithScore(node=ROW, score=0.99)], cache_hit=hit,
                              cache_similarity=0.96 if hit else None, timings_ms={"total": 12.3})


def _client(pipe):
    api.state.clear()
    api.state.update(pipeline=pipe, startup_ms=10.0)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test")


def test_health_query_cache_hit_chunk_and_clear():
    pipe = _StubPipeline()

    async def run():
        async with _client(pipe) as client:
            h = (await client.get("/health")).json()
            assert h["status"] == "ok" and h["chunks_indexed"] == 1
            assert h["documents"] == ["corvane_systems_CRVN_10k"] and h["corpus_version"] == "corpus-v1"

            assert (await client.post("/query", json={"question": "hi"})).status_code == 422

            body = (await client.post("/query", json={"question": "What was Corvane's 2023 net income?"})).json()
            assert body["answered"] is True and body["verification_status"] == "verified"
            assert body["insufficient_evidence"] is False and body["faithfulness"] == 1.0
            assert body["cache"]["hit"] is False
            assert body["claims"][0]["citations"][0] == {"chunk_id": "corvane:p3:table:01:row:12", "page_number": 3,
                                                         "evidence_quote": "Years ended Dec 31, 2023: 41,238"}
            assert body["references"][0]["ref"] == 1
            assert body["sources"][0]["parent_id"] == "corvane:p3:table:01"

            hit = (await client.post("/query", json={"question": "Tell me Corvane 2023 net income"})).json()
            assert hit["cache"]["hit"] is True and hit["cache"]["similarity"] == 0.96

            chunk = await client.get("/chunks/corvane:p3:table:01:row:12")
            assert chunk.status_code == 200 and chunk.json()["parent_markdown"].startswith("### T")
            assert (await client.get("/chunks/nope")).status_code == 404

            assert (await client.delete("/cache")).json() == {"cleared": 0}

    asyncio.run(run())


def test_document_filter_is_validated_and_forwarded():
    pipe = _StubPipeline()

    async def run():
        async with _client(pipe) as client:
            bad = await client.post("/query", json={"question": "Net income 2023?", "document_ids": ["nope"]})
            assert bad.status_code == 422
            ok = await client.post("/query", json={"question": "Net income 2023?",
                                                   "document_ids": ["corvane_systems_CRVN_10k"], "use_cache": False})
            assert ok.status_code == 200
            assert pipe.calls[-1] == ("Net income 2023?", ["corvane_systems_CRVN_10k"], False)

    asyncio.run(run())


def test_generation_failures_map_to_http_errors():
    pipe = _StubPipeline()
    pipe.next_status = "generation_failed"

    async def run():
        async with _client(pipe) as client:
            pipe.next_kind = "unavailable"
            assert (await client.post("/query", json={"question": "Net income 2023?"})).status_code == 503
            pipe.next_kind = "invalid_output"
            assert (await client.post("/query", json={"question": "Net income 2023?"})).status_code == 502

    asyncio.run(run())


def test_openapi_schema_is_served():
    async def run():
        async with _client(_StubPipeline()) as client:
            schema = (await client.get("/openapi.json")).json()
            assert {"/health", "/query", "/cache", "/chunks/{chunk_id}"} <= set(schema["paths"])

    asyncio.run(run())
