"""FastAPI endpoint tests with a stubbed pipeline (no models loaded)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from llama_index.core.schema import NodeWithScore

import api
from phase5_grounded_citations import Citation, ClaimVerdict, PipelineResult
from rag_core import make_node, stable_uuid

ROW = make_node("Net income | Years ended Dec 31, 2023: 41,238", chunk_id="corvane:p3:table:01:row:12",
                document_id="corvane_systems_CRVN_10k", source_filename="c.pdf", document_version="v",
                page_numbers=[3], page_spans=[[3, 0, 45]], content_type="table_row", chunk_index=12,
                visible={"document": "Corvane Systems, Inc. (CRVN)"}, parent_id="corvane:p3:table:01")
ROW_OTHER = make_node("Revenue | Years ended Dec 31, 2023: 200,000", chunk_id="nimbus:p3:table:01:row:01",
                      document_id="nimbus_dynamics_NMBD_10k", source_filename="n.pdf", document_version="v",
                      page_numbers=[3], page_spans=[[3, 0, 42]], content_type="table_row", chunk_index=1,
                      visible={"document": "Nimbus Dynamics, Inc. (NMBD)"}, parent_id="nimbus:p3:table:01")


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
        by_id = {
            stable_uuid("corvane:p3:table:01:row:12"): ROW,
            stable_uuid("nimbus:p3:table:01:row:01"): ROW_OTHER,
        }
        docstore = SimpleNamespace(get_node=lambda nid, raise_error=False: by_id.get(nid))
        self.index = SimpleNamespace(corpus=SimpleNamespace(nodes=[ROW, ROW_OTHER], version="corpus-v1",
                                                            docstore=docstore,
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
            assert h["status"] == "ok" and h["chunks_indexed"] == 2
            assert h["documents"] == ["corvane_systems_CRVN_10k", "nimbus_dynamics_NMBD_10k"]
            assert h["corpus_version"] == "corpus-v1"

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


def test_auth_policy_and_document_authorization_rules(monkeypatch):
    tokens = {
        "analyst-secret": {"documents": ["corvane_systems_CRVN_10k"], "can_clear_cache": False, "subject": "analyst"},
        "empty-secret": {"documents": ["nonexistent_doc"], "can_clear_cache": False},
        "admin-secret": {"documents": "*", "can_clear_cache": True, "subject": "admin"},
    }
    monkeypatch.setenv("LARP_API_TOKENS", json.dumps(tokens))
    monkeypatch.setenv("LARP_AUTH_ENABLED", "auto")

    enabled, policy = api.load_auth_policy()
    assert enabled is True and set(policy) == set(tokens)

    with pytest.raises(HTTPException) as unauth:
        api.require_principal(authorization=None, x_api_key=None)
    assert unauth.value.status_code == 401

    analyst = api.require_principal(authorization="Bearer analyst-secret", x_api_key=None)
    admin = api.require_principal(authorization=None, x_api_key="admin-secret")
    empty = api.require_principal(authorization="Bearer empty-secret", x_api_key=None)
    corpus_docs = {"corvane_systems_CRVN_10k", "nimbus_dynamics_NMBD_10k"}

    # Omitted filter narrows to caller's authorized documents, never searching the whole corpus.
    assert api._authorize_query_documents(None, corpus_docs, analyst) == ["corvane_systems_CRVN_10k"]
    # Requesting a forbidden or unknown document returns 403 (prevents probing unauthorized doc IDs).
    for bad_req in (["nimbus_dynamics_NMBD_10k"], ["unknown_doc"]):
        with pytest.raises(HTTPException) as exc:
            api._authorize_query_documents(bad_req, corpus_docs, analyst)
        assert exc.value.status_code == 403
    # Empty intersection must fail closed with 403 rather than passing [] -> None.
    with pytest.raises(HTTPException) as exc:
        api._authorize_query_documents(None, corpus_docs, empty)
    assert exc.value.status_code == 403
    # Admin keeps wildcard access and can still trigger 422 on typos.
    assert api._authorize_query_documents(None, corpus_docs, admin) is None
    with pytest.raises(HTTPException) as exc:
        api._authorize_query_documents(["unknown_doc"], corpus_docs, admin)
    assert exc.value.status_code == 422


def test_production_without_tokens_fails_closed(monkeypatch):
    monkeypatch.delenv("LARP_API_TOKENS", raising=False)
    monkeypatch.setenv("LARP_AUTH_ENABLED", "auto")
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(HTTPException) as exc:
        api.require_principal(authorization="Bearer anything", x_api_key=None)
    assert exc.value.status_code == 503


def test_endpoints_enforce_token_and_document_permissions(monkeypatch):
    monkeypatch.setenv("LARP_API_TOKENS", json.dumps({
        "analyst-secret": {"documents": ["corvane_systems_CRVN_10k"], "can_clear_cache": False},
        "admin-secret": {"documents": "*", "can_clear_cache": True},
    }))
    monkeypatch.setenv("LARP_AUTH_ENABLED", "true")
    pipe = _StubPipeline()
    api.state.clear()
    api.state.update(pipeline=pipe, startup_ms=10.0)

    # Direct endpoint invocation tests authorization without requiring an async transport.
    assert api.health(principal=None) == {"status": "ok", "auth_enabled": True}
    analyst = api.require_principal(authorization="Bearer analyst-secret", x_api_key=None)
    admin = api.require_principal(authorization="Bearer admin-secret", x_api_key=None)

    assert api.health(principal=analyst)["documents"] == ["corvane_systems_CRVN_10k"]
    assert api.health(principal=admin)["documents"] == ["corvane_systems_CRVN_10k", "nimbus_dynamics_NMBD_10k"]

    resp = api.query(api.QueryRequest(question="What was net income?"), principal=analyst)
    assert resp.answered is True and pipe.calls[-1][1] == ["corvane_systems_CRVN_10k"]

    with pytest.raises(HTTPException) as exc:
        api.query(api.QueryRequest(question="Revenue?", document_ids=["nimbus_dynamics_NMBD_10k"]), principal=analyst)
    assert exc.value.status_code == 403

    assert api.get_chunk("corvane:p3:table:01:row:12", principal=analyst)["chunk_id"] == "corvane:p3:table:01:row:12"
    with pytest.raises(HTTPException) as exc:
        api.get_chunk("nimbus:p3:table:01:row:01", principal=analyst)
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc:
        api.clear_cache(principal=analyst)
    assert exc.value.status_code == 403
    assert api.clear_cache(principal=admin) == {"cleared": 0}


def test_http_endpoints_enforce_auth(monkeypatch):
    monkeypatch.setenv("LARP_API_TOKENS", json.dumps({
        "analyst-secret": {"documents": ["corvane_systems_CRVN_10k"], "can_clear_cache": False},
        "admin-secret": {"documents": "*", "can_clear_cache": True},
    }))
    monkeypatch.setenv("LARP_AUTH_ENABLED", "true")
    pipe = _StubPipeline()

    async def run():
        async with _client(pipe) as client:
            assert (await client.get("/health")).json() == {"status": "ok", "auth_enabled": True}
            assert (await client.post("/query", json={"question": "Net income 2023?"})).status_code == 401
            headers = {"Authorization": "Bearer analyst-secret"}
            ok = await client.post("/query", json={"question": "Net income 2023?"}, headers=headers)
            assert ok.status_code == 200 and pipe.calls[-1][1] == ["corvane_systems_CRVN_10k"]
            assert (await client.post("/query", json={"question": "Net income 2023?",
                                                      "document_ids": ["nimbus_dynamics_NMBD_10k"]},
                                     headers=headers)).status_code == 403
            assert (await client.get("/chunks/nimbus:p3:table:01:row:01", headers=headers)).status_code == 403
            assert (await client.delete("/cache", headers=headers)).status_code == 403
            assert (await client.delete("/cache", headers={"X-API-Key": "admin-secret"})).status_code == 200

    asyncio.run(run())
