"""Shared fixtures.

Test tiers (see pytest.ini):
  unit         default; controlled inputs and mocks; no network, no large models
  integration  real local models (BGE, bge-reranker, DeBERTa NLI) and in-memory Qdrant;
               needs the HuggingFace cache (models are downloaded once)
  external     real Redis server and/or a real LLM API; skipped unless configured
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent / "fixtures"))

# Models are already cached locally; never hit the network during tests.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# Tests must never talk to a developer's Redis unless the external tier asks for it.
os.environ.setdefault("CACHE_BACKEND", "fakeredis")

import make_financial_pdf  # noqa: E402


@pytest.fixture(scope="session")
def financial_pdf(tmp_path_factory) -> Path:
    return make_financial_pdf.build(tmp_path_factory.mktemp("pdf") / "acme_analytics_ACME_10k.pdf")


def topic_embedder(topics: dict[str, list[float]], default: list[float] | None = None):
    """Fake sentence embedder: a sentence gets the vector of the first topic keyword it contains."""
    def embed(texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            vec = next((v for k, v in topics.items() if k in t.lower()), default)
            out.append(list(vec) if vec is not None else [1.0, 0.0, 0.0])
        return out
    return embed


@pytest.fixture(scope="session")
def parsed_fixture(financial_pdf):
    """The fixture PDF through the real parser, with a fake (deterministic) sentence embedder."""
    from llama_index.core.storage.docstore import SimpleDocumentStore

    from phase2_structured_rag import ParentNodeStore, StructureAwareNodeParser, extract_document
    doc = extract_document(financial_pdf)
    nodes = StructureAwareNodeParser(topic_embedder({}))([doc])
    store = ParentNodeStore(SimpleDocumentStore())
    retrievable = store(nodes)
    return {"document": doc, "all": nodes, "retrievable": retrievable, "docstore": store.docstore}
