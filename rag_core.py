"""
Shared building blocks for every phase: configuration, the LlamaIndex node schema,
the BGE embedding model, and the Qdrant dense index.

What LlamaIndex manages here:
  * `TextNode` / `Document` are the unit of data from ingestion to the API response.
  * Node metadata decides what the embedder and the LLM see (`excluded_*_metadata_keys`),
    so `node.text` stays the raw source text that citations are checked against.
  * `IngestionPipeline` runs the transformations (parsing, embedding) and writes to
    `QdrantVectorStore`; `VectorStoreIndex.as_retriever` performs the dense search.

What stays custom: chunking rules, BM25, RRF, reranking, caching and verification.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from functools import lru_cache
from typing import Any, Iterable, Sequence

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import BaseNode, MetadataMode, NodeWithScore, TextNode, TransformComponent
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
EMBED_MAX_TOKENS = 512           # BERT position limit, including [CLS] and [SEP]
# Official BGE v1.5 query instruction. LlamaIndex's built-in default for this model
# says "question" instead of "sentence", so we pass ours explicitly to match the
# model card and the Phase 1 baseline. Passages get no instruction.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

COLLECTION = os.getenv("QDRANT_COLLECTION", "larp_nodes")

# --------------------------------------------------------------------------- #
# Node metadata schema
# --------------------------------------------------------------------------- #
# Visible keys: rendered into the text the embedder, BM25, reranker and LLM see.
VISIBLE_KEYS = ("document", "section", "table", "units")
# Bookkeeping keys: stored in Qdrant, never embedded or shown to the LLM.
HIDDEN_KEYS = (
    "chunk_id", "document_id", "source_filename", "document_version", "page_number",
    "page_numbers", "page_spans", "section_path", "content_type", "parent_id", "table_id",
    "chunk_index", "bounding_box", "row_label", "row_cells", "columns",
)
PAGE_NUMBERING = "1-based"       # every page number in this project is 1-based


def stable_uuid(chunk_id: str) -> str:
    """Qdrant point ids must be UUIDs or ints; derive one deterministically from the readable id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"larp:{chunk_id}"))


def file_version(path) -> str:
    """Content hash of a source file: changes whenever the document changes."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def make_node(
    text: str,
    *,
    chunk_id: str,
    document_id: str,
    source_filename: str,
    document_version: str,
    page_numbers: list[int],
    page_spans: list[list[int]],
    content_type: str,
    chunk_index: int,
    visible: dict[str, str] | None = None,
    section_path: list[str] | None = None,
    parent_id: str | None = None,
    table_id: str | None = None,
    bounding_box: list[float] | None = None,
    extra: dict[str, Any] | None = None,
) -> TextNode:
    """Build a TextNode with the project's metadata schema.

    `page_spans` is a list of `[page_number, start, end]` character ranges inside `text`,
    so a citation to page N can be checked against the exact part of the chunk on page N.
    """
    visible = {k: v for k, v in (visible or {}).items() if v}
    metadata: dict[str, Any] = {
        **visible,
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source_filename": source_filename,
        "document_version": document_version,
        "page_number": page_numbers[0],
        "page_numbers": page_numbers,
        "page_spans": page_spans,
        "section_path": section_path or [],
        "content_type": content_type,
        "parent_id": parent_id,
        "table_id": table_id,
        "chunk_index": chunk_index,
        "bounding_box": bounding_box,
        **(extra or {}),
    }
    hidden = [k for k in metadata if k not in VISIBLE_KEYS]
    return TextNode(
        id_=stable_uuid(chunk_id),
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=hidden,
        excluded_llm_metadata_keys=hidden,
        metadata_template="{key}: {value}",
    )


# Small accessors so callers never index metadata dicts by hand.
def chunk_id(node: BaseNode) -> str:
    return node.metadata["chunk_id"]


def node_pages(node: BaseNode) -> list[int]:
    return list(node.metadata.get("page_numbers") or [node.metadata["page_number"]])


def doc_id(node: BaseNode) -> str:
    return node.metadata["document_id"]


def embed_text(node: BaseNode) -> str:
    """Exactly what the embedder sees: visible metadata header + raw text."""
    return node.get_content(metadata_mode=MetadataMode.EMBED)


def llm_text(node: BaseNode) -> str:
    return node.get_content(metadata_mode=MetadataMode.LLM)


# --------------------------------------------------------------------------- #
# Models are loaded once per process and shared (they are large and read-only).
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_embed_model() -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(
        model_name=EMBED_MODEL,
        query_instruction=BGE_QUERY_PREFIX,
        text_instruction="",
        normalize=True,              # unit vectors, so dot product == cosine similarity
        embed_batch_size=32,
        show_progress_bar=False,
    )


@lru_cache(maxsize=1)
def load_tokenizer():
    """The embedding model's own WordPiece tokenizer, used to enforce chunk token limits."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(EMBED_MODEL)


def count_tokens(text: str) -> int:
    """Tokens excluding special tokens ([CLS]/[SEP] are budgeted separately)."""
    return len(load_tokenizer().encode(text, add_special_tokens=False))


def make_qdrant_client() -> QdrantClient:
    """QDRANT_URL -> server; QDRANT_PATH -> embedded on-disk; otherwise QDRANT_LOCATION (default in-memory)."""
    if url := os.getenv("QDRANT_URL"):
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None)
    if path := os.getenv("QDRANT_PATH"):
        return QdrantClient(path=path)
    return QdrantClient(location=os.getenv("QDRANT_LOCATION", ":memory:"))


def document_filter(document_ids: Iterable[str] | None) -> MetadataFilters | None:
    """LlamaIndex filter restricting dense search to the given documents."""
    ids = sorted(set(document_ids or []))
    if not ids:
        return None
    return MetadataFilters(filters=[MetadataFilter(key="document_id", value=ids, operator=FilterOperator.IN)])


class DenseIndex:
    """Qdrant-backed dense index driven through LlamaIndex.

    `build()` runs an `IngestionPipeline`: optional parsing transformations, then the
    embedding model, then the Qdrant vector store. It returns the nodes it stored so
    other indexes (BM25) can be built over exactly the same corpus.
    """

    def __init__(self, embed_model: HuggingFaceEmbedding | None = None,
                 client: QdrantClient | None = None, collection: str = COLLECTION) -> None:
        self.embed_model = embed_model or load_embed_model()
        self.client = client or make_qdrant_client()
        self.collection = collection
        self.vector_store: QdrantVectorStore | None = None
        self._index: VectorStoreIndex | None = None

    def _connect(self) -> None:
        self.vector_store = QdrantVectorStore(collection_name=self.collection, client=self.client)
        self._index = VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self.embed_model)

    def build(self, *, nodes: Sequence[BaseNode] | None = None, documents=None,
              transformations: Sequence[TransformComponent] = ()) -> list[BaseNode]:
        """(Re)create the collection and ingest. Returns the stored nodes."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self._connect()
        pipeline = IngestionPipeline(
            transformations=[*transformations, self.embed_model],
            vector_store=self.vector_store,
            disable_cache=True,
        )
        stored = pipeline.run(documents=documents, nodes=nodes)
        return list(stored)

    def attach(self) -> None:
        """Use an existing, already-populated collection (persistent Qdrant)."""
        self._connect()

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def retriever(self, k: int, document_ids: Iterable[str] | None = None):
        """LlamaIndex VectorIndexRetriever for one request (cheap to create)."""
        return self._index.as_retriever(similarity_top_k=k, filters=document_filter(document_ids))

    def search(self, question, k: int, document_ids: Iterable[str] | None = None) -> list[NodeWithScore]:
        """Cosine top-k (scores are cosine similarities, not comparable with BM25 scores)."""
        return self.retriever(k, document_ids).retrieve(question)
