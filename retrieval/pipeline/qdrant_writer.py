"""Embed document chunks and write vectors to the Qdrant search index."""

from __future__ import annotations

from typing import Any, Sequence
from uuid import NAMESPACE_URL, uuid5

from config import RetrievalConfig
from langchain_core.documents import Document
from pipeline.embedding import CloudflareDocumentEmbedder


class QdrantIndexWriter:
    """Index prepared chunks in Qdrant; query search lives in the backend."""

    def __init__(
        self,
        config: RetrievalConfig,
        embedder: CloudflareDocumentEmbedder | None = None,
        client: Any | None = None,
    ) -> None:
        if not config.qdrant_url or not config.qdrant_api_key:
            raise ValueError("QDRANT_URL and QDRANT_API_KEY are required.")
        self.config = config
        self.embedder = embedder or CloudflareDocumentEmbedder(config)
        self.client = client or self._create_client(config)

    @staticmethod
    def _create_client(config: RetrievalConfig) -> Any:
        from qdrant_client import QdrantClient

        return QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)

    def upsert(self, documents: Sequence[Document]) -> None:
        if not documents:
            return

        print(f"[qdrant] Preparing {len(documents)} chunk(s) for indexing.")
        # Gather source, page, split, and heading metadata before embedding.
        chunk_metadata = []
        for document in documents:
            metadata = dict(document.metadata)
            heading = self._find_heading(document.page_content)
            if heading:
                metadata["heading"] = heading
            chunk_metadata.append(metadata)

        # Turn each chunk's text into the vector Qdrant will search.
        vectors = self.embedder.embed_documents(documents)
        if len(vectors) != len(documents) or not vectors or not vectors[0]:
            raise RuntimeError("Embedding service returned an invalid vector set.")
        vector_size = len(vectors[0])
        if any(len(vector) != vector_size for vector in vectors):
            raise RuntimeError("Embedding service returned inconsistent vectors.")

        collection = self.config.qdrant_collection
        self._ensure_collection(collection, vector_size)

        from qdrant_client.http import models

        points = []
        for document, vector, metadata in zip(documents, vectors, chunk_metadata):
            # Keep the same Qdrant ID when the same source chunk is indexed again.
            identity = (
                f"{metadata.get('source', '')}:"
                f"{metadata.get('page_number', '')}:"
                f"{metadata.get('split_index', '')}:"
                f"{document.page_content}"
            )
            point_id = str(uuid5(NAMESPACE_URL, identity))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    # Store text and source details beside the searchable vector.
                    payload={
                        "text": document.page_content,
                        "metadata": metadata,
                        "source_file": str(metadata.get("source_file", "")),
                    },
                )
            )
        print(f"[qdrant] Writing {len(points)} vector point(s) to '{collection}'.")
        self.client.upsert(collection_name=collection, points=points, wait=True)
        print(f"[qdrant] Stored {len(points)} vector point(s).")

    @staticmethod
    def _find_heading(text: str) -> str:
        """Return the last Markdown heading in a chunk, if it has one."""
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("#"):
                heading = line.lstrip("#").strip()
                if heading:
                    return heading
        return ""

    def _ensure_collection(self, collection: str, vector_size: int) -> None:
        from qdrant_client.http import models

        # Create the collection the first time documents are indexed.
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        collection_info = self.client.get_collection(collection)
        payload_schema = getattr(collection_info, "payload_schema", {}) or {}
        # Full-text index lets the backend match exact words in chunk text.
        if "text" not in payload_schema:
            self.client.create_payload_index(
                collection_name=collection,
                field_name="text",
                field_schema=models.TextIndexParams(
                    type="text",
                    tokenizer=models.TokenizerType.WORD,
                    lowercase=True,
                ),
                wait=True,
            )
