"""Create normalized sentence embeddings through Jina AI's hosted API."""

from __future__ import annotations

import logging
import math
import time
from numbers import Real
from typing import Any, Sequence

import httpx
from langchain_core.documents import Document

from config import RetrievalConfig

logger = logging.getLogger(__name__)
_EMBEDDING_DIMENSION = 384
_BATCH_SIZE = 32


class JinaDocumentEmbedder:
    """Create vectors for document chunks during local indexing."""

    def __init__(self, config: RetrievalConfig) -> None:
        if not config.jina_api_key:
            raise ValueError("JINA_API_KEY is required for hosted embeddings.")

        self.config = config
        self.endpoint = "https://api.jina.ai/v1/embeddings"
        self.headers = {"Authorization": f"Bearer {config.jina_api_key}"}

    def _request_embeddings(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        body = {
            "model": self.config.embedding_model,
            "input": list(texts),
            "dimensions": _EMBEDDING_DIMENSION,
            "task": "retrieval.passage",
        }
        # Retry temporary API failures before giving up on this batch.
        for attempt in range(3):
            try:
                response = httpx.post(
                    self.endpoint,
                    headers=self.headers,
                    json=body,
                    timeout=30.0,
                )
                if response.status_code == 503 and attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                response.raise_for_status()
                result = self._parse_embedding_output(response.json())
                if len(result) != len(texts):
                    raise ValueError(
                        "Jina AI returned a different number of embeddings "
                        "than inputs."
                    )
                return result
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
                if attempt < 2:
                    logger.warning(
                        "Jina AI embedding API attempt %d failed (%s); retrying.",
                        attempt + 1,
                        type(error).__name__,
                    )
                    time.sleep(2 ** attempt)
                else:
                    logger.exception("Jina AI embedding request failed.")
                    raise RuntimeError(
                        "Jina AI embedding request failed after retries."
                    ) from error
        raise RuntimeError("Jina AI embedding request failed.")

    @staticmethod
    def _parse_embedding_output(payload: Any) -> list[list[float]]:
        """Parse Jina's OpenAI-compatible embeddings response."""
        if isinstance(payload, dict) and "data" in payload:
            data = payload["data"]
            if not isinstance(data, list):
                raise ValueError("Jina AI returned an invalid data field.")
            try:
                data = sorted(data, key=lambda item: int(item["index"]))
                payload = [item["embedding"] for item in data]
            except (KeyError, TypeError):
                payload = [item["embedding"] for item in data]

        if not isinstance(payload, list) or not payload:
            raise ValueError("Jina AI returned an empty embedding result.")
        if isinstance(payload[0], Real):
            payload = [payload]
        if not all(
            isinstance(vector, list)
            and vector
            and all(isinstance(value, Real) for value in vector)
            for vector in payload
        ):
            raise ValueError("Jina AI returned an unsupported embedding shape.")
        dimensions = len(payload[0])
        if any(len(vector) != dimensions for vector in payload):
            raise ValueError("Jina AI returned inconsistent embedding sizes.")
        return [[float(value) for value in vector] for vector in payload]

    def embed_documents(self, documents: Sequence[Document]) -> list[list[float]]:
        """Embed document passages with Jina's retrieval passage task."""
        texts = [document.page_content for document in documents]
        if not texts:
            return []
        vectors: list[list[float]] = []
        # Send chunks in small groups to stay within the embedding API limits.
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            embeddings = self._request_embeddings(batch)
            vectors.extend(self._normalize_vectors(embeddings))
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} vectors but received {len(vectors)}."
            )
        return vectors

    @staticmethod
    def _normalize_vectors(vectors: list[list[float]]) -> list[list[float]]:
        normalized: list[list[float]] = []
        for vector in vectors:
            if len(vector) != _EMBEDDING_DIMENSION:
                raise ValueError(
                    "Jina AI returned an unexpected embedding dimension "
                    f"({len(vector)}; expected {_EMBEDDING_DIMENSION})."
                )
            norm = math.sqrt(sum(value * value for value in vector))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Jina AI returned an invalid embedding.")
            # Unit-length vectors work consistently with cosine similarity.
            normalized.append([value / norm for value in vector])
        return normalized
