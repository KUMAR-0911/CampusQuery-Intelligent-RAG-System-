"""Create normalized sentence embeddings through Hugging Face's hosted API."""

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


class HuggingFaceInferenceEmbedder:
    """Use a hosted embedding model without bundling model weights locally."""

    def __init__(self, config: RetrievalConfig) -> None:
        if not config.hf_api_key:
            raise ValueError("HF_API_KEY is required for hosted embeddings.")

        self.config = config
        self.endpoint = "https://router.huggingface.co/v1/embeddings"
        self.headers = {"Authorization": f"Bearer {config.hf_api_key}"}

    def preload(self) -> None:
        """Make a small request so credentials and the model endpoint are checked."""
        self.embed_texts(["ping"])

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one normalized, 384-dimensional vector for each input text."""
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty text.")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            payload = self._request_embeddings(batch)
            for vector in payload:
                if len(vector) != _EMBEDDING_DIMENSION:
                    raise ValueError(
                        "Hugging Face returned an unexpected embedding dimension "
                        f"({len(vector)}; expected {_EMBEDDING_DIMENSION})."
                    )
                norm = math.sqrt(sum(value * value for value in vector))
                if not math.isfinite(norm) or norm == 0:
                    raise ValueError("Hugging Face returned an invalid embedding.")
                vectors.append([value / norm for value in vector])

        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} vectors but received {len(vectors)}."
            )
        return vectors

    def _request_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        body = {"model": self.config.embedding_model, "input": list(texts)}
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
                        "Hugging Face returned a different number of embeddings "
                        "than inputs."
                    )
                return result
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
                if attempt < 2:
                    logger.warning(
                        "Embedding API attempt %d failed (%s); retrying.",
                        attempt + 1,
                        type(error).__name__,
                    )
                    time.sleep(2 ** attempt)
                else:
                    logger.exception("Hugging Face embedding request failed.")
                    raise RuntimeError(
                        "Hugging Face embedding request failed after retries."
                    ) from error
        raise RuntimeError("Hugging Face embedding request failed.")

    @staticmethod
    def _parse_embedding_output(payload: Any) -> list[list[float]]:
        """Parse OpenAI-compatible embeddings and HF array response shapes."""
        if isinstance(payload, dict) and "data" in payload:
            data = payload["data"]
            if not isinstance(data, list):
                raise ValueError("Hugging Face returned an invalid data field.")
            try:
                data = sorted(data, key=lambda item: int(item["index"]))
                payload = [item["embedding"] for item in data]
            except (KeyError, TypeError):
                payload = [item["embedding"] for item in data]

        if not isinstance(payload, list) or not payload:
            raise ValueError("Hugging Face returned an empty embedding result.")
        if isinstance(payload[0], Real):
            payload = [payload]
        if not all(
            isinstance(vector, list)
            and vector
            and all(isinstance(value, Real) for value in vector)
            for vector in payload
        ):
            raise ValueError("Hugging Face returned an unsupported embedding shape.")
        dimensions = len(payload[0])
        if any(len(vector) != dimensions for vector in payload):
            raise ValueError("Hugging Face returned inconsistent embedding sizes.")
        return [[float(value) for value in vector] for vector in payload]

    def embed_documents(self, documents: Sequence[Document]) -> list[list[float]]:
        """Embed LangChain documents using the same hosted model as queries."""
        return self.embed_texts([document.page_content for document in documents])
