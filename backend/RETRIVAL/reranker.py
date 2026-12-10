"""Hugging Face Inference API client for BGE reranking."""

from __future__ import annotations

import logging
import math
import time
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)


class HuggingFaceReranker:
    """Score query/chunk pairs with the HF Inference text-classification task."""

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key.strip():
            raise ValueError("HF_API_KEY is required for the reranker.")
        if timeout <= 0:
            raise ValueError("Reranker timeout must be positive.")
        if max_retries < 0:
            raise ValueError("Reranker retries cannot be negative.")

        self.timeout = timeout
        self.max_retries = max_retries
        self.endpoint = (
            "https://router.huggingface.co/hf-inference/models/"
            f"{quote(model, safe='/')}"
        )
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return all chunks ordered by their HF relevance scores."""
        if not chunks:
            return []

        payload = {
            "inputs": [
                {
                    "text": query,
                    "text_pair": str(chunk.get("text", "")),
                }
                for chunk in chunks
            ],
            "parameters": {
                "function_to_apply": "none",
                "top_k": 1,
            },
        }

        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.post(
                    self.endpoint,
                    headers=self._headers,
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                scores = self._extract_scores(
                    response.json(),
                    expected_count=len(chunks),
                )
                ranked = [
                    {**chunk, "reranker_score": score}
                    for chunk, score in zip(chunks, scores)
                ]
                return sorted(
                    ranked,
                    key=lambda chunk: float(chunk["reranker_score"]),
                    reverse=True,
                )
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
                if attempt < self.max_retries:
                    logger.warning(
                        "HF reranker attempt %d/%d failed (%s); retrying.",
                        attempt + 1,
                        self.max_retries + 1,
                        type(error).__name__,
                    )
                    time.sleep(min(2 ** attempt, 4))
                else:
                    logger.warning(
                        "HF reranker failed after %d attempts (%s); "
                        "using hybrid ranking.",
                        self.max_retries + 1,
                        type(error).__name__,
                    )

        return [
            {**chunk, "reranker_score": None}
            for chunk in sorted(
                chunks,
                key=lambda item: float(item.get("hybrid_score", 0.0)),
                reverse=True,
            )
        ]

    @staticmethod
    def _extract_scores(payload: Any, expected_count: int) -> list[float]:
        """Validate and extract one reranker score per input pair."""
        if not isinstance(payload, list) or len(payload) != expected_count:
            raise ValueError("HF reranker returned an unexpected result shape.")

        scores: list[float] = []
        for item in payload:
            if isinstance(item, list):
                if not item:
                    raise ValueError("HF reranker returned an empty score list.")
                item = max(item, key=lambda value: float(value["score"]))
            if not isinstance(item, dict) or "score" not in item:
                raise ValueError("HF reranker result is missing its score.")

            score = float(item["score"])
            if not math.isfinite(score):
                raise ValueError("HF reranker returned a non-finite score.")
            scores.append(score)
        return scores