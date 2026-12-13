"""Retrieve document chunks with dense and full-text search fused by RRF."""

from __future__ import annotations

import math
import re
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any

from agent_config import SearchConfig

_RRF_K = 60
_MAX_LEXICAL_CANDIDATES = 1000
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class HybridSearch:
    def __init__(self, config: SearchConfig, client: Any | None = None) -> None:
        if not config.qdrant_url or not config.qdrant_api_key:
            raise ValueError("QDRANT_URL and QDRANT_API_KEY are required.")
        if not config.cloudflare_account_id or not config.cloudflare_api_token:
            raise ValueError(
                "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in backend/.env."
            )
        self.config = config
        self.embedding_endpoint = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{config.cloudflare_account_id}/ai/run/{config.embedding_model}"
        )
        print(f"[search] Cloudflare query model ready: {config.embedding_model}.")
        if client is None:
            from qdrant_client import QdrantClient

            client = QdrantClient(
                url=config.qdrant_url,
                api_key=config.qdrant_api_key,
                timeout=config.qdrant_request_timeout_seconds,
            )
        self.client = client

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        source_file: str | None = None,
    ) -> list[dict[str, Any]]:
        print("[search] Starting hybrid search.")
        if not query.strip():
            raise ValueError("query must not be empty.")
        limit = top_k or self.config.search_top_k
        if not 1 <= limit <= 100:
            raise ValueError("top_k must be between 1 and 100.")

        collection = self.config.qdrant_collection
        if not self.client.collection_exists(collection):
            print("[search] Qdrant collection is missing; returning no results.")
            return []

        from qdrant_client.http import models

        query_filter = self._source_filter(source_file, models)
        candidate_limit = min(max(limit * 5, 20), 100)
        print("[search] Creating query embedding.")
        vector = self._embed_query(query)
        print("[search] Query embedding ready; querying Qdrant.")
        response = self.client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=query_filter,
            limit=candidate_limit,
            with_payload=True,
        )
        lexical_points = self._search_lexically(
            query, collection, source_file, models
        )
        print(
            f"[search] Retrieved {len(response.points)} vector and "
            f"{len(lexical_points)} lexical candidates."
        )
        results = self._reciprocal_rank_fusion(
            response.points, lexical_points, limit
        )
        print(f"[search] Hybrid search complete with {len(results)} results.")
        return results

    @staticmethod
    def _source_filter(source_file: str | None, models: Any) -> Any | None:
        if not source_file:
            return None
        return models.Filter(
            must=[models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=source_file),
            )]
        )

    def _search_lexically(
        self,
        query: str,
        collection: str,
        source_file: str | None,
        models: Any,
    ) -> list[Any]:
        terms = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))
        if not terms:
            return []

        text_conditions = [
            models.FieldCondition(key="text", match=models.MatchText(text=term))
            for term in terms
        ]
        source_condition = None
        if source_file:
            source_condition = models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=source_file),
            )
        query_filter = models.Filter(
            must=[source_condition] if source_condition else None,
            should=text_conditions,
        )

        points: list[Any] = []
        offset = None
        while len(points) < _MAX_LEXICAL_CANDIDATES:
            batch, offset = self.client.scroll(
                collection_name=collection,
                scroll_filter=query_filter,
                limit=min(256, _MAX_LEXICAL_CANDIDATES - len(points)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None or not batch:
                break

        return sorted(points, key=lambda point: self._lexical_score(point, terms), reverse=True)

    @staticmethod
    def _lexical_score(point: Any, terms: list[str]) -> float:
        payload = point.payload or {}
        text = str(payload.get("text", "")).casefold()
        return sum((1 + math.log(text.count(term))) for term in terms if term in text)

    @staticmethod
    def _reciprocal_rank_fusion(
        vector_points: list[Any], lexical_points: list[Any], limit: int
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}
        for ranked_points in (vector_points, lexical_points):
            for rank, point in enumerate(ranked_points, start=1):
                point_id = str(point.id)
                result = fused.get(point_id)
                if result is None:
                    payload = point.payload or {}
                    metadata = payload.get("metadata") or {}
                    result = {
                        "id": point_id,
                        "text": str(payload.get("text", "")),
                        "metadata": metadata,
                        "heading": str(metadata.get("heading", "")),
                        "retrieval_score": 0.0,
                    }
                    fused[point_id] = result
                result["retrieval_score"] += 1 / (_RRF_K + rank)
        return sorted(
            fused.values(),
            key=lambda result: result["retrieval_score"],
            reverse=True,
        )[:limit]

    def _embed_query(self, query: str) -> list[float]:
        print("[search] Requesting embedding from Cloudflare.")
        request = Request(
            self.embedding_endpoint,
            data=json.dumps(
                {"text": [f"{_QUERY_INSTRUCTION}{query}"], "pooling": "cls"}
            ).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.cloudflare_api_token}",
                "Content-Type": "application/json",
                "User-Agent": "CampusQuery-Evals/1.0",
            },
            method="POST",
        )
        try:
            with urlopen(
                request,
                timeout=self.config.cloudflare_request_timeout_seconds,
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
            vector = [float(value) for value in result["result"]["data"][0]]
        except HTTPError as error:
            print(f"[error] Cloudflare embedding request failed (HTTP {error.code}).")
            raise
        except URLError:
            print("[error] Cloudflare returned an invalid query embedding.")
            raise
        except (KeyError, IndexError, TypeError, ValueError) as error:
            print("[error] Cloudflare returned an invalid query embedding.")
            raise RuntimeError("Cloudflare returned an invalid query embedding.") from error

        magnitude = math.sqrt(sum(value * value for value in vector))
        if not vector or magnitude == 0:
            raise RuntimeError("Cloudflare returned an empty query vector.")
        print("[search] Cloudflare embedding received.")
        return [value / magnitude for value in vector]
