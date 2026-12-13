"""Create BGE embeddings with Cloudflare Workers AI, one text at a time."""

from __future__ import annotations

import json
import math
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langchain_core.documents import Document

from config import RetrievalConfig

_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class CloudflareDocumentEmbedder:
    """Call Cloudflare's hosted BGE model for each chunk and search query."""

    def __init__(self, config: RetrievalConfig) -> None:
        if not config.cloudflare_account_id or not config.cloudflare_api_token:
            raise ValueError(
                "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in retrieval/.env."
            )
        self.endpoint = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{config.cloudflare_account_id}/ai/run/{config.embedding_model}"
        )
        self.api_token = config.cloudflare_api_token
        print(f"[embedding] Cloudflare model ready: {config.embedding_model}.")

    def embed_documents(self, documents: Sequence[Document]) -> list[list[float]]:
        """Request one vector per chunk, preserving chunk order."""
        vectors = []
        for index, document in enumerate(documents, start=1):
            vectors.append(self._embed(document.page_content))
            print(f"[embedding] Created vector {index}/{len(documents)}.")
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Add BGE's retrieval query instruction before embedding."""
        return self._embed(f"{_QUERY_INSTRUCTION}{query}")

    def _embed(self, text: str) -> list[float]:
        request = Request(
            self.endpoint,
            data=json.dumps({"text": [text], "pooling": "cls"}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise RuntimeError(
                f"Cloudflare embedding request failed with HTTP {error.code}."
            ) from error
        except URLError as error:
            raise RuntimeError("Could not connect to Cloudflare Workers AI.") from error

        try:
            vector = result["result"]["data"][0]
            values = [float(value) for value in vector]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError("Cloudflare returned an invalid embedding response.") from error

        magnitude = math.sqrt(sum(value * value for value in values))
        if not values or magnitude == 0:
            raise RuntimeError("Cloudflare returned an empty embedding vector.")
        return [value / magnitude for value in values]
