"""Hybrid dense and BM25 retrieval followed by BGE reranking."""

from __future__ import annotations

import logging
import re
from threading import RLock
from typing import Any

from rank_bm25 import BM25Okapi

from config import RetrievalConfig
from RETRIVAL.qdrantstore import QdrantVectorStore
from RETRIVAL.reranker import HuggingFaceReranker

logger = logging.getLogger(__name__)
_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def _tokenize(text: str) -> list[str]:
    """Lowercase and split text into word tokens."""
    return _TOKEN_PATTERN.findall(text.lower())


def _chunk_id(chunk: dict[str, Any]) -> str:
    """Get the Qdrant point ID used to align retrieval score sets."""
    chunk_id = str(chunk.get("id", ""))
    if not chunk_id:
        raise ValueError("A retrieved Qdrant chunk is missing its point ID.")
    return chunk_id


def normalize(scores: dict[str, float]) -> dict[str, float]:
    """Min-max scale one query's scores to [0, 1]."""
    if not scores:
        return {}

    minimum = min(scores.values())
    maximum = max(scores.values())
    if maximum == minimum:
        return {chunk_id: 0.0 for chunk_id in scores}

    return {
        chunk_id: (score - minimum) / (maximum - minimum)
        for chunk_id, score in scores.items()
    }


def fuse_scores(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    alpha: float,
) -> list[dict[str, Any]]:
    """Normalize and combine dense and BM25 scores by Qdrant point ID."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("HYBRID_ALPHA must be between 0 and 1.")

    dense_chunks = {_chunk_id(chunk): chunk for chunk in dense_results}
    bm25_chunks = {_chunk_id(chunk): chunk for chunk in bm25_results}
    dense_raw = {
        chunk_id: float(chunk.get("similarity_score", 0.0))
        for chunk_id, chunk in dense_chunks.items()
    }
    bm25_raw = {
        chunk_id: float(chunk.get("bm25_score", 0.0))
        for chunk_id, chunk in bm25_chunks.items()
    }
    dense_normalized = normalize(dense_raw)
    bm25_normalized = normalize(bm25_raw)

    fused: list[dict[str, Any]] = []
    for chunk_id in dict.fromkeys((*dense_chunks, *bm25_chunks)):
        chunk = dict(dense_chunks.get(chunk_id) or bm25_chunks[chunk_id])
        dense_score = dense_raw.get(chunk_id, 0.0)
        bm25_score = bm25_raw.get(chunk_id, 0.0)
        dense_scaled = dense_normalized.get(chunk_id, 0.0)
        bm25_scaled = bm25_normalized.get(chunk_id, 0.0)
        chunk.update({
            "dense_score": dense_score,
            "bm25_score": bm25_score,
            "dense_normalized_score": dense_scaled,
            "bm25_normalized_score": bm25_scaled,
            "hybrid_score": (
                alpha * dense_scaled + (1.0 - alpha) * bm25_scaled
            ),
        })
        fused.append(chunk)
    return fused


class HybridRetriever:
    """Cache a BM25 index and combine its results with Qdrant search."""

    def __init__(
        self,
        store: QdrantVectorStore,
        config: RetrievalConfig,
        reranker: HuggingFaceReranker | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.reranker = reranker or HuggingFaceReranker(
            model=config.reranker_model,
            api_key=config.hf_api_key,
        )
        self._index_lock = RLock()
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self.refresh_index()

    def refresh_index(self) -> None:
        """Rebuild BM25 from the current Qdrant payloads."""
        chunks: list[dict[str, Any]] = []
        tokenized_chunks: list[list[str]] = []
        for chunk in self.store.scroll_all():
            tokens = _tokenize(str(chunk.get("text", "")))
            if tokens:
                chunks.append(chunk)
                tokenized_chunks.append(tokens)

        bm25 = BM25Okapi(tokenized_chunks) if tokenized_chunks else None
        with self._index_lock:
            self._chunks = chunks
            self._bm25 = bm25
        logger.info("Built BM25 index for %d Qdrant chunks.", len(chunks))

    def dense_search(
        self,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search Qdrant for the dense top-K candidates."""
        return self.store.search(
            query,
            metadata_filters=metadata_filters,
            top_k=self.config.retrieve_top_k,
        )

    def bm25_search(
        self,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search the cached BM25 index for the keyword top-K candidates."""
        tokens = _tokenize(query)
        if not tokens:
            return []

        with self._index_lock:
            bm25 = self._bm25
            chunks = self._chunks
        if bm25 is None:
            return []

        scores = bm25.get_scores(tokens)
        eligible = [
            index
            for index, chunk in enumerate(chunks)
            if _matches_filters(chunk, metadata_filters) and scores[index] > 0
        ]
        ranked_indices = sorted(
            eligible,
            key=lambda index: (float(scores[index]), _chunk_id(chunks[index])),
            reverse=True,
        )[:self.config.retrieve_top_k]
        return [
            {
                **chunks[index],
                "bm25_score": float(scores[index]),
            }
            for index in ranked_indices
        ]

    def retrieve_stages(
        self,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return hybrid top-K candidates and final reranked top-N chunks."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        candidates = fuse_scores(
            self.dense_search(query, metadata_filters),
            self.bm25_search(query, metadata_filters),
            self.config.hybrid_alpha,
        )
        candidates.sort(
            key=lambda chunk: (
                float(chunk["hybrid_score"]),
                _chunk_id(chunk),
            ),
            reverse=True,
        )
        hybrid_top_k = candidates[:self.config.retrieve_top_k]
        reranked = self.reranker.rerank(query, hybrid_top_k)
        final_chunks = reranked[:self.config.rerank_top_n]
        self._log_scores(query, reranked)
        return hybrid_top_k, final_chunks

    def retrieve(
        self,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve and rerank the chunks to pass to the answer model."""
        return self.retrieve_stages(query, metadata_filters)[1]

    @staticmethod
    def _log_scores(query: str, chunks: list[dict[str, Any]]) -> None:
        """Log retrieval scores for every hybrid candidate."""
        for chunk in chunks:
            reranker_score = chunk.get("reranker_score")
            reranker_text = (
                "unavailable"
                if reranker_score is None
                else f"{float(reranker_score):.6f}"
            )
            logger.info(
                "retrieval_score query=%r chunk_id=%s dense_score=%.6f "
                "bm25_score=%.6f hybrid_score=%.6f reranker_score=%s",
                query,
                _chunk_id(chunk),
                float(chunk.get("dense_score", 0.0)),
                float(chunk.get("bm25_score", 0.0)),
                float(chunk.get("hybrid_score", 0.0)),
                reranker_text,
            )


def get_hybrid_retriever(
    store: QdrantVectorStore,
    config: RetrievalConfig,
) -> HybridRetriever:
    """Get the index cached on this vector store, creating it once."""
    with store._hybrid_retriever_lock:
        retriever = store._hybrid_retriever
        if retriever is None or retriever.config != config:
            retriever = HybridRetriever(store, config)
            store._hybrid_retriever = retriever
        return retriever


def _matches_filters(
    chunk: dict[str, Any],
    metadata_filters: dict[str, Any] | None,
) -> bool:
    """Apply the source-file filter used by the Qdrant dense search."""
    if not metadata_filters or "source_file" not in metadata_filters:
        return True

    source_files = metadata_filters["source_file"]
    if source_files is None:
        return True
    allowed = source_files if isinstance(source_files, list) else [source_files]
    if not allowed:
        return True

    metadata = chunk.get("metadata") or {}
    source_file = metadata.get("source_file") or chunk.get("source_file")
    return str(source_file) in {str(value) for value in allowed}