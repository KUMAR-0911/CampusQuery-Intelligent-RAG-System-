"""
config.py — Central configuration for the CampusQuery RAG backend.

HOW IT WORKS
------------
1. Reads the `.env` file that sits next to this script.
2. Packs every setting into a single, immutable RetrievalConfig object.
3. The rest of the codebase imports `DEFAULT_CONFIG` and never touches
   `os.getenv` directly — so there is exactly ONE place to look when
   you need to change or debug a setting.

WHAT EACH SETTING CONTROLS
---------------------------
  qdrant_url / qdrant_api_key   →  Qdrant Cloud connection
  qdrant_collection             →  name of the Qdrant collection
  embedding_model               →  hosted HuggingFace embedding model
  groq_api_key / groq_model     →  Groq LLM used for answer generation
  chunk_size / chunk_overlap    →  how documents are split before embedding
  hybrid_alpha                  →  dense-vs-keyword search weight
  retrieve_top_k / rerank_top_n →  candidate and final context counts
  reranker_model / hf_api_key   →  hosted Hugging Face embedding and reranker APIs
  system_prompt                 →  the instruction given to the LLM
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from the .env file in this directory.
load_dotenv(Path(__file__).parent / ".env")

# Fallback system prompt used when none is set in .env.
_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful document question-answering assistant. "
    "Answer using the supplied document context. If it does not contain "
    "the answer, say that the documents do not provide enough information."
)


def _float_setting(name: str, default: str) -> float:
    """Read a numeric float setting with a setting-specific error."""
    try:
        return float(os.getenv(name, default))
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error


def _int_setting(name: str, default: str) -> int:
    """Read a numeric integer setting with a setting-specific error."""
    try:
        return int(os.getenv(name, default))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error


@dataclass(frozen=True)
class RetrievalConfig:
    """Immutable bag of settings read once from environment variables.

    Frozen=True means nobody can accidentally overwrite a field at runtime,
    which prevents hard-to-trace bugs in a multi-module project.
    """

    # ── Qdrant Cloud ────────────────────────────────────────
    qdrant_url:        str = os.getenv("QDRANT_URL", "")
    qdrant_api_key:    str = os.getenv("QDRANT_API_KEY", "")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "campusquery")

    # ── Embedding model ─────────────────────────────────────
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # ── Groq LLM ────────────────────────────────────────────
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model:   str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    # ── Chunking ────────────────────────────────────────────
    chunk_size:    int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))

    # ── Retrieval ───────────────────────────────────────────
    hybrid_alpha: float = _float_setting("HYBRID_ALPHA", "0.5")
    retrieve_top_k: int = _int_setting("RETRIEVE_TOP_K", "20")
    rerank_top_n: int = _int_setting("RERANK_TOP_N", "5")
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"
    ).strip()
    hf_api_key: str = field(
        default=os.getenv("HF_API_KEY", "").strip(),
        repr=False,
    )

    # ── LLM system prompt ──────────────────────────────────
    system_prompt: str = os.getenv(
        "CAMPUSQUERY_SYSTEM_PROMPT",
        os.getenv("SYSTEM_PROMPT", _DEFAULT_SYSTEM_PROMPT),
    )

    # ── Validation ──────────────────────────────────────────
    def __post_init__(self) -> None:
        """Catch bad settings early, before they cause confusing errors later."""
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be a positive number.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE."
            )
        if not 0.0 <= self.hybrid_alpha <= 1.0:
            raise ValueError("HYBRID_ALPHA must be between 0 and 1.")
        if self.retrieve_top_k <= 0:
            raise ValueError("RETRIEVE_TOP_K must be a positive number.")
        if self.rerank_top_n <= 0:
            raise ValueError("RERANK_TOP_N must be a positive number.")
        if self.rerank_top_n > self.retrieve_top_k:
            raise ValueError("RERANK_TOP_N must be <= RETRIEVE_TOP_K.")
        if not self.reranker_model.strip():
            raise ValueError("RERANKER_MODEL must not be empty.")
        if not self.hf_api_key:
            raise ValueError(
                "HF_API_KEY is required for Hugging Face embedding and reranking APIs. "
                "Set it in backend/.env locally or in the host environment."
            )


# The single config instance used everywhere else.
DEFAULT_CONFIG = RetrievalConfig()
