"""Configuration for the deployable hybrid search API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)


@dataclass(frozen=True)
class SearchConfig:
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = field(
        default=os.getenv("QDRANT_API_KEY", ""), repr=False
    )
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "campusquery")
    embedding_model: str = os.getenv(
        "CLOUDFLARE_EMBEDDING_MODEL", "@cf/baai/bge-small-en-v1.5"
    )
    cloudflare_account_id: str = field(
        default=os.getenv("CLOUDFLARE_ACCOUNT_ID", ""), repr=False
    )
    cloudflare_api_token: str = field(
        default=os.getenv("CLOUDFLARE_API_TOKEN", ""), repr=False
    )
    groq_api_key: str = field(default=os.getenv("GROQ_API_KEY", ""), repr=False)
    groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    groq_request_timeout_seconds: float = float(
        os.getenv("GROQ_REQUEST_TIMEOUT_SECONDS", "300")
    )
    system_prompt: str = (
        os.getenv(
            "SYSTEM_PROMPT",
            "You are CampusQuery, an educational assistant. Answer using the "
            "supplied document context when relevant. If it does not contain "
            "the answer, say so clearly and do not invent details.",
        )
        + "\n\nFormatting rule: Use plain text only. Do not use Markdown, "
        "asterisks, underscores, backticks, heading markers, bullet symbols, "
        "tables, or emoji. Write clear sentences with ordinary punctuation."
    )
    context_turns: int = int(os.getenv("CONTEXT_TURNS", "3"))
    answer_max_tokens: int = int(os.getenv("ANSWER_MAX_TOKENS", "700"))
    cloudflare_request_timeout_seconds: float = float(
        os.getenv("CLOUDFLARE_REQUEST_TIMEOUT_SECONDS", "300")
    )
    qdrant_request_timeout_seconds: float = float(
        os.getenv("QDRANT_REQUEST_TIMEOUT_SECONDS", "300")
    )
    agent_pipeline_timeout_seconds: float = float(
        os.getenv("AGENT_PIPELINE_TIMEOUT_SECONDS", "1800")
    )
    search_top_k: int = int(
        os.getenv("SEARCH_TOP_K", os.getenv("VECTOR_SEARCH_TOP_K", "5"))
    )

    def __post_init__(self) -> None:
        if self.search_top_k <= 0:
            raise ValueError("SEARCH_TOP_K must be positive.")
        if self.context_turns < 0:
            raise ValueError("CONTEXT_TURNS must not be negative.")
        if self.answer_max_tokens <= 0:
            raise ValueError("ANSWER_MAX_TOKENS must be positive.")
        if self.cloudflare_request_timeout_seconds <= 0:
            raise ValueError("CLOUDFLARE_REQUEST_TIMEOUT_SECONDS must be positive.")
        if self.groq_request_timeout_seconds <= 0:
            raise ValueError("GROQ_REQUEST_TIMEOUT_SECONDS must be positive.")
        if self.qdrant_request_timeout_seconds <= 0:
            raise ValueError("QDRANT_REQUEST_TIMEOUT_SECONDS must be positive.")
        if self.agent_pipeline_timeout_seconds <= 0:
            raise ValueError("AGENT_PIPELINE_TIMEOUT_SECONDS must be positive.")


DEFAULT_CONFIG = SearchConfig()
