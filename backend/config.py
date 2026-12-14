"""Configuration for the deployable hybrid search API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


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
    cloudflare_answer_account_id: str = field(
        default_factory=lambda: os.getenv("CLOUDFLARE_ANSWER_ACCOUNT_ID", "").strip(), repr=False
    )
    cloudflare_answer_api_token: str = field(
        default_factory=lambda: os.getenv("CLOUDFLARE_ANSWER_API_TOKEN", "").strip(), repr=False
    )
    cloudflare_embedding_api_token: str = field(
        default_factory=lambda: os.getenv("CLOUDFLARE_EMBEDDING_API_TOKEN", "").strip(), repr=False
    )

    @property
    def answer_account_id(self) -> str:
        return self.cloudflare_answer_account_id or self.cloudflare_account_id

    @property
    def answer_token(self) -> str:
        if self.answer_account_id != self.cloudflare_account_id and not self.cloudflare_answer_api_token:
            raise ValueError("A separate answer account requires CLOUDFLARE_ANSWER_API_TOKEN.")
        return self.cloudflare_answer_api_token or self.cloudflare_api_token

    @property
    def embedding_token(self) -> str:
        return self.cloudflare_embedding_api_token or self.cloudflare_api_token

    guardrail_model: str = os.getenv(
        "CLOUDFLARE_GUARDRAIL_MODEL", "@cf/meta/llama-3.1-8b-instruct"
    )
    answer_model: str = os.getenv(
        "CLOUDFLARE_ANSWER_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    )
    system_prompt: str = field(default=os.getenv("CAMPUSQUERY_SYSTEM_PROMPT", ""), repr=False)
    guardrail_prompt: str = field(default=os.getenv("GUARDRAIL_PROMPT", ""), repr=False)
    context_turns: int = int(os.getenv("CONTEXT_TURNS", "3"))
    answer_max_tokens: int = int(os.getenv("ANSWER_MAX_TOKENS", "700"))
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


DEFAULT_CONFIG = SearchConfig()
