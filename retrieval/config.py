"""Settings for local document extraction, chunking, and indexing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load retrieval settings from this folder's .env file.
load_dotenv(Path(__file__).parent / ".env")


@dataclass(frozen=True)
class RetrievalConfig:
    # Service connection settings used when saving chunks to Qdrant.
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = field(default=os.getenv("QDRANT_API_KEY", ""), repr=False)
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

    # Chunk size and overlap are token targets, converted to approximate characters.
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")


DEFAULT_CONFIG = RetrievalConfig()
