"""Prepare local documents and index enriched chunks in Qdrant."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CONFIG, RetrievalConfig
from pipeline.chunking import build_text_splitter, chunk_text_documents
from pipeline.cleaning import clean_documents
from pipeline.document_loading import DoclingDocumentLoader
from pipeline.enrich_metadata import enrich_metadata, extract_date_metadata
from pipeline.qdrant_writer import QdrantIndexWriter

# Type alias for functions that accept one path or many.
DocumentPaths = str | Path | Iterable[str | Path]




@lru_cache(maxsize=1)
def get_docling_extractor() -> DoclingDocumentLoader:
    """Return the shared Docling document loader (created once)."""
    print("[pipeline] Loading the Docling document extractor â€¦")
    return DoclingDocumentLoader()


@lru_cache(maxsize=1)
def get_text_splitter(
    config: RetrievalConfig = DEFAULT_CONFIG,
) -> RecursiveCharacterTextSplitter:
    """Return the shared text splitter (created once)."""
    print("[pipeline] Loading the text chunker â€¦")
    return build_text_splitter(config)


@lru_cache(maxsize=1)
def get_index_writer(
    config: RetrievalConfig = DEFAULT_CONFIG,
) -> QdrantIndexWriter:
    """Return the shared Qdrant index writer (created once)."""
    print("[pipeline] Connecting to Qdrant for chunk indexing â€¦")
    return QdrantIndexWriter(config)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  Document ingestion
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•


def _prepare_documents(
    paths: DocumentPaths,
    config: RetrievalConfig,
) -> list[Document]:
    """Run the full extraction â†’ cleaning â†’ chunking â†’ enrichment pipeline.

    Args:
        paths:  One file path, or a list / iterable of file paths.
        config: Application configuration.

    Returns:
        A list of enriched Document chunks, ready for embedding.
    """
    # Normalise input: always work with a list of paths.
    sources = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not sources:
        raise ValueError("You must provide at least one document path.")

    print(f"[pipeline] Starting ingestion for {len(sources)} file(s) â€¦")

    loader   = get_docling_extractor()
    splitter = get_text_splitter(config)
    all_chunks: list[Document] = []

    for source in sources:
        source_path = Path(source)
        print(f"[pipeline] Processing '{source_path.name}' â€¦")

        # Step 1 â€” Extract text with Docling.
        raw_text = loader.extract_text(source_path)

        # Step 2 â€” Wrap as a Document for the rest of the pipeline.
        doc = Document(
            page_content=raw_text,
            metadata={
                "source":      str(source_path),
                "source_file": source_path.name,
                **extract_date_metadata(raw_text, source_path),
            },
        )

        # Step 3 â€” Clean whitespace, dividers, etc.
        cleaned = clean_documents([doc])

        # Step 4 â€” Split into small chunks.
        chunks = chunk_text_documents(cleaned, config, splitter=splitter)
        all_chunks.extend(chunks)

    # Step 5 â€” Add chunk IDs, headings, word counts.
    print(f"[pipeline] Enriching metadata for {len(all_chunks)} chunk(s) â€¦")
    enriched = enrich_metadata(all_chunks)
    print("[pipeline] Document preparation complete.")
    return enriched


def ingest_to_qdrant(
     paths: DocumentPaths,
    config: RetrievalConfig = DEFAULT_CONFIG,
    store: QdrantIndexWriter | None = None,
) -> QdrantIndexWriter:
    """Prepare documents and upload their embeddings to Qdrant Cloud.

    This is the main entry point for document indexing.

    Args:
        paths:  File path(s) to ingest.
        config: Application configuration.
        store:  Optional pre-built vector store (uses the singleton if None).

    Returns:
        The Qdrant index writer that was used.
    """
    print("[pipeline] Starting Qdrant document indexing â€¦")

    documents = _prepare_documents(paths, config)
    vector_store = store if store is not None else get_index_writer(config)
    vector_store.upsert(documents)

    print(f"[pipeline] Indexed {len(documents)} chunk(s) in Qdrant.")
    return vector_store
