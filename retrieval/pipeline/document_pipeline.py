from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CONFIG, RetrievalConfig
from pipeline.chunking import build_text_splitter, chunk_text_documents
from pipeline.document_loading import DoclingDocumentLoader
from pipeline.qdrant_writer import QdrantIndexWriter

DocumentPaths = str | Path | Iterable[str | Path]
_BATCH_SIZE = 32


def _prepare_document(
    source: str | Path,
    config: RetrievalConfig,
    loader: DoclingDocumentLoader,
    splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    """Load one file and split it into chunks."""
    source_path = Path(source)
    print(f"[pipeline] Processing '{source_path.name}'...")
    pages = loader.extract_documents(source_path)
    return chunk_text_documents(pages, config, splitter)


def ingest_to_qdrant(
    paths: DocumentPaths,
    config: RetrievalConfig = DEFAULT_CONFIG,
    store: QdrantIndexWriter | None = None,
) -> QdrantIndexWriter:
    """Process files one at a time and write chunk batches to Qdrant."""
    # Accept either one path or a list of paths, then use one common loop.
    sources = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not sources:
        raise ValueError("You must provide at least one document path.")

    print(f"[pipeline] Starting ingestion for {len(sources)} file(s).")
    # Build these once, then reuse them for every source file below.
    loader = DoclingDocumentLoader()
    splitter = build_text_splitter(config)
    writer = store if store is not None else QdrantIndexWriter(config)
    batch: list[Document] = []
    indexed_chunks = 0

    # Reuse the loader and splitter; add each file's chunks to the shared batch.
    for source in sources:
        chunks = _prepare_document(source, config, loader, splitter)
        batch.extend(chunks)
        print(f"[pipeline] Added {len(chunks)} chunk(s) to the batch.")

        # Embed and store full batches together to reduce service calls.
        while len(batch) >= _BATCH_SIZE:
            chunk_batch = batch[:_BATCH_SIZE]
            del batch[:_BATCH_SIZE]
            print(f"[pipeline] Sending {len(chunk_batch)} chunk(s) to Qdrant.")
            writer.upsert(chunk_batch)
            indexed_chunks += len(chunk_batch)

    # Store any final chunks left in a batch smaller than _BATCH_SIZE.
    if batch:
        print(f"[pipeline] Sending final batch of {len(batch)} chunk(s) to Qdrant.")
        writer.upsert(batch)
        indexed_chunks += len(batch)

    print(f"[pipeline] Indexed {indexed_chunks} chunk(s) in Qdrant.")
    return writer
