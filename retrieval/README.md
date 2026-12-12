# CampusQuery document indexing pipeline

This folder prepares source documents and writes their chunk embeddings to
Qdrant. It runs separately from the deployable search API in `../backend`.
Query-time vector search is implemented only in the backend.

## Tools and code

- **Docling** extracts text and layout from PDF, Office, HTML, image, and text
  documents.
- **LangChain text splitters** divide extracted text into chunks.
- **Jina AI embeddings** creates vectors for document chunks.
- **Qdrant** stores chunk text, metadata, and vectors for the backend to search.
- `pipeline/document_pipeline.py` coordinates extraction, chunking, embedding
  batches, and indexing.
- `pipeline/qdrant_writer.py` embeds chunks and writes vectors and payloads to
  Qdrant.
- `ingestion.py` is the command-line entry point for indexing files in `docs/`.

Documents are processed one at a time. Their chunks are collected into batches,
embedded together, and upserted to Qdrant.

The indexing scripts run locally and use the hosted Jina and Qdrant services,
so they need network access and credentials.

## Setup

From this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The `.env` file here contains `QDRANT_URL`, `QDRANT_API_KEY`,
`QDRANT_COLLECTION`, `JINA_API_KEY`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, and
`CHUNK_OVERLAP`. It is ignored by Git. The backend has its own `.env` with the
settings it needs to search the same Qdrant collection.

## Index documents

Place source files in `docs/`, then run:

```powershell
python ingestion.py
```

The backend can then search the indexed chunks. See `../backend/README.md` for
the `/search` API request and response format.
