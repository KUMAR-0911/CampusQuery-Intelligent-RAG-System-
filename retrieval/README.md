# CampusQuery document indexing pipeline

This folder prepares source documents and writes their chunk embeddings to
Qdrant. It runs separately from the deployable search API in `../backend`.
Query-time vector search is implemented only in the backend.

## Tools and code

- **Docling** extracts text and layout from PDF, Office, HTML, image, and text
  documents.
- **LangChain text splitters** divide extracted text into chunks.
- **Cloudflare Workers AI** runs the hosted `@cf/baai/bge-small-en-v1.5` model.
- **Qdrant** stores chunk text, metadata, and vectors for the backend to search.
- `pipeline/document_pipeline.py` coordinates extraction, chunking, embedding
  batches, and indexing.
- `pipeline/qdrant_writer.py` embeds chunks and writes vectors and payloads to
  Qdrant.
- `ingestion.py` is the command-line entry point for indexing files in `docs/`.

Documents are processed one at a time. Each chunk is embedded in its own
model call; up to 32 resulting vectors are written to Qdrant together.

Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in this folder's `.env`.
The free Workers AI allocation is limited per day; usage beyond the included
quota may require a paid Workers plan.

Use the same BGE model and provider in both retrieval and backend settings.
When changing from the old Jina vectors, index into a fresh Qdrant collection
so vector search does not mix embeddings from different models.

## Setup

From this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The `.env` file here contains `QDRANT_URL`, `QDRANT_API_KEY`,
`QDRANT_COLLECTION`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`,
`CLOUDFLARE_EMBEDDING_MODEL`, `CHUNK_SIZE`, and `CHUNK_OVERLAP`. It is ignored
by Git. The backend has its own `.env` with the same Cloudflare embedding
settings.

## Index documents

Place source files in `docs/`, then run:

```powershell
python ingestion.py
```

The backend can then search the indexed chunks. See `../backend/README.md` for
the `/search` API request and response format.
