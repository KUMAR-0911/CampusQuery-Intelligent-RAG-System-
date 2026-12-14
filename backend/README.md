# CampusQuery hybrid search and study assistant

The chat and search routes screen for private data and injection attempts.
One Cloudflare guardrail checks safety and routes input before retrieval. Unrelated or ambiguous requests are blocked.
General study explanations use the model's knowledge. Campus answers require
retrieved evidence. Missing information prompts a referral to a professor
or the administration. Chat returns citation metadata only. Search returns
screened document chunks. Model checks and pattern matching can miss sensitive
data, so index only documents approved for sharing.

Run the offline tests from this directory with `python -m unittest test_routing test_tracing`.

## Tools and code

- **FastAPI** provides the HTTP API.
- **Qdrant** stores chunk vectors, text, and metadata for hybrid retrieval.
- **Cloudflare Workers AI** creates BGE query vectors and runs the guardrail.
- **Cloudflare Workers AI** generates answers with @cf/meta/llama-3.3-70b-instruct-fp8-fast.
- `main.py` exposes `GET /health`, `POST /search`, and `POST /chat`.
- `hybrid_search.py` combines dense vector and full-text rankings with
  reciprocal rank fusion (RRF). No reranker or weighted alpha is used.
- `config.py` reads this folder's model and vector search settings.
- `static/index.html` presents an educational chat interface and shows the
  conversation answers. Retrieval diagnostics go to the backend terminal.

## Setup

From this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The ignored `.env` file contains `QDRANT_URL`, `QDRANT_API_KEY`,
`QDRANT_COLLECTION`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`,
CLOUDFLARE_EMBEDDING_MODEL and CLOUDFLARE_ANSWER_MODEL (default @cf/meta/llama-3.3-70b-instruct-fp8-fast). The
Cloudflare guardrail model remains configurable with
`CLOUDFLARE_GUARDRAIL_MODEL` (default `@cf/meta/llama-3.1-8b-instruct`).
Cloudflare calls have no application timeout or retry loop. The file also holds
`CAMPUSQUERY_SYSTEM_PROMPT`, `GUARDRAIL_PROMPT`, and `CONTEXT_TURNS` (default `3`).
The retrieval folder has its own `.env` with the same Cloudflare embedding
settings. Workers AI includes 10,000 neurons per day at no charge; requests
above that free allocation require a Workers Paid plan.

Run locally:

```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## Search API

Request:

```json
{
  "query": "Who heads the disciplinary committee?",
  "top_k": 5
}
```

Optional `source_file` restricts results to one document. Response:

```json
{
  "query": "Who heads the disciplinary committee?",
  "count": 1,
  "chunks": [
    {
      "id": "point-id",
      "text": "Relevant document chunk text.",
      "metadata": {"source_file": "discipline.pdf"},
      "heading": "Committee",
      "retrieval_score": 0.0328
    }
  ]
}
```

`retrieval_score` is the combined RRF rank score, not a cosine similarity.
The retrieval indexing pipeline creates a Qdrant full-text index for stored
chunk text; re-run ingestion after deploying this hybrid search change if the
existing collection has no text index.
The retrieval and backend Cloudflare settings must use the same BGE model and
pooling mode. Re-index documents after switching embedding providers or from
the old Jina vectors before searching, so stored vectors match query vectors.

## Chat API

Send the newest question and the previous turns returned by the last response:

```json
{
  "question": "How do I apply for hostel admission?",
  "history": [],
  "top_k": 5
}
```

The backend keeps the latest `CONTEXT_TURNS` question/answer pairs (default 3).
Safe greetings get a short response without document retrieval. Campus questions use hybrid retrieval. Chat replies receive local formatting and privacy checks only. The browser demo shows the
conversation and keeps the message box at the bottom; chunk summaries and other
diagnostics are printed in the backend terminal.

Deploy this folder as the Vercel project root. The backend's
`requirements.txt` contains only API and vector search dependencies.

## Docker Desktop

Run these commands from the backend directory with Linux containers enabled.

    docker build -t campusquery:latest .
    docker run -d --name campusquery --env-file .env -p 127.0.0.1:8000:8000 campusquery:latest

Open http://127.0.0.1:8000/ and check http://127.0.0.1:8000/health.
The image includes the API and chat page. Supply credentials at runtime.
The index and evaluation jobs run separately. Stop and resume the container
with `docker stop campusquery` and `docker start campusquery`.
## LangSmith tracing

Set LANGSMITH_TRACING=true, LANGSMITH_PROJECT=campusquery-backend and
LANGSMITH_ENDPOINT=https://api.smith.langchain.com at runtime. Supply
LANGSMITH_API_KEY as a secret for the workspace. Set tracing to false or
omit the key to disable it. For Azure, configure these on the new revision.

The backend reports stage timings, routing decisions, counts and exception
types. Raw prompts, chat history, document text, vectors, answer text and
provider errors are excluded. The separate eval runner uses its own settings.

## Cloudflare runtime credentials

CLOUDFLARE_API_TOKEN authenticates the guardrail. Set CLOUDFLARE_ANSWER_API_TOKEN
for answer generation and CLOUDFLARE_EMBEDDING_API_TOKEN for query embeddings.
An unset or empty override uses the shared token. Guardrails and embeddings use CLOUDFLARE_ACCOUNT_ID.
Set CLOUDFLARE_ANSWER_ACCOUNT_ID and CLOUDFLARE_ANSWER_API_TOKEN together
for a separate answer account. A different account requires its own token. Set these as Azure secret references.
