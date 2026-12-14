# CampusQuery

CampusQuery helps NIT Agartala students ask about placements, academic rules and campus services. It combines document retrieval with a conversational study assistant.

[Backend setup](backend/README.md) · [Indexing guide](retrieval/README.md) · [Evaluation guide](evals/README.md) · [Docker images](https://hub.docker.com/r/yallakumar/campusquery/tags)

## How a question gets answered

For a question like “Can I accept another campus offer after getting placed?”, the backend checks the request for sensitive information and classifies it as a campus question. It ranks document passages by semantic similarity and keyword matches, then combines the rankings using reciprocal rank fusion. The answer model receives the selected passages and the conversation history.

General coursework questions skip campus retrieval. Optional LangSmith traces record stage timings, routing decisions and result counts without storing the conversation text.

## Repository guide

| Directory | Responsibility | Main tools |
| --- | --- | --- |
| [retrieval](retrieval/) | Extract, split and index campus documents | Docling, LangChain, Cloudflare Workers AI, Qdrant |
| [backend](backend/) | Serve the chat interface, route questions and generate answers | FastAPI, Cloudflare Workers AI, Docker, LangSmith |
| [evals](evals/) | Compare generated answers with 88 reference examples | Groq, OpenEvals, LangSmith |

The evaluation runner uses a separate Groq pipeline. Its reference-match scores measure agreement with the supplied answers and do not establish the accuracy of the deployed Cloudflare model.

## Run locally

First [index the documents](retrieval/README.md) or connect to an existing Qdrant collection. Configure the [backend environment](backend/README.md) in `backend/.env`. From the repository root, run:

```sh
docker build -t campusquery ./backend
docker run --rm --env-file backend/.env -p 127.0.0.1:8000:8000 campusquery
```

Open the [chat interface](http://localhost:8000), [API documentation](http://localhost:8000/docs) or [health check](http://localhost:8000/health).
