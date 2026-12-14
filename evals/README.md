# CampusQuery reference answer evaluation

This evaluation owns its RAG run and does not call or start the backend. For each dataset question, LangSmith creates an experiment run; the eval target then creates a Cloudflare BGE query embedding, retrieves dense and lexical Qdrant candidates, combines their rankings with reciprocal rank fusion (RRF), and generates an answer with Groq Qwen. A separate Groq GPT-OSS 120B judge compares the generated answer with the dataset reference for each question. LangSmith stores the answer, judge score, and traces.

The eval path intentionally does not run guardrails or call the backend. It has its own copied configuration in `evals/.env`; backend code and backend guardrails are left unchanged. The same `GROQ_API_KEY` is used for Qwen answer generation and the GPT-OSS 120B reference judge. A shared limiter spaces every Groq request by at least `GROQ_MIN_REQUEST_INTERVAL_SECONDS` (20 seconds by default), including the answer-to-judge transition and retries. The `openai/` prefix in `GROQ_JUDGE_MODEL=openai/gpt-oss-120b` is part of the Groq model ID; no OpenAI API key is used.

## Reading the score

New experiments include `reference-v1` in their names. In LangSmith, read
`reference_match_pct` on a 0 to 100 scale. The judge estimates how much of
the requested reference information the answer conveys correctly. It accepts
paraphrases and penalizes omissions, contradictions and unsupported material
claims. Feedback comments explain the judge's underlying fraction, which the
runner multiplies by 100. Legacy binary scores are separate.

The runner reports the arithmetic mean of valid percentages and the number
graded. Check all 88 questions received scores before reporting a full result.
Missing inputs and invalid scores are evaluation errors. Review examples
manually, especially refusals, partial answers and high scores. The judge
sees no retrieved passages, so an extra detail absent from the reference
may still be true. This metric measures agreement with the supplied references.
It cannot establish a hallucination rate or independently verify the sources.

Run `python -m unittest discover -s tests` from this directory for offline integration checks.

## Setup

1. From this folder, create and activate the eval virtual environment, then install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Create a local `evals/.env` with one `NAME=value` entry per line. Set `LANGSMITH_API_KEY`, `GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `QDRANT_URL` and `QDRANT_API_KEY`. Use the same collection and embedding model as the indexing pipeline. Keep this file private.

3. Run the evaluation directly from `evals`; the backend does not need to be running:

   ```powershell
   python run_eval.py
   ```

The runner creates or reuses the LangSmith dataset, adds any missing questions, and starts a new experiment. It runs with concurrency one to keep free-tier request volume low. Default timeouts are 1,800 seconds for one full agent target, 300 seconds per Cloudflare, Qdrant, answer Groq, and judge Groq request. Transient provider and network errors retry up to three attempts. Retries use exponential backoff or the provider's `Retry-After`, capped at 300 seconds. After each judge call, the runner prints its reference match percentage; LangSmith stores that feedback in the experiment. Leave the run to finish before reviewing all 88 rows. These limits allow slow free-tier responses time to finish; they cannot restore exhausted credits or bypass provider quotas.

Cloudflare embeddings use `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `CLOUDFLARE_EMBEDDING_MODEL`. Qdrant uses `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION`. Both Groq stages use `GROQ_API_KEY`; answer and judge models are selected with `GROQ_MODEL` and `GROQ_JUDGE_MODEL`. LangSmith records the experiment using `LANGSMITH_API_KEY`.
