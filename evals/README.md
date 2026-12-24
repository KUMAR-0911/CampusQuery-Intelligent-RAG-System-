# CampusQuery answer relevance evaluation

This standalone pipeline sends each test question to CampusQuery, then uses Groq's GPT-OSS 120B model for one check: answer relevance. LangSmith runs the evaluator and records the score in each experiment under **Datasets & Experiments**.

## What gets evaluated

The system under test is the answer returned by the local CampusQuery `/chat` endpoint. Its answer model is configured in `backend/.env` as `GROQ_MODEL` (default: `qwen/qwen3.8-27b`). The relevance judge is configured by `GROQ_JUDGE_MODEL` (default: `openai/gpt-oss-120b`). Both use `GROQ_API_KEY`. The `openai/` prefix is part of the model ID; requests go to Groq and do not use an OpenAI API key.

For each example, the runner sends the question to `/chat` with empty conversation history. It sends the question and generated answer to the Groq judge for a binary relevance result. LangSmith stores that result. Reference answers remain in the dataset for human review; they are not passed to the relevance judge. The example category is not sent to the judge. The examples cover the current overview, placement, discipline, and sports text documents, plus questions whose answers are not in those documents. The placement cases use realistic student scenarios and policy questions.

The relevance score checks whether the answer addresses the question. It does not compare the answer with the reference answer or verify grounding in the actual retrieved chunks.

## Setup

1. Start the CampusQuery backend, normally at `http://127.0.0.1:8000`.
2. From this folder, create and activate a virtual environment if desired, then install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and provide a fresh `LANGSMITH_API_KEY`. The runner reads `GROQ_API_KEY` from this file or reuses it from `backend/.env`. Never commit either `.env` file.
4. Run the evaluation:

   ```powershell
   python run_eval.py
   ```

The script creates or reuses the named LangSmith dataset, adds missing examples without duplicating existing ones, calls the local `/chat` endpoint, and creates a new LangSmith experiment using `LANGSMITH_EXPERIMENT_PREFIX`. It makes one Groq GPT-OSS 120B judge call per completed example. The full CampusQuery request allows 900 seconds by default because it can make several sequential provider requests; override it with `CAMPUSQUERY_REQUEST_TIMEOUT_SECONDS` if needed. Groq answer and judge requests and Cloudflare guardrail/embedding requests allow 180 seconds each by default, configured separately in their `.env` files. Concurrency is set to one to keep request volume low. Transient backend, Groq judge, and dataset network/rate-limit errors retry up to three total attempts per call. SDK retries are disabled so the configured attempt limit is respected. Retries honor `Retry-After` when supplied, capped at 120 seconds; otherwise they use exponential backoff capped at 120 seconds. This allows more time for slow responses and retries temporary failures; it cannot restore exhausted credits or bypass provider quotas. If an execution is interrupted, rerun it; dataset synchronization is idempotent.

Groq API calls use the allowance or credits on your Groq account. LangSmith stores the evaluation result but does not provide model inference for this judge.
