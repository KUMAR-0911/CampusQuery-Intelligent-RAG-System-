"""Run a standalone CampusQuery RAG reference match evaluation."""

from __future__ import annotations

import email.utils
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.error import HTTPError, URLError

from dotenv import load_dotenv
from langsmith import Client
from langchain_groq import ChatGroq
from reference_judge import build_judge, grade_answer

from agent_config import DEFAULT_CONFIG
from agent_pipeline import EvalAgentPipeline
from data import EXAMPLES
from groq_rate_limit import wait_for_groq_slot

T = TypeVar("T")
RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
MAX_RETRY_DELAY_SECONDS = 300


def retry_delay(error: Exception, attempt: int) -> float:
    """Use the provider's Retry-After hint when present, otherwise back off."""
    headers = getattr(error, "headers", None)
    response = getattr(error, "response", None)
    if headers is None and response is not None:
        headers = getattr(response, "headers", None)
    if headers is not None:
        value = headers.get("Retry-After")
        if value:
            try:
                return min(MAX_RETRY_DELAY_SECONDS, max(0.0, float(value)))
            except ValueError:
                try:
                    retry_at = email.utils.parsedate_to_datetime(value)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
                    return min(MAX_RETRY_DELAY_SECONDS, max(0.0, seconds))
                except (TypeError, ValueError, OverflowError):
                    pass
    retry_hint = re.search(
        r"(?:try again|retry) in\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec|seconds?|m|min|minutes?)\b",
        str(error),
        flags=re.IGNORECASE,
    )
    if retry_hint:
        seconds = float(retry_hint.group(1))
        if retry_hint.group(2).lower() == "ms":
            seconds /= 1000
        elif retry_hint.group(2).lower().startswith(("m",)):
            seconds *= 60
        return min(MAX_RETRY_DELAY_SECONDS, max(0.0, seconds))
    return min(MAX_RETRY_DELAY_SECONDS, 2 ** (attempt - 1))


def retry_call(operation: Callable[[], T], description: str) -> T:
    """Retry transient API failures up to three times with short backoff."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return operation()
        except HTTPError as error:
            if error.code not in RETRYABLE_HTTP_CODES or attempt == MAX_ATTEMPTS:
                raise
            retryable = True
            retry_error = error
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            response = getattr(error, "response", None)
            status_code = status_code or getattr(response, "status_code", None)
            retryable = (
                isinstance(error, (URLError, TimeoutError, ConnectionError))
                or status_code in RETRYABLE_HTTP_CODES
                or type(error).__name__ in {
                    "APITimeoutError", "APIConnectionError", "RateLimitError",
                    "InternalServerError", "ServiceUnavailableError",
                }
            )
            if not retryable or attempt == MAX_ATTEMPTS:
                raise
            retry_error = error
        if retryable:
            delay = retry_delay(retry_error, attempt)
            print(f"[retry] {description} attempt {attempt}/{MAX_ATTEMPTS} failed; retrying in {delay}s.")
            time.sleep(delay)
    raise RuntimeError(f"{description} failed after {MAX_ATTEMPTS} attempts")


def main() -> None:
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=True)
    required = (
        "LANGSMITH_API_KEY",
        "GROQ_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "QDRANT_URL",
        "QDRANT_API_KEY",
    )
    missing = [
        name
        for name in required
        if not os.getenv(name) or os.getenv(name, "").startswith("replace-")
    ]
    if missing:
        raise SystemExit("Missing environment variable(s): " + ", ".join(missing) + ". Set them in evals/.env or the process environment.")

    dataset_name = os.getenv("LANGSMITH_DATASET_NAME", "campusquery-answer-relevance")
    experiment_prefix = os.getenv(
        "LANGSMITH_EXPERIMENT_PREFIX", "campusquery-answer-relevance"
    )
    model = os.getenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")
    agent_timeout = DEFAULT_CONFIG.agent_pipeline_timeout_seconds
    judge_timeout = float(os.getenv("GROQ_JUDGE_TIMEOUT_SECONDS", "300"))
    if agent_timeout <= 0 or judge_timeout <= 0:
        raise SystemExit("Request timeout settings must be greater than zero seconds.")
    agent = EvalAgentPipeline()
    client = Client()

    def get_or_create_dataset() -> Any:
        existing_datasets = list(client.list_datasets(dataset_name=dataset_name))
        if existing_datasets:
            return existing_datasets[0]
        return client.create_dataset(
            dataset_name,
            description="CampusQuery answer relevance questions and reference answers.",
        )

    dataset = retry_call(get_or_create_dataset, "LangSmith dataset lookup/creation")
    examples = [
        {"inputs": {"question": question, "category": category},
         "reference_outputs": {"answer": reference}}
        for category, question, reference in EXAMPLES
    ]

    def sync_missing_examples() -> None:
        existing = set()
        for item in client.list_examples(dataset_id=dataset.id):
            inputs = item.inputs or {}
            existing.add((inputs.get("question"), inputs.get("category")))
        missing_examples = [
            row for row in examples
            if (row["inputs"]["question"], row["inputs"]["category"]) not in existing
        ]
        if missing_examples:
            client.create_examples(dataset_id=dataset.id, examples=missing_examples)
        print(f"[dataset] {len(examples) - len(missing_examples)} already present; added {len(missing_examples)}.")

    retry_call(sync_missing_examples, "LangSmith dataset sync")

    judge_model = ChatGroq(
        model=model,
        temperature=0,
        groq_api_key=os.environ["GROQ_API_KEY"],
        timeout=judge_timeout,
        max_retries=0,
    )
    judge = build_judge(judge_model)
    scores: list[float] = []

    def evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        def evaluate_once() -> dict:
            wait_for_groq_slot()
            return grade_answer(judge, inputs, outputs, reference_outputs)

        result = retry_call(evaluate_once, "Groq reference judge")
        scores.append(result["score"])
        print(f"[judge] reference_match_pct={result['score']:.2f}%")
        return result

    def target(inputs: dict[str, Any]) -> dict[str, str]:
        question = str(inputs["question"])
        print(f"[target] Running separate eval RAG pipeline: {question[:100]}")
        answer = agent.answer(question)
        print(f"[target] Qwen answer generated ({len(answer)} characters).")
        return {"answer": answer}

    print(
        f"[eval] Starting LangSmith experiment '{experiment_prefix}-reference-v1' "
        f"with {len(examples)} examples; pipeline=Cloudflare embeddings -> "
        f"Qdrant hybrid RRF -> groq:{DEFAULT_CONFIG.groq_model} -> "
        f"judge=groq:{model}; concurrency=1."
    )
    print(
        "[timeouts] agent pipeline="
        f"{agent_timeout:g}s; Cloudflare="
        f"{DEFAULT_CONFIG.cloudflare_request_timeout_seconds:g}s; Qdrant="
        f"{DEFAULT_CONFIG.qdrant_request_timeout_seconds:g}s; answer Groq="
        f"{DEFAULT_CONFIG.groq_request_timeout_seconds:g}s; judge Groq="
        f"{judge_timeout:g}s; attempts={MAX_ATTEMPTS}; retry-after cap="
        f"{MAX_RETRY_DELAY_SECONDS}s."
    )
    results = client.evaluate(
        target,
        data=dataset_name,
        evaluators=[evaluator],
        experiment_prefix=f"{experiment_prefix}-reference-v1",
        description=(
            "Standalone eval RAG pipeline: Cloudflare query embeddings, Qdrant "
            "hybrid search with RRF, Groq Qwen answer generation, and Groq "
            "reference answer match (0-100%). Guardrails are not run in this eval pipeline."
        ),
        max_concurrency=1,
    )
    print("[eval] Experiment finished. Open LangSmith > Datasets & Experiments to review scores and traces.")
    total = len(results)
    if scores:
        status = "complete" if len(scores) == total == len(examples) else "partial or unexpected dataset size"
        print(f"[summary] Mean reference match {sum(scores)/len(scores):.2f}% "
              f"({len(scores)}/{total} graded, {status})")
    else:
        print("[summary] No valid scores received.")


if __name__ == "__main__":
    main()
