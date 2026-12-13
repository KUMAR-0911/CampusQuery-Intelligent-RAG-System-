"""Standalone copy of CampusQuery's guarded retrieval and answer pipeline."""

from __future__ import annotations

import email.utils
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agent_config import DEFAULT_CONFIG
from groq_rate_limit import wait_for_groq_slot
from hybrid_search import HybridSearch

T = TypeVar("T")
_RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_MAX_RETRY_DELAY_SECONDS = 300


def _error_detail(error: HTTPError) -> str:
    try:
        body = json.loads(error.read().decode("utf-8", errors="replace"))
        if isinstance(body, dict):
            value = body.get("error", {}).get("message") or body.get("detail")
            if value:
                return str(value)[:400]
    except (json.JSONDecodeError, AttributeError, TypeError, UnicodeDecodeError):
        pass
    return ""


def _retry_delay(error: HTTPError, attempt: int) -> float:
    value = error.headers.get("Retry-After") if error.headers else None
    if value:
        try:
            return min(_MAX_RETRY_DELAY_SECONDS, max(0.0, float(value)))
        except ValueError:
            try:
                retry_at = email.utils.parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
                return min(_MAX_RETRY_DELAY_SECONDS, max(0.0, seconds))
            except (TypeError, ValueError, OverflowError):
                pass
    return min(_MAX_RETRY_DELAY_SECONDS, 2 ** (attempt - 1))


def _retry(
    operation: Callable[[], T],
    description: str,
    *,
    deadline: float,
) -> T:
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            return operation()
        except HTTPError as error:
            detail = _error_detail(error)
            if error.code not in _RETRYABLE_HTTP_CODES:
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(
                    f"{description} failed with HTTP {error.code}{suffix}."
                ) from error
            if attempt == _MAX_ATTEMPTS:
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(
                    f"{description} failed after {_MAX_ATTEMPTS} attempts "
                    f"(HTTP {error.code}){suffix}."
                ) from error
            delay = _retry_delay(error, attempt)
            failure = f"HTTP {error.code}"
            if detail:
                failure += f" ({detail})"
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == _MAX_ATTEMPTS:
                raise RuntimeError(
                    f"{description} failed after {_MAX_ATTEMPTS} attempts: {error}."
                ) from error
            delay = min(_MAX_RETRY_DELAY_SECONDS, 2 ** (attempt - 1))
            failure = f"{type(error).__name__}: {error}"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Agent pipeline exceeded its "
                f"{DEFAULT_CONFIG.agent_pipeline_timeout_seconds:g}-second timeout."
            )
        delay = min(delay, remaining)
        print(
            f"[retry] {description} attempt {attempt}/{_MAX_ATTEMPTS} failed "
            f"({failure}); retrying in {delay:g}s."
        )
        time.sleep(delay)
    raise RuntimeError(f"{description} failed after {_MAX_ATTEMPTS} attempts.")


def _request_timeout(configured: float, deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(
            f"Agent pipeline exceeded its "
            f"{DEFAULT_CONFIG.agent_pipeline_timeout_seconds:g}-second timeout."
        )
    return min(configured, remaining)


def _groq_completion(
    messages: list[dict[str, str]], max_tokens: int, *, timeout: float
) -> str:
    config = DEFAULT_CONFIG
    wait_for_groq_slot()
    request = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(
            {
                "model": config.groq_model,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                "temperature": 0,
                "reasoning_effort": "none",
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": "CampusQuery-Evals/1.0",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    answer = payload["choices"][0]["message"]["content"]
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Groq returned an empty answer.")
    return answer.strip()


def _plain_text(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-+•]\s+", "", text)
    return text.replace("**", "").replace("__", "").replace("~~", "").replace("`", "").replace("*", "").replace("_", "").strip()


class EvalAgentPipeline:
    """Evaluate a standalone copy of the backend RAG and generation flow."""

    def __init__(self) -> None:
        required = {
            "GROQ_API_KEY": DEFAULT_CONFIG.groq_api_key,
            "CLOUDFLARE_ACCOUNT_ID": DEFAULT_CONFIG.cloudflare_account_id,
            "CLOUDFLARE_API_TOKEN": DEFAULT_CONFIG.cloudflare_api_token,
            "QDRANT_URL": DEFAULT_CONFIG.qdrant_url,
            "QDRANT_API_KEY": DEFAULT_CONFIG.qdrant_api_key,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(
                "Missing eval pipeline environment variable(s): "
                + ", ".join(missing)
            )
        self.searcher = HybridSearch(DEFAULT_CONFIG)

    def answer(self, question: str) -> str:
        deadline = (
            time.monotonic() + DEFAULT_CONFIG.agent_pipeline_timeout_seconds
        )
        chunks = _retry(
            lambda: self.searcher.search(
                question, top_k=DEFAULT_CONFIG.search_top_k
            ),
            "Qdrant hybrid search with RRF",
            deadline=deadline,
        )
        context_parts = []
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            citation = str(metadata.get("source_file", "unknown"))
            page = metadata.get("page_number")
            if page is not None:
                citation += f", page {page}"
            context_parts.append(f"[{index}] {citation}\n{chunk['text']}")

        human_message = (
            f"Question:\n{question}\n\nRetrieved campus document context:\n"
            + (
                "\n\n".join(context_parts)
                if context_parts
                else "No matching documents were found."
            )
        )
        answer = _retry(
            lambda: _groq_completion(
                [
                    {"role": "system", "content": DEFAULT_CONFIG.system_prompt},
                    {"role": "user", "content": human_message},
                ],
                DEFAULT_CONFIG.answer_max_tokens,
                timeout=_request_timeout(
                    DEFAULT_CONFIG.groq_request_timeout_seconds, deadline
                ),
            ),
            "Groq Qwen answer generation",
            deadline=deadline,
        )
        answer = _plain_text(answer)
        return answer


__all__ = ["EvalAgentPipeline"]
