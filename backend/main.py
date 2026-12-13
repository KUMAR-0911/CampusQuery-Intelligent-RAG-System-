"""HTTP API for guarded campus chat and hybrid document search."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from guardrails import BLOCK, SCOPE, clean_chunks, referral, risky, student_reply
from config import DEFAULT_CONFIG
from hybrid_search import HybridSearch

logger = logging.getLogger(__name__)
app = FastAPI(title="CampusQuery Study Assistant API", version="1.0.0")
print("[startup] CampusQuery API module loaded.")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=100)
    source_file: str | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=100)


@lru_cache(maxsize=1)
def get_searcher() -> HybridSearch:
    print("[startup] Initializing hybrid search.")
    return HybridSearch(DEFAULT_CONFIG)


def _print_chunk_summaries(chunks: list[dict[str, Any]], *, label: str) -> None:
    print(f"[{label}] {len(chunks)} chunks returned.")
    for index, chunk in enumerate(chunks, start=1):
        text = str(chunk.get("text", ""))
        metadata = chunk.get("metadata", {})
        source = metadata.get("source_file", "unknown")
        page = metadata.get("page_number", "unknown")
        print(
            f"[{label}] chunk {index}: source={source}, page={page}, "
            f"chars={len(text)}"
        )


def _plain_text(text: str) -> str:
    """Remove common Markdown decoration from model output."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-+•]\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("~~", "")
    text = text.replace("`", "").replace("*", "").replace("_", "")
    return text.strip()


def _cloudflare_completion(
    model: str, messages: list[dict[str, str]], max_tokens: int
) -> str:
    if not DEFAULT_CONFIG.cloudflare_account_id or not DEFAULT_CONFIG.cloudflare_api_token:
        raise ValueError(
            "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in backend/.env."
        )
    print(f"[inference] Calling Cloudflare model {model}.")
    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{DEFAULT_CONFIG.cloudflare_account_id}/ai/run/{model}"
    )
    request = Request(
        endpoint,
        data=json.dumps(
            {"messages": messages, "max_tokens": max_tokens, "temperature": 0}
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {DEFAULT_CONFIG.cloudflare_api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(
            request,
            timeout=DEFAULT_CONFIG.cloudflare_request_timeout_seconds,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        answer = payload["result"]["response"]
    except HTTPError as error:
        try:
            error_payload = json.loads(error.read().decode("utf-8"))
            details = "; ".join(
                str(item.get("message", ""))
                for item in error_payload.get("errors", [])
                if item.get("message")
            )
        except (json.JSONDecodeError, AttributeError, TypeError):
            details = ""
        detail_text = f": {details[:400]}" if details else ""
        raise RuntimeError(
            f"Cloudflare AI request failed with HTTP {error.code}{detail_text}."
        ) from error
    except (URLError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Cloudflare AI returned an invalid response.") from error
    if not answer or not isinstance(answer, str):
        raise RuntimeError("Cloudflare AI returned an empty response.")
    print(f"[inference] Response received ({len(answer)} characters).")
    return answer.strip()


def _groq_completion(messages: list[dict[str, str]], max_tokens: int) -> str:
    """Generate the user-facing answer with the configured Groq model."""
    if not DEFAULT_CONFIG.groq_api_key:
        raise ValueError("Set GROQ_API_KEY in backend/.env.")
    print(f"[inference] Calling Groq model {DEFAULT_CONFIG.groq_model}.")
    request = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(
            {
                "model": DEFAULT_CONFIG.groq_model,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                "temperature": 0,
                "reasoning_effort": "none",
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {DEFAULT_CONFIG.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": "CampusQuery/1.0",
        },
        method="POST",
    )
    try:
        with urlopen(
            request,
            timeout=DEFAULT_CONFIG.groq_request_timeout_seconds,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        answer = payload["choices"][0]["message"]["content"]
    except HTTPError as error:
        try:
            error_payload = json.loads(error.read().decode("utf-8"))
            details = error_payload.get("error", {}).get("message", "")
        except (json.JSONDecodeError, AttributeError, TypeError):
            details = ""
        detail_text = f": {details[:400]}" if details else ""
        raise RuntimeError(
            f"Groq chat request failed with HTTP {error.code}{detail_text}."
        ) from error
    except (URLError, KeyError, IndexError, TypeError, ValueError) as error:
        raise RuntimeError("Groq returned an invalid chat response.") from error
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Groq returned an empty chat response.")
    print(f"[inference] Groq response received ({len(answer)} characters).")
    return answer.strip()


def _guardrail_check(text: str, *, stage: str) -> str:
    """Check a user message or generated reply for privacy and safety."""
    if risky(text):
        return "BLOCK"
    print(f"[guardrail] Checking {stage}.")
    role = "User" if stage == "user message" else "Assistant"
    decision = _cloudflare_completion(
        DEFAULT_CONFIG.guardrail_model,
        [
            {
                "role": "user",
                "content": (
                    f"{DEFAULT_CONFIG.guardrail_prompt}\n\n"
                    + json.dumps({"role": role, "message": text}, ensure_ascii=False)
                ),
            },
        ],
        max_tokens=16,
    )
    normalized = decision.strip().lower()
    allowed = normalized == "safe"
    print(f"[guardrail] {stage.capitalize()} decision: {'ALLOW' if allowed else 'BLOCK'}.")
    return "ALLOW" if allowed else "BLOCK"


def _scope(question: str, history: list[dict]) -> str:
    if not question.strip() or risky(question) or any(risky(t["content"]) for t in history):
        return "BLOCK"
    payload = json.dumps({"history": history, "question": question}, ensure_ascii=False)
    if _guardrail_check(payload, stage="user message") != "ALLOW":
        return "BLOCK"
    label = _groq_completion([
        {"role": "system", "content": SCOPE},
        {"role": "user", "content": payload},
    ], 16).strip().upper()
    return label if label in {"STUDY", "CAMPUS"} else "BLOCK"


def _is_greeting(text: str) -> bool:
    normalized = " ".join(re.sub(r"[!?,.]", " ", text.casefold()).split())
    return bool(
        re.fullmatch(
            r"(?:(?:hi|hello|hey|howdy|greetings|namaste)"
            r"(?:\s+(?:there|campusquery|assistant|everyone|all))?"
            r"(?:\s+(?:how are you(?: doing)?|how's it going|what's up))?"
            r"|good (?:morning|afternoon|evening)"
            r"(?:\s+(?:there|campusquery|assistant|everyone|all))?"
            r"|how are you(?: doing)?|how's it going|what's up(?: there)?)",
            normalized,
        )
    )


@app.get("/")
def root() -> FileResponse:
    print("[http] Serving frontend.")
    return FileResponse(
        Path(__file__).parent / "static" / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    icon = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="16" fill="#246044"/>'
        '<path d="M45 17H25a9 9 0 0 0-9 9v12a9 9 0 0 0 9 9h20" '
        'fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round"/>'
        '<path d="M16 53h32" stroke="#a9443e" stroke-width="5"/>'
        '</svg>'
    )
    return Response(
        content=icon,
        media_type="image/svg+xml",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/health")
def health() -> dict[str, str]:
    print("[http] Health check requested.")
    return {"status": "ok"}


@app.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    """Return the closest indexed chunks for a caller such as a Claude app."""
    try:
        print("[search] Search request received.")
        if (request.source_file and risky(request.source_file)) or _scope(request.query, []) == "BLOCK":
            raise HTTPException(status_code=403, detail=BLOCK)
        chunks = get_searcher().search(
            request.query,
            top_k=request.top_k,
            source_file=request.source_file,
        )
        chunks = clean_chunks(chunks)
        if chunks and _guardrail_check(json.dumps(chunks, ensure_ascii=False, default=str), stage="search results") != "ALLOW":
            chunks = []
        _print_chunk_summaries(chunks, label="search")
        return {"query": request.query, "count": len(chunks), "chunks": chunks}
    except HTTPException:
        raise
    except Exception as error:
        print("[error] Search request failed; see server log for details.")
        logger.exception("Vector search failed")
        raise HTTPException(
            status_code=500, detail="Search temporarily unavailable."
        ) from error


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    """Check message safety, retrieve context, check the reply, and keep history."""
    print("[chat] Chat request received.")
    history_limit = DEFAULT_CONFIG.context_turns * 2
    history = [turn.model_dump() for turn in request.history]
    history = history[-history_limit:] if history_limit else []

    try:
        if any(risky(t["content"]) for t in history):
            return {"allowed": False, "answer": BLOCK, "history": [],
                    "sources": [], "guardrail_decision": "BLOCK"}
        if _is_greeting(request.question):
            greeting = "Hello! What would you like to study or ask about college?"
            updated_history = [
                *history,
                {"role": "user", "content": request.question},
                {"role": "assistant", "content": greeting},
            ]
            updated_history = (
                updated_history[-history_limit:] if history_limit else []
            )
            print("[chat] Greeting answered without document retrieval.")
            return {
                "allowed": True,
                "answer": greeting,
                "sources": [],
                "history": updated_history,
                "guardrail_decision": "ALLOW",
                "response_guardrail_decision": "ALLOW",
            }

        scope = _scope(request.question, history)
        if scope == "BLOCK":
            return {"allowed": False, "answer": BLOCK, "history": [],
                    "sources": [], "guardrail_decision": "BLOCK"}

        chunks = []
        if scope == "CAMPUS":
            chunks = clean_chunks(get_searcher().search(request.question, top_k=request.top_k))
            _print_chunk_summaries(chunks, label="chat")
        context_parts = []
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            citation = str(metadata.get("source_file", "unknown"))
            page = metadata.get("page_number")
            if page is not None:
                citation += f", page {page}"
            context_parts.append(f"[{index}] {citation}\n{chunk['text']}")

        human_message = (
            f"Question:\n{request.question}\n\n"
            "Retrieved campus document context:\n"
            + ("\n\n".join(context_parts) if context_parts else "No matching documents were found.")
        )
        messages = [
            {"role": "system", "content": DEFAULT_CONFIG.system_prompt},
            *history,
            {"role": "user", "content": human_message},
        ]
        answer = referral(request.question)
        response_allowed = True
        if scope != "CAMPUS" or chunks:
            raw = _groq_completion(messages, DEFAULT_CONFIG.answer_max_tokens)
            response_allowed = not risky(raw)
            if response_allowed:
                answer = student_reply(_plain_text(raw), request.question)
                if answer == referral(request.question):
                    chunks = []
                else:
                    response_allowed = _guardrail_check(answer, stage="assistant reply") == "ALLOW"
        if not response_allowed:
            answer = referral(request.question, sensitive=True)
            chunks = []
            print("[chat] Replaced the reply and withheld retrieved sources.")

        # Save this completed exchange and keep only the configured last N turns.
        updated_history = [
            *history,
            {"role": "user", "content": request.question},
            {"role": "assistant", "content": answer},
        ]
        updated_history = (
            updated_history[-history_limit:] if history_limit else []
        )
        return {
            "allowed": True,
            "answer": answer,
            "sources": [
                {"metadata": {k: chunk.get("metadata", {}).get(k)
                              for k in ("source_file", "page_number")}}
                for chunk in chunks
            ],
            "history": updated_history,
            "guardrail_decision": "ALLOW",
            "response_guardrail_decision": "ALLOW" if response_allowed else "BLOCK",
        }
    except Exception as error:
        print("[error] Chat request failed; see server log for details.")
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail="Chat temporarily unavailable.") from error
