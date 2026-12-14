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
from guardrails import BLOCK, clean_chunks, risky
from tracing import traced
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
    model: str, messages: list[dict[str, str]], max_tokens: int, *, account_id: str, token: str
) -> str:
    if not account_id or not token:
        raise ValueError(
            "Cloudflare account ID or inference token missing."
        )
    print(f"[inference] Calling Cloudflare model {model}.")
    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/{model}"
    )
    request = Request(
        endpoint,
        data=json.dumps(
            {"messages": messages, "max_tokens": max_tokens, "temperature": 0}
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=None) as response:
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


@traced("Cloudflare answer", "llm")
def _generate_answer(messages: list[dict[str, str]], max_tokens: int) -> str:
    return _cloudflare_completion(
        DEFAULT_CONFIG.answer_model, messages, max_tokens,
        account_id=DEFAULT_CONFIG.answer_account_id, token=DEFAULT_CONFIG.answer_token,
    )


@traced("Guardrail", "chain")
def _guardrail_check(text: str, *, stage: str) -> str:
    if not DEFAULT_CONFIG.guardrail_prompt.strip() or not text.strip() or risky(text):
        return "BLOCK"
    decision = _cloudflare_completion(
        DEFAULT_CONFIG.guardrail_model,
        [
            {"role": "system", "content": DEFAULT_CONFIG.guardrail_prompt},
            {"role": "user", "content": json.dumps(
                {"stage": stage, "message": text}, ensure_ascii=False
            )},
        ],
        max_tokens=16, account_id=DEFAULT_CONFIG.cloudflare_account_id,
        token=DEFAULT_CONFIG.cloudflare_api_token,
    ).strip().upper()
    valid = {"STUDY", "CAMPUS", "GREETING"} if stage == "user message" else {"ALLOW"}
    return decision if decision in valid else "BLOCK"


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
@traced("Search", "chain")
def search(request: SearchRequest) -> dict[str, Any]:
    """Return the closest indexed chunks for a caller such as a Claude app."""
    try:
        print("[search] Search request received.")
        if (request.source_file and risky(request.source_file)) or _guardrail_check(request.query, stage="user message") not in {"STUDY", "CAMPUS"}:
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
@traced("Chat", "chain")
def chat(request: ChatRequest) -> dict[str, Any]:
    """Check message safety, retrieve context, check the reply, and keep history."""
    print("[chat] Chat request received.")
    history_limit = DEFAULT_CONFIG.context_turns * 2
    history = [turn.model_dump() for turn in request.history]
    history = history[-history_limit:] if history_limit else []

    try:
        if not request.question.strip() or risky(request.question) or any(risky(t["content"]) for t in history):
            return {"allowed": False, "answer": BLOCK, "history": [],
                    "sources": [], "guardrail_decision": "BLOCK"}
        payload = json.dumps({"question": request.question, "history": history}, ensure_ascii=False)
        decision = _guardrail_check(payload, stage="user message")
        if decision == "BLOCK":
            return {"allowed": False, "answer": BLOCK, "history": [],
                    "sources": [], "guardrail_decision": "BLOCK"}
        if decision == "GREETING":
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
            }

        if not DEFAULT_CONFIG.system_prompt.strip():
            raise HTTPException(status_code=503, detail="Chat configuration incomplete.")
        chunks = []
        if decision == "CAMPUS":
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

        human_message = json.dumps({
            "question": request.question, "category": decision, "evidence": context_parts,
        }, ensure_ascii=False)
        messages = [
            {"role": "system", "content": DEFAULT_CONFIG.system_prompt},
            *history,
            {"role": "user", "content": human_message},
        ]
        raw = _generate_answer(messages, DEFAULT_CONFIG.answer_max_tokens)
        answer = _plain_text(raw)
        if not answer or risky(raw):
            answer = BLOCK
            chunks = []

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
        }
    except HTTPException:
        raise
    except Exception as error:
        print("[error] Chat request failed; see server log for details.")
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail="Chat temporarily unavailable.") from error
