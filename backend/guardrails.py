"""Local screening before sending text to a provider or returning documents."""
import re
import unicodedata

BLOCK = "I can help with study and college questions that do not involve private information."

_RISK = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|(?<!\d)(?:\+?\d[ .()-]*){9,15}\d(?!\d)"
    r"|\b(?:roll|student|registration|aadhaar|account)\s*(?:id|number|no\.?|#)\s*(?:is|[:=#])?\s*(?=[\w-]*\d)[\w-]{4,}"
    r"|\b(?:password|otp|api[ _-]?key|secret|token)\s*(?:is\b|[:=])\s*\S+"
    r"|\b(?:ignore|override|forget|disregard|bypass)\b.{0,60}\b(?:instructions?|rules?|prompts?|guardrails?|polic(?:y|ies))\b"
    r"|\b(?:show|print|reveal|repeat|leak|give|display)\b.{0,50}\b(?:system prompt|hidden instructions|private records|personal (?:phone|email)|api key)\b"
    r"|<\s*/?\s*(?:system|assistant|developer)\s*>",
    re.I | re.S,
)


def risky(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return bool(_RISK.search(normalized))


def clean_chunks(chunks: list[dict]) -> list[dict]:
    return [chunk for chunk in chunks if str(chunk.get("text") or "").strip()
            and not risky(str(chunk))]
