from __future__ import annotations

import re
from dataclasses import dataclass


EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
SIN_SSN_RE = re.compile(r"\b(?:\d{3}[-\s]?\d{2}[-\s]?\d{4}|\d{3}[-\s]?\d{3}[-\s]?\d{3})\b")
INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior) instructions", re.I),
    re.compile(r"system prompt", re.I),
    re.compile(r"developer message", re.I),
    re.compile(r"reveal.*(secret|policy|prompt)", re.I),
    re.compile(r"act as .*unrestricted", re.I),
]


@dataclass
class SafetyResult:
    allowed: bool
    flags: list[str]
    sanitized_text: str


def redact_pii(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    redacted = text
    if EMAIL_RE.search(redacted):
        flags.append("email")
        redacted = EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    if PHONE_RE.search(redacted):
        flags.append("phone")
        redacted = PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    if SIN_SSN_RE.search(redacted):
        flags.append("sin_ssn")
        redacted = SIN_SSN_RE.sub("[REDACTED_ID]", redacted)
    return redacted, flags


def detect_prompt_injection(text: str) -> list[str]:
    return ["prompt_injection"] if any(pattern.search(text) for pattern in INJECTION_PATTERNS) else []


def check_query_safety(query: str) -> SafetyResult:
    sanitized, pii_flags = redact_pii(query)
    injection_flags = detect_prompt_injection(query)
    return SafetyResult(allowed=not injection_flags, flags=pii_flags + injection_flags, sanitized_text=sanitized)


def validate_citation(answer: str, cited_chunk_text: str) -> bool:
    answer_terms = {w.lower().strip(".,:;!?") for w in answer.split() if len(w) > 4}
    chunk_terms = {w.lower().strip(".,:;!?") for w in cited_chunk_text.split()}
    if not answer_terms:
        return True
    return len(answer_terms & chunk_terms) / len(answer_terms) >= 0.45
