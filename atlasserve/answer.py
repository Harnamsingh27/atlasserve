from __future__ import annotations

from .config import LOW_CONFIDENCE_THRESHOLD
from .safety import redact_pii, validate_citation


def confidence_score(retrieval_score: float, rerank_score: float) -> float:
    return max(0.0, min(1.0, 0.45 * retrieval_score + 0.55 * rerank_score))


def concise_extract(text: str, max_words: int = 65) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(" ,;:") + "..."


def generate_grounded_answer(question: str, ranked_chunks: list[dict]) -> dict:
    if not ranked_chunks:
        return {
            "answer": "I could not find relevant context in the ingested documents.",
            "citations": [],
            "confidence": 0.0,
            "citation_valid": False,
        }

    best = ranked_chunks[0]
    redacted_text, pii_flags = redact_pii(best["text"])
    extract = concise_extract(redacted_text)
    answer = f"Based on {best['document_name']} chunk {best['chunk_id']}: {extract}"
    confidence = confidence_score(float(best.get("score", 0.0)), float(best.get("rerank_score", 0.0)))
    citation_valid = validate_citation(answer, redacted_text)
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        answer = "Low-confidence answer. " + answer
    return {
        "answer": answer,
        "citations": [
            {
                "document": best["document_name"],
                "chunk_id": best["chunk_id"],
                "chunk_index": best["chunk_index"],
            }
        ],
        "confidence": confidence,
        "citation_valid": citation_valid,
        "safety_flags": pii_flags,
    }
