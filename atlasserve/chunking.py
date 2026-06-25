from __future__ import annotations

import re
from dataclasses import dataclass

from .config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    text: str
    metadata: dict[str, int]


def normalize_text(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(
    text: str,
    chunk_size_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be non-negative and smaller than chunk_size_words")

    words = normalize_text(text).split()
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    index = 0
    step = chunk_size_words - overlap_words
    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunk_words = words[start:end]
        chunks.append(
            Chunk(
                chunk_index=index,
                text=" ".join(chunk_words),
                metadata={"start_word": start, "end_word": end},
            )
        )
        if end == len(words):
            break
        start += step
        index += 1
    return chunks
