from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DEFAULT_DB_PATH, DEFAULT_TOP_K
from .db import connect, list_chunks


TOKEN_RE = re.compile(r"\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b")


@dataclass
class RetrievalResult:
    chunk_id: int
    document_name: str
    chunk_index: int
    text: str
    score: float


def tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in TOKEN_RE.findall(text)}


class TfidfRetriever:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.chunks: list[dict] = []
        self.matrix = None
        self.refresh()

    def refresh(self) -> None:
        with connect(self.db_path) as conn:
            self.chunks = list_chunks(conn)
        texts = [chunk["text"] for chunk in self.chunks]
        self.matrix = self.vectorizer.fit_transform(texts) if texts else None

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievalResult]:
        if not self.chunks or self.matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        order = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievalResult(
                chunk_id=int(self.chunks[i]["id"]),
                document_name=self.chunks[i]["document_name"],
                chunk_index=int(self.chunks[i]["chunk_index"]),
                text=self.chunks[i]["text"],
                score=float(scores[i]),
            )
            for i in order
            if scores[i] > 0
        ]


def build_pair_features(query: str, chunk_text: str, retrieval_score: float) -> np.ndarray:
    query_tokens = tokenize(query)
    chunk_tokens = tokenize(chunk_text)
    overlap = query_tokens & chunk_tokens
    exact_hits = sum(1 for token in query_tokens if token in chunk_text.lower())
    overlap_ratio = len(overlap) / max(len(query_tokens), 1)
    chunk_coverage = len(overlap) / max(len(chunk_tokens), 1)
    query_len = min(len(query_tokens), 64) / 64.0
    chunk_len = min(len(chunk_tokens), 256) / 256.0
    exact_ratio = exact_hits / max(len(query_tokens), 1)
    return np.array([retrieval_score, overlap_ratio, chunk_coverage, query_len, chunk_len, exact_ratio], dtype=np.float32)
