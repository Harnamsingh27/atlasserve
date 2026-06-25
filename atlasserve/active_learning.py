from __future__ import annotations

import json
from pathlib import Path

from .config import DEFAULT_DB_PATH, LOW_CONFIDENCE_THRESHOLD
from .db import connect, init_db


def enqueue_example(
    query: str,
    answer: str | None,
    retrieved_chunk_ids: list[int],
    reason: str,
    confidence: float | None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO active_learning_queue(query, answer, retrieved_chunk_ids, reason, confidence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (query, answer, json.dumps(retrieved_chunk_ids), reason, confidence),
        )
        return int(cur.lastrowid)


def maybe_enqueue_low_confidence(
    query: str,
    answer: str,
    retrieved_chunk_ids: list[int],
    confidence: float,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int | None:
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return enqueue_example(query, answer, retrieved_chunk_ids, "low_confidence", confidence, db_path)
    return None
