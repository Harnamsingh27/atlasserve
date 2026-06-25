from __future__ import annotations

import json
from pathlib import Path

from .active_learning import enqueue_example
from .config import DEFAULT_DB_PATH
from .db import connect, init_db


def log_feedback(
    query: str,
    answer: str,
    retrieved_chunk_ids: list[int],
    rating: int,
    comment: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    if rating not in {-1, 1}:
        raise ValueError("rating must be -1 or 1")
    init_db(db_path)
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO feedback(query, answer, retrieved_chunk_ids, rating, comment)
            VALUES (?, ?, ?, ?, ?)
            """,
            (query, answer, json.dumps(retrieved_chunk_ids), rating, comment),
        )
        feedback_id = int(cur.lastrowid)
    if rating < 0:
        enqueue_example(query, answer, retrieved_chunk_ids, "negative_feedback", None, db_path)
    return feedback_id
