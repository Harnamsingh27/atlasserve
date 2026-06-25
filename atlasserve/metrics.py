from __future__ import annotations

import json
from pathlib import Path

from .config import DEFAULT_DB_PATH
from .db import connect, count_rows, init_db


def log_query(db_path: str | Path, query: str, answer: str, confidence: float, latency_ms: float, flags: list[str]) -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO query_logs(query, answer, confidence, latency_ms, safety_flags)
            VALUES (?, ?, ?, ?, ?)
            """,
            (query, answer, confidence, latency_ms, json.dumps(flags)),
        )


def collect_metrics(db_path: str | Path = DEFAULT_DB_PATH) -> dict:
    init_db(db_path)
    with connect(db_path) as conn:
        latencies = [float(row["latency_ms"]) for row in conn.execute("SELECT latency_ms FROM query_logs").fetchall()]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        return {
            "documents": count_rows(conn, "documents"),
            "chunks": count_rows(conn, "chunks"),
            "queries": count_rows(conn, "query_logs"),
            "feedback": count_rows(conn, "feedback"),
            "active_learning_items": count_rows(conn, "active_learning_queue"),
            "avg_query_latency_ms": avg_latency,
        }
