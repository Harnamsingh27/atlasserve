from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable


SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(document_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieved_chunk_ids TEXT NOT NULL,
    rating INTEGER NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS active_learning_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    answer TEXT,
    retrieved_chunk_ids TEXT NOT NULL,
    reason TEXT NOT NULL,
    confidence REAL,
    processed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    confidence REAL NOT NULL,
    latency_ms REAL NOT NULL,
    safety_flags TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str | Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def upsert_document(conn: sqlite3.Connection, path: str, name: str, content_hash: str) -> int:
    conn.execute(
        "INSERT OR REPLACE INTO documents(path, name, content_hash) VALUES (?, ?, ?)",
        (path, name, content_hash),
    )
    row = conn.execute("SELECT id FROM documents WHERE path = ?", (path,)).fetchone()
    if row is None:
        raise RuntimeError("document upsert failed")
    conn.execute("DELETE FROM chunks WHERE document_id = ?", (row["id"],))
    return int(row["id"])


def insert_chunks(conn: sqlite3.Connection, document_id: int, chunks: Iterable[dict[str, Any]]) -> None:
    conn.executemany(
        "INSERT INTO chunks(document_id, chunk_index, text, metadata) VALUES (?, ?, ?, ?)",
        [
            (
                document_id,
                int(chunk["chunk_index"]),
                chunk["text"],
                json.dumps(chunk.get("metadata", {})),
            )
            for chunk in chunks
        ],
    )


def list_chunks(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT c.id, c.document_id, c.chunk_index, c.text, c.metadata, d.name AS document_name, d.path
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY c.id
        """
    ).fetchall()
    return [
        {
            "id": int(row["id"]),
            "document_id": int(row["document_id"]),
            "chunk_index": int(row["chunk_index"]),
            "text": row["text"],
            "metadata": json.loads(row["metadata"] or "{}"),
            "document_name": row["document_name"],
            "path": row["path"],
        }
        for row in rows
    ]


def get_chunk(conn: sqlite3.Connection, chunk_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT c.id, c.document_id, c.chunk_index, c.text, c.metadata, d.name AS document_name
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.id = ?
        """,
        (chunk_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "document_id": int(row["document_id"]),
        "chunk_index": int(row["chunk_index"]),
        "text": row["text"],
        "metadata": json.loads(row["metadata"] or "{}"),
        "document_name": row["document_name"],
    }


def count_rows(conn: sqlite3.Connection, table: str) -> int:
    if table not in {"documents", "chunks", "feedback", "active_learning_queue", "query_logs"}:
        raise ValueError(f"unsupported table: {table}")
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])
