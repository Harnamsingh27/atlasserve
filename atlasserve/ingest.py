from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .chunking import split_into_chunks
from .config import DEFAULT_DB_PATH
from .db import connect, init_db, insert_chunks, upsert_document


SUPPORTED_SUFFIXES = {".txt", ".md"}


def file_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def discover_files(docs_dir: str | Path) -> list[Path]:
    root = Path(docs_dir)
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in SUPPORTED_SUFFIXES)


def ingest_directory(docs_dir: str | Path, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, int]:
    init_db(db_path)
    files = discover_files(docs_dir)
    doc_count = 0
    chunk_count = 0
    with connect(db_path) as conn:
        for path in files:
            text = path.read_text(encoding="utf-8")
            chunks = split_into_chunks(text)
            doc_id = upsert_document(conn, str(path), path.name, file_hash(text))
            insert_chunks(
                conn,
                doc_id,
                [
                    {"chunk_index": chunk.chunk_index, "text": chunk.text, "metadata": chunk.metadata}
                    for chunk in chunks
                ],
            )
            doc_count += 1
            chunk_count += len(chunks)
    return {"documents": doc_count, "chunks": chunk_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local .txt and .md documents into SQLite.")
    parser.add_argument("--docs", required=True, help="Directory containing .txt/.md files")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path")
    args = parser.parse_args()
    result = ingest_directory(args.docs, args.db)
    print(f"Ingested {result['documents']} documents and {result['chunks']} chunks into {args.db}")


if __name__ == "__main__":
    main()
