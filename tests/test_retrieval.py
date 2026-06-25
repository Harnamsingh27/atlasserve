from pathlib import Path

from atlasserve.ingest import ingest_directory
from atlasserve.retrieval import TfidfRetriever


def test_retrieval_finds_relevant_chunk(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "security.md").write_text("Customer data is confidential and must be redacted.", encoding="utf-8")
    (docs / "lunch.md").write_text("The lunch menu includes soup and salad.", encoding="utf-8")
    db_path = tmp_path / "atlas.db"
    ingest_directory(docs, db_path)

    results = TfidfRetriever(db_path).search("How is customer data handled?", top_k=1)

    assert results
    assert results[0].document_name == "security.md"
