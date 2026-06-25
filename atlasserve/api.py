from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .active_learning import maybe_enqueue_low_confidence
from .answer import generate_grounded_answer
from .config import DEFAULT_DB_PATH, DEFAULT_MODEL_DIR, DEFAULT_TOP_K
from .db import init_db
from .feedback import log_feedback
from .ingest import ingest_directory
from .metrics import collect_metrics, log_query
from .reranker import LocalReranker
from .retrieval import TfidfRetriever
from .safety import check_query_safety


DB_PATH = Path(os.getenv("ATLASSERVE_DB", str(DEFAULT_DB_PATH)))
MODEL_DIR = Path(os.getenv("ATLASSERVE_MODEL_DIR", str(DEFAULT_MODEL_DIR)))

app = FastAPI(title="AtlasServe", version="0.1.0")
retriever: TfidfRetriever | None = None
reranker: LocalReranker | None = None


class IngestRequest(BaseModel):
    docs_path: str = Field(default="data/docs")


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)


class FeedbackRequest(BaseModel):
    query: str
    answer: str
    retrieved_chunk_ids: list[int]
    rating: int = Field(description="1 for thumbs up, -1 for thumbs down")
    comment: str | None = None


def get_retriever() -> TfidfRetriever:
    global retriever
    if retriever is None:
        retriever = TfidfRetriever(DB_PATH)
    return retriever


def get_reranker() -> LocalReranker | None:
    global reranker
    if reranker is None and (MODEL_DIR / "keras_model.keras").exists():
        reranker = LocalReranker(MODEL_DIR)
    return reranker


@app.on_event("startup")
def startup() -> None:
    init_db(DB_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "db": str(DB_PATH), "reranker_loaded": (MODEL_DIR / "keras_model.keras").exists()}


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    result = ingest_directory(request.docs_path, DB_PATH)
    global retriever
    retriever = TfidfRetriever(DB_PATH)
    return result


@app.post("/query")
def query(request: QueryRequest) -> dict:
    start = time.perf_counter()
    safety = check_query_safety(request.question)
    if not safety.allowed:
        return {"answer": "Request blocked by safety checks.", "citations": [], "confidence": 0.0, "safety_flags": safety.flags}

    results = get_retriever().search(safety.sanitized_text, request.top_k)
    model = get_reranker()
    if model:
        ranked = model.rerank(safety.sanitized_text, results)
    else:
        ranked = []
        for result in results:
            item = result.__dict__.copy()
            item["rerank_score"] = result.score
            ranked.append(item)
    payload = generate_grounded_answer(safety.sanitized_text, ranked)
    retrieved_ids = [int(item["chunk_id"]) for item in ranked]
    flags = safety.flags + payload.get("safety_flags", [])
    latency_ms = (time.perf_counter() - start) * 1000
    log_query(DB_PATH, request.question, payload["answer"], payload["confidence"], latency_ms, flags)
    maybe_enqueue_low_confidence(request.question, payload["answer"], retrieved_ids, payload["confidence"], DB_PATH)
    payload.update({"retrieved_chunks": ranked, "safety_flags": flags, "latency_ms": latency_ms})
    return payload


@app.post("/feedback")
def feedback(request: FeedbackRequest) -> dict:
    feedback_id = log_feedback(
        request.query,
        request.answer,
        request.retrieved_chunk_ids,
        request.rating,
        request.comment,
        DB_PATH,
    )
    return {"feedback_id": feedback_id, "queued_for_active_learning": request.rating < 0}


@app.get("/metrics")
def metrics() -> dict:
    return collect_metrics(DB_PATH)
