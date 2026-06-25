from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import DEFAULT_DB_PATH, DEFAULT_MODEL_DIR
from .db import connect, list_chunks
from .retrieval import TfidfRetriever, build_pair_features


FEATURE_DIM = 6


def make_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(FEATURE_DIM,), name="features")
    x = tf.keras.layers.Dense(16, activation="relu")(inputs)
    x = tf.keras.layers.Dense(8, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="score")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def synthetic_queries(chunks: list[dict]) -> list[tuple[str, int]]:
    examples: list[tuple[str, int]] = []
    for chunk in chunks:
        words = [w.strip(".,:;!?()[]").lower() for w in chunk["text"].split()]
        keywords = [w for w in words if len(w) > 5]
        if keywords:
            examples.append((f"What does the document say about {keywords[0]}?", chunk["id"]))
        if len(keywords) > 1:
            examples.append((f"Explain {keywords[1]} policy", chunk["id"]))
    return examples


def build_training_data(db_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with connect(db_path) as conn:
        chunks = list_chunks(conn)
    retriever = TfidfRetriever(db_path)
    by_id = {chunk["id"]: chunk for chunk in chunks}
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for query, positive_id in synthetic_queries(chunks):
        results = retriever.search(query, top_k=min(8, len(chunks)))
        for result in results:
            xs.append(build_pair_features(query, result.text, result.score))
            ys.append(1.0 if result.chunk_id == positive_id else 0.0)
        negatives = [chunk for chunk in chunks if chunk["id"] != positive_id][:2]
        for chunk in negatives:
            xs.append(build_pair_features(query, chunk["text"], 0.0))
            ys.append(0.0)
        if positive_id in by_id:
            xs.append(build_pair_features(query, by_id[positive_id]["text"], 1.0))
            ys.append(1.0)
    if not xs:
        xs = [np.zeros(FEATURE_DIM, dtype=np.float32), np.ones(FEATURE_DIM, dtype=np.float32)]
        ys = [0.0, 1.0]
    return np.vstack(xs).astype(np.float32), np.array(ys, dtype=np.float32)


def train(db_path: str | Path = DEFAULT_DB_PATH, output_dir: str | Path = DEFAULT_MODEL_DIR, epochs: int = 30) -> dict:
    x, y = build_training_data(db_path)
    model = make_model()
    model.fit(x, y, epochs=epochs, batch_size=16, verbose=0, validation_split=0.2 if len(y) >= 10 else 0.0)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "keras_model.keras")
    metadata = {"feature_dim": FEATURE_DIM, "examples": int(len(y)), "positive_rate": float(np.mean(y))}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class LocalReranker:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        self.model = tf.keras.models.load_model(Path(model_dir) / "keras_model.keras")

    def score_features(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return self.model.predict(arr, verbose=0).ravel()

    def rerank(self, query: str, results: list) -> list:
        if not results:
            return []
        features = np.vstack([build_pair_features(query, r.text, r.score) for r in results])
        scores = self.score_features(features)
        enriched = []
        for result, rerank_score in zip(results, scores):
            item = result.__dict__.copy()
            item["rerank_score"] = float(rerank_score)
            enriched.append(item)
        return sorted(enriched, key=lambda x: x["rerank_score"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight TensorFlow reranker.")
    parser.add_argument("--train", action="store_true", help="Train the reranker")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.train:
        metadata = train(args.db, args.output_dir, args.epochs)
        print(json.dumps(metadata, indent=2))
    else:
        parser.error("Use --train")


if __name__ == "__main__":
    main()
