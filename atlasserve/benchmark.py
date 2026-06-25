from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import DEFAULT_MODEL_DIR, DEFAULT_SAVED_MODEL_DIR
from .reranker import LocalReranker


def percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {"p50_ms": statistics.median(ordered), "p95_ms": ordered[p95_idx], "mean_ms": statistics.mean(ordered)}


def benchmark_local(model_dir: str | Path, iterations: int) -> dict:
    model = LocalReranker(model_dir)
    features = np.random.random((1, 6)).astype(np.float32)
    model.score_features(features)
    latencies = []
    for _ in range(iterations):
        start = time.perf_counter()
        model.score_features(features)
        latencies.append((time.perf_counter() - start) * 1000)
    return percentiles(latencies)


def benchmark_savedmodel(model_dir: str | Path, iterations: int) -> dict:
    loaded = tf.saved_model.load(str(model_dir))
    infer = loaded.signatures["serving_default"]
    features = tf.constant(np.random.random((1, 6)).astype(np.float32))
    infer(features=features)
    latencies = []
    for _ in range(iterations):
        start = time.perf_counter()
        infer(features=features)
        latencies.append((time.perf_counter() - start) * 1000)
    return percentiles(latencies)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local Keras and SavedModel reranker inference.")
    parser.add_argument("--keras-model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_SAVED_MODEL_DIR), help="SavedModel directory")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    result = {
        "local_keras": benchmark_local(args.keras_model_dir, args.iterations),
        "saved_model": benchmark_savedmodel(args.model_dir, args.iterations),
        "tf_serving_note": "Run docker compose up tf-serving after exporting to outputs/saved_model/1.",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
