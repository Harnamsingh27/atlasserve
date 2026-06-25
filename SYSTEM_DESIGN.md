# AtlasServe System Design

## Architecture

AtlasServe is a local document intelligence platform built around a small FastAPI service, SQLite storage, TF-IDF retrieval, and a lightweight TensorFlow reranker. The design demonstrates production ML concepts without requiring paid APIs or external infrastructure.

```text
Documents -> Ingest -> Chunk -> SQLite
                             |
Question -> Safety -> Retrieve -> Rerank -> Extractive Answer -> Validate Citation
                             |                         |
                             v                         v
                       Query Metrics              Feedback Logs
                                                       |
                                                       v
                                             Active Learning Queue
```

## Data Flow

1. Local `.txt` and `.md` files are discovered from a document directory.
2. Each document is normalized and split into overlapping word chunks.
3. Document metadata and chunks are stored in SQLite.
4. A query passes safety checks and PII redaction.
5. TF-IDF retrieval returns the top candidate chunks.
6. The TensorFlow reranker scores engineered query/chunk features.
7. The answer layer returns a concise extract from the best chunk with a citation.
8. Query metrics, feedback, and low-confidence examples are persisted.

## Model Serving Design

The reranker is a small TensorFlow neural network over six features: TF-IDF cosine score, query-token overlap, chunk-token coverage, normalized query length, normalized chunk length, and exact keyword match ratio.

Training uses synthetic positives from the ingested corpus and negatives from unrelated chunks. This keeps the project runnable locally while showing the mechanics of model training, packaging, inference, and evaluation.

The model is saved in two forms:

* `outputs/reranker/keras_model.keras` for local FastAPI inference.
* `outputs/saved_model` or `outputs/saved_model/1` for TensorFlow SavedModel and TensorFlow Serving compatibility.

The FastAPI app uses the local Keras path by default. Docker Compose includes an optional TensorFlow Serving service for demonstrating a production-style serving boundary.

## Safety And Reliability Layer

Safety is deliberately simple and transparent:

* Email, phone number, and SIN/SSN-like patterns are redacted.
* Prompt-injection patterns are blocked before retrieval.
* Answers are generated only from retrieved chunks.
* Citation validation checks that answer terms are supported by the cited chunk.
* Confidence combines retrieval and reranker scores.
* Low-confidence responses are marked and routed to active learning.

These checks are not a substitute for enterprise policy enforcement, but they demonstrate the reliability controls expected in applied NLP systems.

## Active Learning Loop

AtlasServe stores user feedback in SQLite. Negative feedback automatically creates an active learning item. Low-confidence answers are also queued. A future retraining process can review this table, label examples, and add hard negatives or corrected positives to the reranker training set.

```text
User Query -> Answer -> Feedback
                    |      |
                    |      v
                    |  Negative Rating
                    v      |
              Low Confidence
                    |
                    v
          active_learning_queue
```

## Monitoring

The `/metrics` endpoint reports document count, chunk count, query count, feedback count, active learning queue size, and average query latency. Query logs include confidence, latency, and safety flags, which are enough for lightweight local monitoring and debugging.

## Limitations

* TF-IDF retrieval is lexical and may miss semantic matches.
* The reranker is feature-based rather than a full Transformer cross-encoder.
* Synthetic training data is useful for demonstration but not a replacement for labeled relevance data.
* Extractive answers are grounded but less fluent than generative LLM answers.
* Regex safety filters are easy to inspect but incomplete.
* SQLite is appropriate for local development, not large-scale concurrent workloads.

## Future Work

* Add sentence-transformer embeddings as an optional retrieval backend.
* Add labeled relevance data and hard-negative mining.
* Route local API inference through TensorFlow Serving over REST.
* Add richer observability with structured logs and latency histograms.
* Add document deletion, reindexing, and versioned corpus snapshots.
* Replace the feature reranker with a compact cross-encoder when runtime constraints allow it.
