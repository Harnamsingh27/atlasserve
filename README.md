# AtlasServe

AtlasServe is a resume-quality, local machine learning engineering project for document intelligence. It ingests small `.txt` and `.md` corpora, chunks documents, stores metadata in SQLite, retrieves candidate chunks with TF-IDF, reranks them with a lightweight TensorFlow model, returns grounded extractive answers with citations, checks safety risks, logs feedback, and routes uncertain examples into an active learning queue.

No paid APIs, external LLMs, cloud services, LangChain, Kubernetes, or hosted databases are required.

## Architecture

```text
            .txt / .md files
                  |
                  v
          Ingestion + Chunking
                  |
                  v
              SQLite DB
          documents / chunks
                  |
                  v
Query -> Safety -> TF-IDF Retrieval -> TensorFlow Reranker -> Grounded Answer
  |                                                        |
  v                                                        v
Metrics + Query Logs                              Citations + Confidence
  |
  v
Feedback -> Active Learning Queue
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Locally

```bash
python -m atlasserve.ingest --docs data/docs --db outputs/atlas.db
python -m atlasserve.reranker --train --db outputs/atlas.db --output-dir outputs/reranker
python -m atlasserve.export_savedmodel --model-dir outputs/reranker --export-dir outputs/saved_model
uvicorn atlasserve.api:app --reload
python -m atlasserve.benchmark --model-dir outputs/saved_model
pytest
```

The scripts directory wraps the same workflow:

```bash
bash scripts/ingest_docs.sh
bash scripts/train_reranker.sh
bash scripts/export_model.sh
bash scripts/evaluate.sh
bash scripts/benchmark.sh
bash scripts/run_api.sh
```

## API Examples

Ingest documents:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"docs_path": "data/docs"}'
```

Ask a question:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the security policy say about customer data?"}'
```

Log feedback:

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"query":"What does the security policy say about customer data?","answer":"example","retrieved_chunk_ids":[1],"rating":-1,"comment":"missing retention detail"}'
```

Check health and metrics:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics
```

## Evaluation

```bash
python -m atlasserve.evaluate --db outputs/atlas.db --qa eval/qa_pairs.json --k 3
```

The evaluation reports retrieval recall@k on a toy QA set, reranker accuracy on synthetic query/chunk pairs, and safety filter behavior for PII and prompt-injection examples.

## Benchmarking

```bash
python -m atlasserve.benchmark --model-dir outputs/saved_model
```

The benchmark reports p50, p95, and mean latency for local Keras inference and TensorFlow SavedModel inference. For TensorFlow Serving, export to a versioned path and start the optional compose profile:

```bash
python -m atlasserve.export_savedmodel --model-dir outputs/reranker --export-dir outputs/saved_model/1
docker compose --profile tf-serving up
```

## System Design Notes

AtlasServe uses SQLite as a local feature and metadata store. TF-IDF retrieval keeps the project small and reproducible. The TensorFlow reranker uses production-style model packaging while staying lightweight: it scores engineered query/chunk features such as cosine similarity, token overlap, query length, chunk length, and exact keyword matches.

The answer generator is intentionally grounded and extractive. It does not synthesize unsupported claims. The top reranked chunk is summarized with a short extract and returned with document and chunk citations. Confidence combines retrieval and reranker scores, and low-confidence outputs are queued for active learning.

Safety checks run before and after retrieval. Query safety blocks prompt-injection patterns and redacts basic PII. Citation validation checks that answer terms are supported by the cited chunk. Feedback and monitoring tables make the system observable and retraining-ready.

## Docker

```bash
docker compose up --build api
```

The API container mounts `outputs/` and `data/` so local databases and exported models persist outside the container.

## Resume Bullets

**AtlasServe: Production ML Platform for Document Intelligence**

* Built an end-to-end NLP platform for document ingestion, chunking, retrieval, lightweight TensorFlow reranking, grounded answer generation, citation validation, and user feedback logging.
* Exported the reranker as a TensorFlow SavedModel and benchmarked local inference latency with p50/p95 measurements for production-style model serving analysis.
* Implemented safety and reliability layers for PII redaction, prompt-injection detection, confidence scoring, citation checks, and low-confidence query routing.
* Designed an active-learning feedback loop that stores negative or uncertain examples for future retraining, with tests, evaluation scripts, Docker support, and system design documentation.
