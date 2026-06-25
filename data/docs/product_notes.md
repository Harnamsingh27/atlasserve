# Product Notes

AtlasServe is a lightweight document intelligence platform for local experimentation. It ingests Markdown and text documents, splits them into chunks, retrieves relevant context with TF-IDF, reranks candidate chunks, and produces grounded extractive answers.

The product intentionally avoids paid external language model APIs. Answer generation is template based: the service returns a concise extract from the best supported chunk and attaches citations with the document name and chunk id.

The platform includes evaluation scripts for retrieval recall, synthetic reranker accuracy, and safety checks. Benchmarking reports p50 and p95 latency for both local Keras inference and TensorFlow SavedModel inference.

User feedback is stored in SQLite. Negative ratings and low-confidence answers are routed into an active learning queue for future review and retraining.
