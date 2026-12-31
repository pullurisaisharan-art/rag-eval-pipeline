# RAG Evaluation Pipeline

Deterministic evaluation harness for Retrieval-Augmented Generation (RAG) outputs, checking retrieval quality, groundedness, and latency budgets.

## Metrics
- **Recall@k:** Fraction of expected document IDs present in top-k retrieved results
- **Groundedness:** Token-normalized overlap between generated answer and retrieved context
- **Latency:** p95 latency checked against a configurable budget (`max_latency_ms`)

## Run Locally
PYTHONPATH=. pytest -v
PYTHONPATH=. python -m src.run_eval
