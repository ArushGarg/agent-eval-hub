# Agent Eval Hub

**RAG + Tool-Calling Support Agent, Human Review Queue, Signed Webhooks & Automated AI Evaluation Suite** built in **Python** with **SQLite** and **Docker**.

Zero third-party dependencies required to run offline and test every component deterministically.

## Features

- **Document Retrieval (RAG):** Built-in TF-IDF / cosine similarity retriever returning ranked source citations (`doc_id`, `title`, `score`, `snippet`).
- **Tool Calling & Structured Outputs:** Typed tools (`lookup_order`, `check_refund_eligibility`) with strict runtime JSON schema validation (`answer`, `citations`, `tool_calls`, `confidence`, `proposed_action`, `needs_review`).
- **Human-in-the-Loop Action Review Queue:** High-value refunds (`> 5000 INR`) and delayed shipment escalations are persisted as `PENDING` in SQLite for manual approval/rejection.
- **HMAC-SHA256 Signed Webhooks:** Approving or rejecting a pending agent action emits a cryptographically signed webhook event recorded in `webhook_events`.
- **Automated AI Evaluation Suite (`evals/`):** Golden test cases measure **schema validity**, **retrieval hit@2**, **tool-call accuracy**, **action routing**, **review-flag accuracy**, and **per-case latency**.
- **Containerized:** Includes a `Dockerfile` that runs tests at build time and executes the evaluation suite.

## Quick Start

```bash
python -m unittest discover -s tests -v
python main.py eval
python main.py ask "Please process a refund for order ORD-1002"
python main.py queue
python main.py decide 1 approve --note "Verified by finance"
python main.py webhooks
```
