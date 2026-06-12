# Problems

## 2026-04-28 Task: session-start
- No blockers yet.


## 2026-04-28 Task 7: Task 7 smoke coverage blocked by service dependency
- End-to-end CLI smoke `uv run thr ingest README.md` requires local Visual RAG service on `localhost:8000` for embeddings.
- Current environment lacks this service, so smoke command fails; captured as `task-7-ingestion-smoke.txt` for deterministic evidence.
- This is operational/environmental, not a code-path regression in canonical ingestion routing.
