# Triple-Hybrid RAG

Triple-Hybrid RAG is a Python 3.12 retrieval platform with a FastAPI dashboard. It combines lexical search, semantic vector search, and a Postgres-backed graph channel, then returns explainable results with provenance, citations, trace metadata, and policy checks.

## Capability Status

| Capability | Status | Default posture |
|------------|--------|-----------------|
| PostgreSQL 16 with pgvector | Required | Required for durable local and production deployments. |
| Lexical retrieval | Required | Enabled by default through Postgres full text search. |
| Semantic retrieval | Required | Enabled by default through the configured embedding provider and pgvector store. |
| Graph retrieval | Required | Uses the Postgres SQL graph store by default. PuppyGraph is not the active default. |
| Tenant policy, provenance, citations, traces | Required | Enforced at application boundaries. Live Postgres RLS also needs request-bound `app.tenant_id` on pooled sessions. |
| Dashboard RAG studio | Required | Exposes ingestion, retrieval, graph, provider, eval, trace, and feedback flows. |
| Object storage | Required in production | Production profile uses S3-compatible storage such as MinIO. Local unit tests don't require it. |
| HyDE, query expansion, SPLADE, multi-stage rerank, Self-RAG, Corrective RAG, Agentic RAG, web search, temporal memory, multimodal retrieval | Experimental | Disabled by default through the capability registry until feature flags, policy checks, and eval gates pass. |
| Qdrant, Weaviate, Neo4j, Graphiti, Mem0, Brave, Exa, Temporal, Langfuse | Optional or scaffold-only | Not required for local tests or default startup. Use only with explicit provider config and gate evidence. |
| Jina and other external model providers | Optional | Off unless configured with keys and allowed by tenant/provider policy. Sensitive collections stay local/no-network by default. |

## Quick Start

```bash
uv sync --group dev
docker compose up -d postgres
uv run pytest tests/test_docs_consistency.py -v
uv run python scripts/export_openapi.py --check
```

The local Compose profile starts only PostgreSQL with pgvector on host port `54332` and uses the named volume `triple-hybrid-rag-postgres-data`. If you need a bind mount for local debugging or backup tooling, opt in with the `local-bind` profile and `RAG_POSTGRES_DATA_DIR`.

## CLI And Dashboard

```bash
thr ingest <file_or_dir>
thr retrieve "what changed in the runbook?"
uv run thr-dashboard
```

The dashboard backend runs on port `8009`; the frontend runs on port `5173`. HTTPS is used when `dashboard/certs/key.pem` and `dashboard/certs/cert.pem` exist. The backend also exposes versioned contracts under `/v1/*` for documents, query, graphs, providers, evals, traces, and feedback.

## Architecture

The canonical path is:

1. Ingest source material into receipts, page artifacts, chunks, embeddings, candidate facts, and evidence links.
2. Retrieve through lexical, semantic, and SQL graph channels under tenant policy.
3. Fuse candidates, apply optional rerank and denoise steps, then pack context.
4. Return answer text, citations, provenance evidence, graph paths, channel counts, trace IDs, and verification status.
5. Persist redacted query traces and dashboard feedback for audit and evaluation.

See `docs/ARCHITECTURE.md` for details.

## Deployment Profiles

Local development uses `docker-compose.yml` with Postgres only. Production uses `infrastructure/kubernetes/production-blueprint.yaml`, which marks Postgres, MinIO, API, workers, dashboard, and OTel as required. Redis, Qdrant, Weaviate, Neo4j, Temporal, and Langfuse are optional services and must not be assumed present by tests or default docs.

See `docs/DEPLOYMENT_PROFILES.md` for backup, restore, reindex, reembed, and migration runbooks.

## Security And Provider Safety

Tenant isolation and provider policy are part of the API and retrieval service contract. The application denies unsafe provider endpoints, redacts secrets in readiness responses, blocks external providers for sensitive collections unless explicitly allowed, and keeps external web/model providers off by default.

User or maintainer approval is required for license risk, destructive migrations, external sensitive provider use, tenant/provenance failures, cost/security conflicts, or research behavior that conflicts with repository contracts. These triggers are recorded in `docs/ARCHITECTURE_DECISION_LEDGER.md`.

## Documentation

| Document | Purpose |
|----------|---------|
| `docs/ARCHITECTURE.md` | System architecture, security model, provider posture, eval gates, and migration rules. |
| `docs/ENHANCEMENT_GUIDE.md` | Feature matrix, gate process, and safe rollout guidance. |
| `docs/DEPLOYMENT_PROFILES.md` | Compose and Kubernetes profiles plus operational runbooks. |
| `docs/api-reference.md` | Dashboard `/v1/*` API contracts and schema examples. |
| `dashboard/README.md` | Dashboard setup, flows, troubleshooting, and API links. |

## Verification

```bash
uv run pytest tests/test_docs_consistency.py -v
uv run python scripts/export_openapi.py --check
uv run ruff check tests/test_docs_consistency.py scripts/export_openapi.py
```

Broader repository checks may include legacy lint or LSP noise. Use focused checks for files changed by a task, then widen only when the acceptance scope requires it.
