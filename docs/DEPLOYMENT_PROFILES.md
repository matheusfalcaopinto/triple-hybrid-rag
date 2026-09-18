# Deployment Profiles

Triple-Hybrid RAG has two documented deployment profiles: local Compose for development and a production Kubernetes blueprint. PostgreSQL with pgvector is the durable baseline in both profiles.

## Local Compose Profile

Use the default local profile for unit development and dashboard smoke testing:

```bash
docker compose up -d postgres
```

The default Compose file starts only PostgreSQL with pgvector on host port `54332`. It uses the named volume `triple-hybrid-rag-postgres-data`, so it doesn't require a machine-specific bind mount.

Use the opt-in bind profile only when local backup or debugging tooling needs a host path:

```bash
RAG_POSTGRES_DATA_DIR=/path/to/postgres docker compose --profile local-bind up -d postgres-bind
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `POSTGRES_USER` | `postgres` | Local database user. |
| `POSTGRES_PASSWORD` | `postgres` | Local database password. |
| `POSTGRES_DB` | `rag_db` | Local database name. |
| `POSTGRES_PORT` | `54332` | Host port mapped to container port `5432`. |
| `RAG_POSTGRES_DATA_DIR` | `./data/postgres` | Bind path used only by the `local-bind` profile. |

## Production Kubernetes Blueprint

Production manifests live in `infrastructure/kubernetes/production-blueprint.yaml`. They are provider-neutral blueprints, not a cloud installer. Replace placeholder images, secrets, ingress, storage classes, and resource requests before use.

| Service | Required | Kubernetes kind | Notes |
|---------|----------|-----------------|-------|
| Postgres + pgvector | Yes | `StatefulSet` and `Service` | Durable retrieval, provenance, tenant, workflow, trace, and SQL graph baseline. |
| Object storage / MinIO | Yes | `StatefulSet` and `Service` | S3-compatible receipt and artifact storage. Managed S3-compatible storage can replace it. |
| API | Yes | `Deployment` and `Service` | FastAPI dashboard and retrieval API. |
| Workers | Yes | `Deployment` | Ingestion, embedding, workflow, promotion, reindex, and repair execution. |
| Dashboard | Yes | `Deployment` and `Service` | Web dashboard served separately from the API. |
| OTel collector | Yes | `Deployment` and `Service` | Baseline trace, metric, and log export point. Kubernetes service name: `otel-collector`. |
| Redis/cache | No | `Deployment` and `Service` | Optional distributed cache. |
| Qdrant | No | `Deployment` and `Service` | Optional vector-store experiment. |
| Weaviate | No | `Deployment` and `Service` | Optional vector-store experiment. |
| Neo4j | No | `Deployment` and `Service` | Optional graph backend. Postgres SQL graph remains the default. |
| Temporal | No | `Deployment` and `Service` | Optional workflow backend. Postgres workflows remain the baseline. |
| Langfuse | No | `Deployment` and `Service` | Optional LLM observability product. OTel remains the required baseline. |

Optional deployments carry `triple-hybrid-rag.io/optional: "true"` labels. Required deployments carry `triple-hybrid-rag.io/required: "true"` labels. Tests and normal local startup must not require optional services.

## Required Production Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `DATABASE_URL` | Yes | PostgreSQL connection string for API, workers, traces, provenance, and workflow jobs. |
| `RAG_DEFAULT_TENANT_ID` | Yes | Default tenant for single-tenant deployments and bootstrap jobs. |
| `RAG_TENANT_ISOLATION_ENABLED` | Yes | Keeps tenant policy checks enabled at application boundaries. |
| `RAG_REQUIRE_TENANT_CONTEXT` | Yes | Requires request or job tenant context before tenant data access. |
| `RAG_PROVENANCE_ENABLED` | Yes | Enables receipts, evidence, citations, and trace lineage. |
| `RAG_OBJECT_STORAGE_PROVIDER` | Yes | `s3` for MinIO or another S3-compatible endpoint. |
| `RAG_OBJECT_STORAGE_BUCKET` | Yes | Bucket for source receipts and artifacts. |
| `S3_ENDPOINT_URL` | Yes | MinIO or S3-compatible endpoint URL. |
| `RAG_WORKFLOW_BACKEND` | Yes | `postgres` by default. Set `temporal` only when Temporal is deployed. |
| `RAG_METRICS_ENABLED` | Yes | Enables metrics emission. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Yes | OTel collector endpoint. |
| `RAG_QUERY_TRACE_ENABLED` | Yes | Enables redacted query trace emission. |
| `RAG_REDACT_OBSERVABILITY` | Yes | Keeps raw prompts, documents, URLs, and credentials out of telemetry. |

## Optional Variables

| Variable | Default | Use only when |
|----------|---------|---------------|
| `RAG_EMBEDDING_CACHE_BACKEND` | `memory` | Set to `redis` when Redis is deployed. |
| `RAG_VECTOR_STORE_PROVIDER` | `postgres` | Set to `qdrant` or `weaviate` after endpoints and eval gates pass. |
| `RAG_GRAPH_STORE_PROVIDER` | `postgres` | Set to `neo4j` only when Neo4j is deployed and evaluated. |
| `LANGFUSE_HOST` | unset | Set when Langfuse is deployed and approved. |

## Operational Topics

Provider Matrix: PostgreSQL/pgvector and SQL graph are the required baseline.
Qdrant, Weaviate, Neo4j, Graphiti, Mem0, Brave, Exa, Temporal, and Langfuse are
external providers: optional, scaffold-only, or deployment-optional unless
configured and eval gates are passing. PuppyGraph is not the active default.

Security Model: tenant isolation, provenance, citation evidence, secret redaction,
sensitive collections, and no-network local defaults are release constraints.
User intervention is required for license or provenance risk, external provider use for sensitive data, destructive migrations, any tenant or provenance failure, and latency, cost, or security conflicts.

Runtime Budgets: live provider calls, OCR, reranking, analytics, and background
jobs must respect configured runtime budget limits before they are enabled outside
targeted validation.

Eval Gate: advanced features such as HyDE, query expansion, SPLADE, multi-stage
rerank, Self-RAG, Corrective RAG, Agentic RAG, web search, temporal memory, and
multimodal retrieval are disabled by default or gated. Importable code does not
mean enabled production behavior.

Migration, Backup Runbook, Restore Runbook, Reindex Runbook, Reembed Runbook,
User-Decision Triggers, and Troubleshooting are documented below for Beta
operation.

## Backup Runbook

1. Pause ingestion workers or drain queues so receipts, chunks, embeddings, and object artifacts are stable.
2. Back up Postgres with `pg_dump` or a storage snapshot that includes all `rag_*` tables, tenant tables, workflow jobs, traces, and feedback.
3. Back up object storage for receipt bytes, page artifacts, chunk artifacts, benchmark outputs, and evidence exports.
4. Record config, image tags, schema revision, provider settings, and eval gate state with the backup.
5. Resume workers only after backup success is logged.

## Restore Runbook

1. Restore into an isolated namespace or local database first.
2. Restore object storage before running retrieval so receipt and artifact refs resolve.
3. Run schema migrations or dashboard idempotent schema setup before traffic.
4. Run docs/API checks, provider readiness checks, and a no-network retrieval smoke test.
5. Promote the restored environment only after tenant isolation, provenance, and citation traces are verified.

## Reindex Runbook

Use reindex when schema, indexes, graph projections, or retrieval indexes change without changing embedding model identity or dimensions.

1. Snapshot Postgres and object storage.
2. Disable optional experimental providers that aren't part of the reindex target.
3. Rebuild Postgres indexes and graph projections through worker jobs or migration scripts.
4. Run retrieval eval gates and compare channel counts, citations, and trace metadata.
5. Roll back by restoring the snapshot if eval gates fail.

## Reembed Runbook

Use reembed when embedding provider, model ID, model dimensions, or document embedding policy changes.

1. Treat model ID and vector dimensions as compatibility keys.
2. Back up Postgres and object storage.
3. Create new embedding artifacts instead of overwriting old artifacts where possible.
4. Validate dimension compatibility before vector scans.
5. Run retrieval quality, grounding, and citation eval gates.
6. Switch traffic only after gates pass. Keep rollback by selecting the previous embedding artifact set.

## Migration Runbook

1. Prefer additive schema and provider changes.
2. Preserve tenant IDs, receipt IDs, object refs, evidence IDs, citation IDs, trace IDs, and source spans.
3. Stop for approval before destructive data rewrites or external sensitive provider use.
4. Test compatibility for CLI, dashboard, API, config aliases, and stored data shape.
5. Record evidence in `.sisyphus/evidence/` when migration tasks require it.

## Governance CLI Runbook

Use Governance CLI v1 for read-only deployment checks before or after a release. It reports findings and dependency state; it doesn't repair, reindex, sync, mutate provider config, or run live external API evals.

Agent-friendly local check without PostgreSQL:

```bash
uv run thr doctor --json --tenant default --no-db
uv run thr lint --json --tenant default --fail-on warning
```

CI check with PostgreSQL available:

```bash
uv run thr doctor --json --tenant default
uv run thr graph-check --json --tenant default --collection general
uv run thr provenance-check --json --tenant default --collection general
uv run thr eval-gates --json --tenant default --strict
uv run thr stale-claims --json --tenant default --collection general
uv run thr export-wiki --json --tenant default --format json
```

These commands require no OpenAI, Jina, Brave, Exa, LLM, reranker, OCR, or other live external provider key by default. DB-backed commands need PostgreSQL and return exit code `3` when it is unavailable. `thr export-wiki --json` without `--output` is a dry-run stdout report; add `--output <path>` only when CI intentionally wants deterministic export artifacts, and ensure the target doesn't already exist.

Governance exit codes are `0` pass, `1` findings at or above threshold, `2` invalid CLI usage/config, `3` dependency unavailable, and `4` unexpected internal error.

Governance commands are a read-only reporting surface. They run without live
external API keys, OpenAI/Jina credentials, or provider reachability probes
unless an operator selects an explicit live profile. DB-backed checks use
tenant-scoped read-only transactions, set tenant context, redact secrets and raw
absolute paths, and don't fix issues. The mutation backlog remains deferred: gc,
repair, reindex, push, sync, auto-fix, provider config mutation, ingestion
mutation, graph mutation, and review queue mutation.

`thr export-wiki` is the controlled export exception for deterministic release
artifacts. Without `--output`, it prints a dry-run summary to stdout. With
`--output`, Feature D `WikiExportService` refuses existing targets.

## Verification

Validate local Compose before starting services:

```bash
docker compose config
```

Validate the static deployment and docs contracts without Kubernetes access:

```bash
uv run pytest tests/test_deployment_profiles.py tests/test_docs_consistency.py -v
uv run python scripts/export_openapi.py --check
```
