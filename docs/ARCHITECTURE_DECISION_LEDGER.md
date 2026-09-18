# Architecture Decision Ledger

This ledger records fixed architecture decisions for Triple-Hybrid RAG convergence work. It is a policy contract for migration tasks, provider choices, compatibility promises, and research-derived behavior reconstruction.

## Fixed Decisions

| Decision | Policy |
|----------|--------|
| Product identity | Triple-Hybrid RAG remains a modular retrieval platform combining lexical, semantic, graph, multimodal, and evaluation capabilities. |
| Architecture shape | New capabilities must fit the existing provider, pipeline, tenant, config, and evaluation patterns instead of bypassing them. |
| Entry points | `thr` and `thr-dashboard` entrypoints are preserved unless a documented migration shim replaces them. |
| Source provenance | No Ouroboros source code may be copied into this repository unless license and provenance are explicitly approved. |
| Feature rollout | Advanced capabilities stay behind feature flags and evaluation gates until tests prove safe defaults. |
| Tenant safety | Tenant isolation, provenance metadata, and citation evidence are required for migrated retrieval behavior. |
| Beta persistence boundary | Version 1.0.0 Beta does not self-migrate at runtime. Durable Beta state is approved only through explicit, versioned, tenant-safe migrations such as `V002__provenance_and_durable_state.sql`. |

## Reference Defaults

These defaults guide new work unless a later task records a stricter contract.

| Area | Default |
|------|---------|
| Retrieval channels | Keep lexical, semantic, and graph retrieval available as independent channels with weighted fusion. |
| Embeddings | Prefer local or explicitly configured providers for sensitive collections. |
| Reranking | Keep reranking optional and configurable. External reranking requires explicit provider configuration. |
| Storage | Preserve PostgreSQL plus pgvector as the default durable store. Add adapters only through documented interfaces. |
| Evaluation | Require deterministic unit tests for contracts and targeted retrieval evaluation before enabling new behavior by default. |
| Configuration | Use `RAGConfig` and environment-backed settings for provider selection, gates, and migration toggles. |
| Runtime overrides | Beta runtime overrides must resolve to validated effective tenant configuration, reject secret-like keys, and persist only through audited tenant-scoped repositories. |

## Beta Durable Persistence Decision

The earlier Beta posture that deferred persistence for advanced state is superseded for approved additive migrations. Receipts, artifacts, jobs, readiness, evaluation runs, gates, feedback, graph events, graph write queues, and checkpoints may be persisted when the implementation uses the versioned migration path, tenant-scoped keys, and compatibility readers.

For ID45, durable graph-write serialization uses the explicit V014 `graph_write_queue` migration and remains behind `rag_graph_write_queue_enabled` plus the dedicated graph-write serialization eval gate until acceptance evidence is published. This decision does not authorize startup DDL, destructive rollback, automatic reingestion, or inferred provenance backfill. If a deployment needs rollback after new durable data exists, use a compatible release, flags, policy blocks, and write disabling while preserving tables and data.

## User-Decision Triggers

A task must stop for an explicit user or maintainer decision when any trigger below appears.

1. License risk, including missing, unclear, incompatible, or conflicting source licenses.
2. External sensitive provider use for private, regulated, tenant-scoped, or provenance-sensitive collections.
3. Destructive migrations that delete, rewrite, re-key, or irreversibly transform stored documents, chunks, embeddings, graph data, tenants, jobs, or provenance records.
4. Tenant/provenance adapter failure that could mix tenants, lose source attribution, drop citations, or hide retrieval lineage.
5. Latency/cost/security conflicts where one goal can only be met by weakening another agreed policy.
6. Incompatible research-derived invariants where a paper, benchmark, or upstream behavior conflicts with repository contracts, tests, or public entry points.

## Provider Posture

Triple-Hybrid RAG uses pluggable hybrid providers. Provider adapters must be swappable through configuration and must not hardcode commercial services into core behavior.

External/commercial providers are optional and disabled unless configured. Sensitive collections default local/no-network unless explicitly configured, and any networked provider must keep tenant, provenance, and audit behavior intact.

Provider implementations must declare capability limits, expected inputs, failure behavior, and evaluation coverage before becoming a default path.

## Compatibility Policy

Compatibility protects users during convergence work.

- `thr` and `thr-dashboard` entrypoints are preserved unless a documented migration shim replaces them.
- Existing public configuration names should remain valid, or have a documented alias and migration period.
- Existing database tables and stored evidence must be migrated through reversible or reviewed steps unless the user approves a destructive migration.
- Dashboard and CLI behavior should degrade gracefully when optional providers or gated features are unavailable.
- Tests must cover compatibility promises when a migration changes command behavior, configuration behavior, or stored data shape.

## Migration Policy

Migration work must be contract-first and evidence-backed.

1. Define the capability contract, tenant rules, provenance rules, and evaluation gate before implementation.
2. Add adapters instead of replacing working providers when old and new behavior must coexist.
3. Prefer additive schema changes. Destructive migrations require a user-decision trigger and recorded approval.
4. Preserve source attribution and citation links across ingestion, retrieval, reranking, and answer generation.
5. Record command output or test evidence for each migration task in `.sisyphus/evidence/`.
6. Do not enable migrated behavior by default until tests and evaluation gates pass.

## Behavior-Only Ouroboros Reconstruction

Ouroboros may inform target behavior only at the level of observed behavior, contracts, public documentation, paper descriptions, and testable invariants.

Ouroboros source code must not be copied unless license/provenance is explicitly approved. Only behavior-level reconstruction is permitted.

Allowed reconstruction inputs include externally documented behavior, independently written tests, capability descriptions, and benchmark expectations. Disallowed inputs include direct source copying, line-by-line translation, and retaining implementation-specific structure from unapproved source code.

When Ouroboros behavior is useful, write new native code for this repository, name the derived invariant in tests, and keep the implementation compatible with Triple-Hybrid RAG contracts.

## Feature Flag and Evaluation Gates

New capabilities must have explicit gates before default exposure.

| Gate | Required proof |
|------|----------------|
| Feature flag | A config setting or documented switch controls activation. |
| Unit tests | Contract tests cover inputs, outputs, failure behavior, and tenant/provenance rules. |
| Compatibility tests | CLI, dashboard, or API compatibility is covered when public behavior changes. |
| Evaluation | Retrieval quality, citation quality, or safety metrics are measured for behavior that affects answers. |
| Provider safety | External providers stay off unless configured, and sensitive collections remain local/no-network by default. |
| Rollback | The task documents how to disable or bypass the new capability if evaluation fails. |
