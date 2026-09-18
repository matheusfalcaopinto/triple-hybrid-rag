# Backend completion execution

This tracks implementation of the approved backend, core-functionality, and
feature-completion plan. It does not replace the feature ledger or publish
runtime acceptance. The active objective remains completion of the whole plan.

## Target and constraints

- Self-hosted, multiuser, multi-tenant installation; local providers first.
- Initial capacity: 100,000 indexed chunks, five concurrent query requests,
  and two ingestion jobs. Measure performance before assigning new latency SLOs.
- Primary quality corpus: documents and tables, including scanned PDFs.
- Preserve existing capabilities, public contracts, configuration compatibility,
  stored data, tenant boundaries, provenance, and uncommitted work.
- Keep the existing 166 included feature IDs; IDs 74 and 130 remain excluded.
- Explicit additive migrations only. No automatic destructive backfill,
  provider substitution, acceptance promotion, or new mandatory dependencies.

## Initial evidence

Captured on 2026-09-17 before this execution's implementation edits:

- Git HEAD: `42311ba` (the working tree contains newer implementation).
- Code revision: `c47cccfe42dfb157d6e4d98edc5ce4b467080d7b11704d77ce36e0e48147d76a`.
- Schema revision: `5a86fe974509a6c6d960e90ef298ac5d0e7658dc1f8ac0dfd48c9931b075bdd3`.
- Previous review results are historical leads; rerun affected checks before
  asserting a current defect or correction.

## Milestones

| Stage | Required outcome | State |
| --- | --- | --- |
| A | Reproducible baseline; every included feature has remaining-work and acceptance mapping | In progress |
| B | Canonical service ownership across API, CLI, MCP, and dashboard; consistent tenant/config/auth/error/resource handling | Pending |
| C | Explicit provider profiles, model/index compatibility, readiness, timeouts, cancellation, and cleanup | In progress |
| D | Durable ingestion stages and complete document update/delete/deduplication/recovery lifecycle | In progress |
| E | Complete retrieval, source-grounded answers, cache/index invalidation, concurrency, and streaming | Pending |
| F | Complete advanced retrieval, graph, agents, memory, analytics, external data, exports, and operational interfaces | Pending |
| G | Qualified installed package, concurrent local-provider operation, migrations, backup/restore, recovery, and aligned inventory | Pending |

## Verification requirements

For each change, retain focused regression evidence, then run integrated
validation against one source revision. Static bindings and mocked providers
are distinct from real-provider acceptance.

Required scenarios include document/table correctness, malformed content,
duplicates and revisions, conflicting evidence, unanswerable questions,
tenant A/B isolation, source occurrence/page citations, unavailable dependencies,
dimension mismatches, cancellation, worker loss and competing claims, restart,
bounded admission, and resource cleanup. Verify installed-wheel behavior outside
the checkout and preserve non-destructive rollback procedures.

Apply registered feature-specific metrics and context bindings from
`FEATURE_ACCEPTANCE.md`. Missing required thresholds or live evidence remain
blockers; never substitute generic thresholds or promote a skipped test.

## Active ownership

- Integration owner: baseline, graph/provenance, retrieval, feature mapping,
  cross-workstream integration, and final verification.
- Provider lane: local embedding/profile compatibility and provider contracts.
- Ingestion lane: canonical receipt/table processing and upload/recovery defects.
- Interface lane: orchestration submission errors and ambiguous-outcome recovery.

The first qualified local installation and full catalog completion are separate
milestones. Neither is complete while required evidence is missing.
