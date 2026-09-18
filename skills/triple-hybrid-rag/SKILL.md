---
name: triple-hybrid-rag
description: Operate Triple-Hybrid RAG through its CLI or Python library for tenant-scoped ingestion, retrieval, provenance review, and governed local workflows.
---

# Triple-Hybrid RAG Agent Skill

## Installed package usage

- Read this bundled resource with `thr skill` or `triple_hybrid_rag.agent_skill.read_agent_skill()`.
- Export it to an explicitly selected, new file with `thr skill --output /chosen/agent/skills/triple-hybrid-rag/SKILL.md`; create the destination directory first. Existing files are never overwritten.
- These commands work outside the source checkout and do not start services or contact providers.
- Repository-relative paths below describe source development. An installed agent should use `thr --help`, subcommand help, the capability registry, and the running server's `/openapi.json` when checkout files are unavailable.
- Library ingestion uses `CanonicalIngestionService`; retrieval uses `RAG.retrieve` or `CanonicalRetrievalService`. Pass an explicit tenant and effective `RAGConfig`.
- PostgreSQL runtime credentials must not own protected tables or bypass RLS. A tenant header selects an authorized membership; it does not grant one.
- Documents use tenant-plus-content identity; occurrences distinguish repeated chunks. Preserve `document_id`, `occurrence_id`, source URIs, evidence references, and collections when displaying or exporting results.
- `thr eval --no-network --json` runs a synthetic smoke suite. This result is not evidence for promoting a feature that requires real inference or integrations.
- `thr db-migrate --status` reads migration history. `--apply` explicitly changes the configured database; startup never applies migrations. Rollback disables incompatible writes and preserves data.

## Hermes Skill Contract

- Use this skill when operating as an agent in the Triple-Hybrid RAG repository.
- Treat the repository as a local-first retrieval platform, not as a live service by default.
- Preserve the user's worktree and avoid broad edits outside the assigned task.
- Prefer deterministic checks, local fixtures, and source-controlled docs over live systems.
- Assume no network, no provider keys, no Docker, and no running PostgreSQL unless scoped.
- Use this file as operational guidance, not as permission to bypass task instructions.
- If the task conflicts with this skill, follow the higher-priority user and repo guidance.
- If safety conflicts with speed, choose safety and report the tradeoff clearly.
- Keep plan files read-only; the orchestrator owns task checkboxes.
- Keep notepads append-only when the work context requests a learning entry.

## Purpose

- This skill guides Hermes-compatible agents through repository work in Triple-Hybrid RAG.
- It documents the safe tool surface, common query patterns, and graph operations.
- It documents retrieval strategy selection and lifecycle gates for advanced features.
- It documents ingestion workflow expectations and provider boundaries.
- It documents governance commands and rollback-safe operating practices.
- It documents safety boundaries that prevent accidental provider, infrastructure, or plan mutation.
- It is intentionally practical: use it during implementation, QA, and documentation tasks.
- It is not a feature specification; consult the plan and feature ledger for task scope.
- It is not a migration guide; consult `docs/DATABASE_MIGRATIONS.md` for schema work.
- It is not an external-provider runbook; default to local/no-network verification.

## Repository Identity

- Triple-Hybrid RAG combines lexical, semantic, and graph retrieval.
- The Python package lives under `src/triple_hybrid_rag/`.
- The CLI command is `thr`.
- The package manager is `uv`.
- The storage baseline is PostgreSQL 16 plus pgvector; local infrastructure uses port `54332`.
- The graph baseline is PostgreSQL SQL graph retrieval and SQL fallback behavior.
- PuppyGraph is an optional or alternative graph backend concept, not a default assumption.
- The dashboard backend is FastAPI under `dashboard/backend/`.
- The dashboard frontend is React and Vite under `dashboard/frontend/`.
- The repo has research and governance layers; advanced behavior must respect lifecycle gates.

## Operating Posture

- Start with the smallest complete unit of work.
- Verify that unit before widening scope.
- Read `AGENTS.md` before touching repo files.
- Read the task plan context when a `.sisyphus` work context is provided.
- Read local docs before inventing command names or workflow claims.
- Prefer local deterministic tests for source changes.
- Prefer dependency-free scripts for Markdown-only validation.
- Do not run broad infrastructure commands unless explicitly requested.
- Do not enable external providers for routine verification.
- Do not treat README examples as proof that a feature is default-enabled.

## Available Tools

- Use `uv` for Python execution and dependency resolution.
- Use `uv run ...` for commands that should execute in the project environment.
- Do not use `pip` directly.
- Use `thr` for repository CLI behavior.
- Use `thr ingest <file>` for document ingestion when infrastructure is explicitly available; use `thr code-ingest <directory>` for code scanning.
- Use `thr retrieve "query"` for retrieval when infrastructure and providers are available.
- Use `thr doctor` for health and readiness checks.
- Use `thr eval-gates` for governed feature evidence.
- Use `thr db-migrate --check` for read-only schema baseline validation.
- Use `thr rollback <feature>` for rollback-safe feature disable planning.
- Use `ruff check` and `ruff format` for Python lint and formatting when code changes.
- Use `mypy` for Python type checking when code changes.
- Use focused `pytest` commands for relevant tests.
- Use no-dependency Python scripts for documentation validation.
- Use repository-local grep or ripgrep for terminology discovery.
- Use AST-aware tools only when source refactors are in scope.
- Use LSP diagnostics for changed code files when a language server exists.
- Markdown files may not have an LSP server; replace with deterministic content checks.
- Use FastAPI contract tests for backend API behavior.
- Use frontend tooling only for frontend tasks.
- Use dashboard routes only as documented or implemented in local code.
- Use `database/schema.sql` as the checked-in storage baseline.
- Use `docs/FEATURE_LEDGER.md` for capability names and lifecycle context.
- Use `docs/RESEARCH_ADOPTION_MATRIX.md` for matrix status and source context.
- Use `docs/ARCHITECTURE_DECISION_LEDGER.md` for provider and governance policy.
- Use `.env.example` for supported configuration names.
- Use task notepads for inherited wisdom and known blockers.
- Do not add tools, dependencies, or services for a docs-only task.

## Repository Docs To Consult

- Read `AGENTS.md` for repo-wide build, test, style, and infrastructure guidance.
- Read `README.md` for broad architecture and CLI examples.
- Read `docs/ARCHITECTURE.md` for supported baseline and capability posture.
- Read `docs/ARCHITECTURE_DECISION_LEDGER.md` for fixed policy decisions.
- Read `docs/FEATURE_LEDGER.md` for feature IDs, capability IDs, and public surfaces.
- Read `docs/RESEARCH_ADOPTION_MATRIX.md` for task source and implementation status.
- Read `docs/ENHANCEMENT_GUIDE.md` for advanced retrieval posture.
- Read `docs/DATABASE_MIGRATIONS.md` before touching schema or migration policy.
- Read dashboard docs only when dashboard behavior is in scope.
- Read code-specific docs before changing ingestion, graph, retrieval, or governance modules.
- Read notepad `issues.md` before broad test interpretation.
- Read notepad `learnings.md` for recent conventions and successful patterns.
- Do not edit plan files while reading them.
- Do not mark checkboxes in `.sisyphus/plans/*.md`.
- Do not treat generated or ingested `storage/documents/` copies as canonical when source docs exist.

## Command Defaults

- For Python scripts, prefer `uv run python path/to/script.py`.
- For inline checks, prefer `uv run python - <<'PY'` with standard library only.
- For documentation existence checks, use `test -f path`.
- For line counts, use Python or `wc -l` without changing files.
- For focused unit tests, use `uv run pytest tests/test_name.py -v`.
- For a single test, use `uv run pytest path::test_name -v`.
- For lint on changed Python files, use `uv run ruff check <paths>`.
- For format checks on changed Python files, use `uv run ruff format --check <paths>`.
- For type checks on changed Python modules, use `uv run mypy <paths>`.
- For safe doctor checks, use `uv run thr doctor --json --tenant default --no-db`.
- For eval gates, use `uv run thr eval-gates --json --tenant default --strict`.
- For schema baseline checks, use `uv run thr db-migrate --check`.
- For rollback planning, use `uv run thr rollback <feature> --json`.
- Avoid `docker compose up -d` unless the task explicitly scopes infrastructure.
- Avoid dashboard frontend `npm` commands unless the task touches frontend code.
- Avoid provider E2E tests unless keys and task scope explicitly permit them.

## Query Patterns

- Ask retrieval questions with a tenant, corpus expectation, and evidence target.
- Use `thr retrieve "query"` only when the retrieval stack is available.
- Add `--tenant default` or another tenant when tenant behavior matters.
- Prefer exact domain terms when testing lexical retrieval.
- Prefer paraphrases when testing semantic retrieval.
- Prefer entity and relation phrasing when testing graph retrieval.
- Ask for citations and provenance when answer quality matters.
- Inspect channel counts rather than trusting a generated answer alone.
- Inspect citation coverage for every factual claim in an answer.
- Inspect trace IDs when debugging routing or policy behavior.
- Keep baseline questions deterministic for local tests.
- Use seeded fixture corpora for eval or routing behavior.
- Avoid live queries that require provider calls unless explicitly scoped.
- Do not use real secrets, private text, or customer data in sample queries.
- For dashboard API contracts, validate request and response shape through tests.
- For `/api/retrieve`, preserve existing contract fields unless task changes them.
- For `/v1/query`, preserve versioned API compatibility unless task changes it.
- For graph dashboards, treat `/v1/graphs` as a contract surface.
- For query router work, validate route selection independently from live retrieval.
- For context packing, check source diversity and citation reachability.
- For answer synthesis, separate retrieval evidence from generation behavior.
- For refusal behavior, assert semantics rather than brittle prose when tests allow it.
- For multi-tenant queries, assert tenant isolation before ranking correctness.
- For provider-gated queries, assert disabled behavior without calling providers.
- For eval tasks, publish or inspect deterministic gate evidence instead of live quality.

## Lexical Query Patterns

- Use lexical queries for exact words, acronyms, symbols, identifiers, and file names.
- PostgreSQL full-text search is the required baseline lexical path.
- BM25 may exist as a lifecycle-controlled capability; do not assume it is default.
- Verify lexical results preserve document and chunk provenance.
- Verify exact phrase matches rank above loose semantic matches when expected.
- Use fixture documents with unique tokens for deterministic lexical tests.
- Avoid external corpora for lexical validation.
- Verify tenant filters are applied before result fusion.
- Verify lexical channel labels are preserved through fusion.
- Verify disabled lexical features degrade to supported baseline paths.

## Semantic Query Patterns

- Use semantic queries for paraphrases, synonyms, and conceptual matches.
- Semantic retrieval uses pgvector concepts in the storage baseline.
- Embedding providers are configurable and may be optional.
- Local/no-network defaults should be preferred for sensitive collections.
- Jina and other external providers require explicit configuration and keys.
- Semantic tests should use fake or deterministic embeddings when possible.
- Validate dimensions and provider posture before changing embedding behavior.
- Preserve document, chunk, source, tenant, and trace metadata in semantic results.
- Do not call live embedding providers for documentation or contract-only tasks.
- Treat semantic scores as channel-local until fusion normalizes ranking.

## Graph Query Patterns

- Use graph queries for entities, relations, multi-hop context, and provenance chains.
- SQL graph retrieval is the local default mental model.
- PuppyGraph/Cypher is optional and should not be assumed running.
- Ask graph questions in entity-relation form when testing graph paths.
- Validate graph results include entity, relation, mention, or evidence identifiers.
- Preserve tenant filters on all graph reads.
- Preserve source and evidence metadata when graph results become retrieval candidates.
- Use recursive CTE or SQL fallback tests for local verification.
- Do not invent Cypher contracts unless the backend task explicitly scopes them.
- Treat graph paths as evidence, not as final answers.

## Citation And Provenance Review

- Every factual answer should be traceable to source chunks or graph evidence.
- Citations should refer to accessible document or chunk identifiers.
- Provenance should include source identity and tenant context where relevant.
- Redact secrets and private document bodies from logs or reports.
- Check whether answer claims are supported by retrieved snippets.
- Check whether graph facts have evidence links before promotion.
- Check whether contested facts require review rather than direct promotion.
- Check whether claim chains preserve prior evidence and current status.
- Do not remove provenance fields to simplify response objects.
- Do not silently synthesize citations that were not retrieved.

## Graph Operations

- Start graph work by identifying the active backend assumptions.
- Prefer PostgreSQL SQL graph behavior for local no-infra validation.
- Treat PuppyGraph as optional unless the task explicitly starts it.
- Treat Neo4j and other graph adapters as optional or scaffolded unless verified.
- Check `src/triple_hybrid_rag/graph/` before changing graph behavior.
- Check `database/schema.sql` before naming tables or columns.
- Check `docs/FEATURE_LEDGER.md` before naming capability IDs.
- Preserve `tenant_id` on graph entities, relations, mentions, and evidence.
- Preserve source document identity on graph-derived facts.
- Preserve relation type and confidence metadata when present.
- Preserve review status for contested facts.
- Preserve claim-chain lifecycle fields when present.
- Keep graph writes serialized when task scope includes write consistency.
- Keep graph reads policy-scoped before retrieval fusion.
- Do not mix tenants through shared entity aliases.
- Do not promote extracted facts without provenance and gate posture.
- Do not replace SQL graph behavior with optional backends.
- Do not add graph schemas without migration and test scope.
- Do not start PuppyGraph for a documentation task.
- Do not run live graph migrations without explicit approval.

## Graph Schema Checks

- Look for `rag_entities` when validating entity storage expectations.
- Look for `rag_relations` when validating relation storage expectations.
- Look for `rag_entity_mentions` when validating mention or evidence anchors.
- Look for `rag_evidence_links` when validating per-triple provenance tasks.
- Look for `rag_claim_chains` when validating claim lifecycle tasks.
- Look for candidate fact tables when validating fact promotion tasks.
- Look for code graph tables only when code-aware ingestion scope requires them.
- Compare schema text with tests before assuming runtime DB state.
- Use `thr db-migrate --check` for read-only baseline validation.
- Treat schema mismatch as a governance issue, not a reason to mutate live DBs.

## Event-Sourced Graph Posture

- Event-sourced graph behavior may exist as a capability or partial implementation.
- Confirm whether projections are consumed by active graph query paths.
- Do not assume event-sourced projections are query-visible without evidence.
- Keep append-only event logs separate from mutable graph projections.
- Preserve event ordering and tenant scope in any event-sourced graph work.
- Use deterministic in-memory tests when possible.
- Do not backfill graph events in live storage unless explicitly scoped.
- Report gaps between projection state and retrieval visibility.
- Treat event sourcing as governed behavior until lifecycle evidence says otherwise.
- Keep rollback semantics clear for projection rebuilds and feature disables.

## Contested Facts And Claim Chains

- Treat contested facts as reviewable evidence, not accepted truth.
- Preserve blind voting or review metadata when present.
- Preserve source credibility metadata when present.
- Preserve claim-chain status transitions when present.
- Do not collapse contradictory claims into a single answer without noting conflict.
- Route ambiguous graph claims to review when policy requires it.
- Keep confidence scores separate from proof of correctness.
- Keep evidence links attached to every promoted fact.
- Avoid destructive deletion of disputed facts unless task explicitly scopes cleanup.
- Prefer additive corrections and lifecycle transitions over silent overwrites.

## Retrieval Strategies

- Baseline retrieval is triple-hybrid: lexical plus semantic plus graph.
- Lexical retrieval uses PostgreSQL full-text search concepts.
- Semantic retrieval uses pgvector and embedding provider configuration.
- Graph retrieval uses SQL graph fallback locally and optional graph backends when available.
- RRF fusion combines ranked channels into a single candidate list.
- Adaptive fusion may adjust weights based on query features.
- Query routing may select or prioritize strategies based on query analysis.
- HyDE may create hypothetical documents to bridge semantic gaps.
- Query expansion may create variants and keywords for RAG-Fusion style retrieval.
- SPLADE may provide learned sparse retrieval behavior.
- Multi-stage reranking may progressively refine candidates.
- Rerankers must remain optional and configurable.
- Self-RAG may critique retrieval relevance and iterate.
- Corrective RAG may refine or repair knowledge usage.
- Agentic RAG may use tool-like reasoning patterns under sandbox limits.
- Diversity optimization may apply MMR or related source diversity constraints.
- Context compression may extract relevant passages from retrieved material.
- Retrieval caching may reuse safe query results when policy permits.
- Batch retrieval may process multiple queries with deterministic concurrency controls.
- Observability should preserve redacted trace metadata for retrieval decisions.
- Eval gates should control promotion of advanced strategies.

## Retrieval Lifecycle Rules

- Check the capability registry before enabling an advanced strategy.
- Check config defaults before claiming a strategy is enabled.
- Check eval gate evidence before promoting gated retrieval behavior.
- Check missing dependency behavior before adding optional providers.
- Check rollback path before marking a feature production-ready.
- Use deterministic retrieval corpus tests for quality claims.
- Use fake providers for unit tests that would otherwise call APIs.
- Keep baseline lexical, semantic, and graph retrieval available as fallback.
- Keep channel provenance intact after reranking and compression.
- Keep tenant policy enforcement ahead of retrieval fan-out.
- Keep budgets for latency, provider calls, and cost in advanced routes.
- Degrade to baseline rather than failing a whole query when optional features are unavailable.
- Do not turn research behavior on by default without policy, eval, budget, and rollback gates.
- Do not hide failing retrieval quality behind answer synthesis.
- Do not delete tests to make retrieval changes pass.

## Fusion And Ranking Guidance

- RRF scores should be interpreted as fusion scores, not raw channel scores.
- Preserve original channel scores for explainability when possible.
- Preserve channel membership after fusion.
- Avoid normalizing away evidence type distinctions.
- Adaptive fusion should be deterministic under test fixtures.
- Query feature extraction should be testable without live providers.
- Reranking should not remove all graph or lexical evidence unless policy allows it.
- Diversity optimization should balance relevance and source spread.
- Compression should keep citation anchors reachable.
- Final packing should preserve enough context for answer verification.

## Advanced Retrieval Safety

- HyDE can increase provider use; keep it gated or fake-backed in tests.
- Query expansion can multiply retrieval cost; enforce limits.
- SPLADE may require optional model dependencies; handle missing deps gracefully.
- Multi-stage reranking can increase latency; keep stages configurable.
- Self-RAG can loop; enforce iteration budgets.
- Corrective RAG can rewrite context; preserve original evidence.
- Agentic RAG can invoke tools; sandbox tools and restrict side effects.
- Caching can leak across tenants; include tenant and policy in cache keys.
- Context compression can drop citations; verify anchor retention.
- Batch retrieval can amplify provider calls; enforce concurrency and rate limits.

## Ingestion Workflow

- Use `thr ingest <file>` only when ingestion infrastructure is scoped.
- Ingestion starts with source discovery and document loading.
- Ingestion should compute or preserve canonical document identity.
- Ingestion should apply receipt and idempotency checks.
- Ingestion should avoid duplicate storage for known content.
- Ingestion should keep tenant identity attached from start to finish.
- Ingestion should chunk source material into parent and child chunks.
- Hierarchical chunking stores parent context and child retrieval units.
- Semantic boundary planning may improve chunk boundaries when enabled.
- OCR may extract text from images or scanned documents when enabled.
- Multimodal embeddings may handle image or mixed content when configured.
- Table-aware ingestion is a documented capability; verify lifecycle before claiming availability.
- Code-aware ingestion is a documented capability; verify lifecycle before claiming availability.
- Embedding cache behavior should preserve provider, dimension, and tenant safety.
- Entity extraction may produce graph entities and relations.
- Relation extraction should attach evidence and confidence when available.
- Storage should preserve documents, chunks, vectors, metadata, and graph evidence.
- Pipelined ingestion may create jobs or progress records.
- Retry behavior should be bounded and observable.
- Provider failures should degrade gracefully when designed to do so.
- Do not ingest private or sensitive data into live services for tests.
- Do not call live OCR, embedding, or LLM providers for documentation work.
- Do not require Docker or PostgreSQL for unit-level ingestion validation.
- Use local fixtures for parser, chunker, identity, and contract checks.
- Preserve source path redaction where logs or traces are exposed.

## Document Identity And Idempotency

- Preserve `tenant_id` as part of document identity behavior.
- Preserve source identity separately from content identity when code supports it.
- Preserve stable chunk identity when deterministic chunking is required.
- Use content hashes for deduplication where existing code does so.
- Do not rewrite identity contracts for a narrow ingestion task.
- Do not silently merge different sources that share content without policy support.
- Do not break existing UUID-backed storage compatibility.
- Validate idempotency with local fixtures before live ingestion.
- Preserve receipt records and audit metadata where present.
- Report identity conflicts instead of hiding them.

## Chunking And OCR Guidance

- Hierarchical parent chunks provide broader context.
- Child chunks are retrieval units and should remain citation-friendly.
- Semantic chunking should be deterministic in tests.
- Chunk metadata should include source, tenant, and parent references.
- OCR output should be treated as extracted evidence with quality limits.
- OCR quality validation should not require live providers in unit tests.
- Image ingestion mode may be OCR-first, direct, or auto depending on config.
- Multimodal ingestion should preserve modality metadata.
- Table extraction should preserve row, column, sheet, and source context when supported.
- Code ingestion should preserve language, symbol, file path, and provenance metadata when supported.

## Provider Boundaries

- External model providers are optional.
- Sensitive collections default local or no-network unless explicitly configured.
- Jina embedding and reranking require API keys and explicit configuration.
- OpenAI-compatible providers require endpoint and model configuration.
- Local VRAG providers should still respect capability and config posture.
- Provider adapters should be swappable through configuration.
- Provider failures should log safe diagnostics and degrade when possible.
- Provider secrets must never appear in logs, traces, docs, or notepads.
- Unit tests should use fakes or stubs instead of live providers.
- E2E provider tests require explicit keys and should be skipped otherwise.

## Dashboard Boundaries

- The backend is FastAPI in `dashboard/backend/`.
- The backend normally runs on port `8009`.
- The frontend is React and Vite in `dashboard/frontend/`.
- The frontend normally runs on port `5173`.
- Backend SSL uses `dashboard/certs/key.pem` and `dashboard/certs/cert.pem` when present.
- Backend can fall back to HTTP if certs are missing.
- Do not run frontend tooling for backend-only tasks.
- Do not run backend services for documentation-only tasks.
- Preserve `/api/*` legacy or dashboard routes unless scoped.
- Preserve `/v1/*` versioned API contracts unless scoped.
- Use contract tests for response shape changes.
- Keep dashboard config responses redacted.
- Keep dashboard retrieval responses citation-aware.
- Keep graph responses tenant-scoped.
- Do not expose provider secrets through dashboard endpoints.

## Governance Commands

- `uv run thr doctor --json --tenant default --no-db` is the safe health-check default.
- `uv run thr doctor --json --tenant default` can check DB readiness when DB is scoped.
- `uv run thr doctor --probe --json --tenant default --no-db` may contact configured endpoints.
- Use `--probe` only when active endpoint probing is explicitly requested.
- `uv run thr lint --json --tenant default` should be treated as a read-only policy check when present.
- `uv run thr graph-check --json --tenant default` should verify graph posture without mutating graph data.
- `uv run thr provenance-check --json --tenant default` should verify evidence coverage and redaction posture.
- `uv run thr eval-gates --json --tenant default --strict` reports eval gate posture.
- Eval gates should show whether governed capabilities have passing evidence.
- `uv run thr export-wiki --tenant default` exports deterministic wiki bundles when export scope is explicit.
- `uv run thr stale-claims --json --tenant default` should surface claim staleness without changing claims.
- `uv run thr db-migrate --check` validates the source-controlled schema baseline.
- `thr db-migrate --check` must be read-only and must not apply SQL.
- `uv run thr rollback <feature> --json` computes a safe disable path.
- Rollback should be disable-only unless the feature docs say otherwise.
- Rollback should not run migrations, delete data, or contact providers.
- Governance output should be JSON when machine validation is needed.
- Governance commands should keep tenant context explicit.
- Governance failures should be reported with safe diagnostics.
- Governance tests should not require Docker, API keys, or live providers.

## Hermes Agent Tooling Notes

- Treat the skill as a contract for agent behavior, not as a user-facing tutorial.
- Keep instructions direct, imperative, and executable by an agent.
- Prefer exact command names over prose descriptions when commands exist.
- Include safe defaults before optional advanced workflows.
- Mention optional infrastructure only with explicit availability language.
- Mention provider-backed behavior only with configuration and key caveats.
- Keep repository-specific names exact, including `thr`, `uv`, `RAGConfig`, and pgvector.
- Avoid unverified claims about line parity with external repositories.
- Do not copy external skill text into this repository.
- Adapt patterns into repository-local guidance grounded in local docs.
- Prefer tables only when they improve operational clarity.
- Prefer checklists for safety and verification steps.
- Avoid vague statements such as "use best practices" without concrete action.
- Avoid filler inserted solely to increase line count.
- Ensure every added section helps an agent decide what to do or avoid.

## Dashboard And CLI Surfaces

- `thr-dashboard` may appear in project documentation; verify the actual entrypoint before use.
- The CLI is the preferred surface for local ingestion and retrieval checks.
- The dashboard backend is the preferred surface for API contract checks.
- The dashboard frontend is the preferred surface for visual workflow checks.
- Do not expose dashboard controls before backend service contracts are stable.
- Do not use dashboard UI actions to bypass CLI governance rules.
- Do not rely on browser state for deterministic backend verification.
- Keep CLI examples tenant-scoped when behavior depends on tenant policy.
- Keep dashboard examples redacted when they include configuration or provider status.
- Prefer documented `/v1/*` contracts for stable external API behavior.

## Capability Lifecycle

- Lifecycle states include absent, scaffold-only, implemented-disabled, implemented-gated, and production-ready concepts.
- The feature ledger maps feature IDs, capability IDs, config flags, dependencies, and public surfaces.
- The capability registry controls runtime availability and reporting.
- Feature flags should default safe.
- Eval gates should be required for retrieval-affecting promotions.
- Missing dependencies should produce clear disabled or degraded states.
- Rollback state should be documented before production promotion.
- Scaffold-only features should not be exposed as fully working behavior.
- Implemented-gated features should not be default-on without passing evidence.
- Production-ready features still need tenant, provider, and governance safety.

## Rollback Safety

- Prefer disable paths that change effective config rather than data.
- Avoid destructive rollback for retrieval and provider features.
- Document before and after capability posture.
- Keep rollback output auditable and redacted.
- Do not delete schema, indexes, documents, chunks, or graph facts during rollback planning.
- Do not call providers during rollback planning.
- Do not start workers during rollback planning.
- Reject rollback when the capability lacks a safe disable path.
- Report unsupported rollback clearly.
- Preserve operator control over final runtime config mutation.

## Testing And Verification

- Always verify the smallest changed unit first.
- For Markdown-only changes, use file existence and content validation.
- For line-count requirements, check with Python or shell.
- For Python changes, run LSP diagnostics on changed files when available.
- For Python changes, run focused `ruff`, `mypy`, and `pytest` commands.
- For CLI changes, run parser or command tests with no live infra where possible.
- For dashboard backend changes, run focused backend tests.
- For dashboard frontend changes, run focused TypeScript diagnostics and relevant npm scripts.
- For schema changes, run read-only schema validation tests.
- For retrieval changes, run deterministic corpus or focused retrieval tests.
- For provider changes, run missing-dependency and fake-provider tests.
- For graph changes, run no-infra SQL or fake graph tests when possible.
- For governance changes, run JSON command checks and contract tests.
- Do not run broad non-green suites as sole proof of focused work.
- Do not fix unrelated failures unless the task explicitly scopes them.

## Markdown Skill Validation

- Confirm `skills/triple-hybrid-rag/SKILL.md` exists.
- Confirm required headings are present.
- Confirm required phrases are present.
- Confirm the line count is substantial and close to the requested 603 lines.
- Confirm the file ends with a trailing newline.
- Confirm no tab characters were introduced.
- Confirm no secrets or provider keys appear.
- Confirm no claims require live infrastructure unless marked optional.
- Confirm the content is useful operational guidance rather than filler.
- Confirm only allowed files changed for documentation-only tasks.

## Safety Boundaries

- Do not edit `.sisyphus/plans/*.md`.
- Do not mark plan checkboxes.
- Do not commit unless explicitly requested.
- Do not amend commits unless explicitly requested and safe.
- Do not force-push.
- Do not add dependencies for documentation tasks.
- Do not touch lockfiles unless dependency work is explicitly scoped.
- Do not run Docker unless explicitly scoped.
- Do not start PostgreSQL unless explicitly scoped.
- Do not run migrations unless explicitly scoped.
- Do not call live providers unless explicitly scoped.
- Do not browse the web for repository-local documentation tasks.
- Do not expose API keys, tokens, bearer values, passwords, or secrets.
- Do not paste private document bodies into logs or notepads.
- Do not bypass tenant isolation.
- Do not bypass provenance requirements.
- Do not bypass eval gates.
- Do not silently promote scaffold-only features.
- Do not invent unimplemented APIs or UI workflows.
- Do not modify application code for a documentation-only skill task.

## Common Task Playbooks

- For docs-only tasks, read local docs, edit only requested docs, and validate headings and phrases.
- For CLI tasks, inspect `src/triple_hybrid_rag/cli.py`, write focused parser tests, and avoid live infra.
- For retrieval tasks, inspect `src/triple_hybrid_rag/retrieval/`, use fixtures, and check eval posture.
- For graph tasks, inspect `src/triple_hybrid_rag/graph/`, schema, and tenant policies.
- For ingestion tasks, inspect `src/triple_hybrid_rag/ingestion/`, identity behavior, and provider boundaries.
- For governance tasks, inspect governance modules and verify JSON output deterministically.
- For dashboard backend tasks, inspect `dashboard/backend/main.py` and backend tests.
- For dashboard frontend tasks, inspect component structure and existing styling before changes.
- For provider tasks, inspect config, posture, fakes, missing-dependency behavior, and redaction.
- For capability tasks, inspect feature ledger, capability registry, config flags, and eval gates.

## When To Stop And Ask

- Ask when a task requires secrets that are not available.
- Ask when a destructive migration or data deletion is requested ambiguously.
- Ask when external sensitive provider use is required but not approved.
- Ask when a feature promotion conflicts with lifecycle evidence.
- Ask when plan scope and user scope require materially different work.
- Ask when optional infrastructure is required but unavailable and no fake path exists.
- Ask when continuing would modify files outside the allowed scope.
- Ask when three materially different attempts fail and Oracle cannot resolve it.
- Do not ask for routine local validation permission.
- Do not ask whether to do obvious documentation validation.

## Reporting Back

- State what changed in user-facing terms.
- State the key safety assumptions made.
- State exact validation commands and outputs.
- State if LSP diagnostics were unavailable for Markdown.
- State which files were changed.
- State that no plan files were edited when relevant.
- State any unrelated blockers observed but not fixed.
- Keep final reports concise but self-contained.
- Do not claim broad test success when only focused checks ran.
- Do not claim provider, Docker, or database validation when those were not run.

## Quick Reference

- Package manager: `uv`.
- CLI: `thr`.
- Ingest command: `thr ingest <file>`.
- Retrieve command: `thr retrieve "query"`.
- Safe doctor command: `uv run thr doctor --json --tenant default --no-db`.
- Read-only lint command: `uv run thr lint --json --tenant default`.
- Graph check command: `uv run thr graph-check --json --tenant default`.
- Provenance check command: `uv run thr provenance-check --json --tenant default`.
- Eval gate command: `uv run thr eval-gates --json --tenant default --strict`.
- Wiki export command: `uv run thr export-wiki --tenant default`.
- Stale claims command: `uv run thr stale-claims --json --tenant default`.
- Migration check command: `uv run thr db-migrate --check`.
- Rollback command: `uv run thr rollback <feature> --json`.
- Storage: PostgreSQL 16 and pgvector.
- Local graph baseline: SQL graph retrieval and SQL fallback.
- Optional graph concept: PuppyGraph.
- Backend: FastAPI.
- Frontend: React and Vite.
- Safe default: no network, no live providers, no Docker, no DB assumption.
- Required discipline: tenant isolation, provenance, eval gates, rollback safety.

## Required Phrase Index

- Retrieval phrases: adaptive fusion, query expansion, multi-stage reranking, retrieval caching.
- Retrieval controls: diversity optimization, context compression, eval gates, rollback safety.
- Ingestion phrases: hierarchical chunking, semantic boundary planning, OCR, multimodal embeddings.
- Structured ingestion phrases: table-aware ingestion, code-aware ingestion, document identity.
- Graph phrases: SQL fallback, optional PuppyGraph, tenant filters, claim chains.
- Governance phrases: capability lifecycle, feature ledger, `thr db-migrate --check`.
