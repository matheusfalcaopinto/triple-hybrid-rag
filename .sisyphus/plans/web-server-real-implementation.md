# Web Server Real Implementation Plan

## TL;DR
> **Summary**: Replace every runtime fake/mock/placeholder web-server behavior with honest production contracts, durable state, real answer synthesis/verification, complete provider implementations, Obsidian read-only vault sync, a read-only MCP adapter surface, claim-level provenance, candidate-fact review queue, deterministic wiki/index export, workflow-focused dashboard UX, optional code-aware ingestion, governance CLI, contradiction/supersession chain semantics, and frontend surfaces wired to canonical `/v1/*` APIs. Legitimate test fakes stay isolated in test-only registries and mocked E2E harnesses.
> **Deliverables**:
> - Runtime-safe provider registry/config/readiness with no production fake leakage.
> - Full provider implementations for Qdrant, Weaviate, Neo4j, Graphiti, Mem0, Brave, Exa, Temporal, and Langfuse under explicit configuration.
> - Durable ingestion jobs, provenance/evidence, eval gates, traces, feedback, and provider readiness records.
> - Grounded `/v1/query` answer synthesis plus citation/verification semantics.
> - Frontend migration from partial/raw/legacy views to canonical `/v1/*` workbench behavior.
> - Explicit secondary UI bugfixes for Database Browser detail placement, Database Browser download, and File Upload standby styling.
> - Obsidian read-only sync for backend-local vault paths and uploaded vault snapshots, preserving notes, metadata, links/backlinks, chunks, and graph edges.
> - Read-only MCP surface exposing `thr_query`, `thr_get_chunk`, `thr_multi_get`, `thr_graph_neighbors`, `thr_schema_validate`, `thr_provenance_check`, `thr_eval_gate_status`, and `thr_ingestion_status` over canonical services.
> - Claim-level provenance contract/storage linking candidate facts, citations, evidence spans, and review status without replacing existing citation/evidence contracts.
> - Ingestion Review Queue for candidate facts/relations with tenant-safe approve/reject/promote/supersede workflow before durable graph promotion.
> - Deterministic Markdown/JSON wiki/index export from existing tenant-scoped state, including documents, entities, relations, claims, graph neighborhoods, trace/eval reports, and manifest checksums.
> - Dashboard workflow UX upgrade: Review Queue screen, Source Browser, Claim/Evidence inspector, structured RAG Studio citation/evidence inspector, graph status/supersession overlays, and Export Preview.
> - Optional disabled-by-default Code-Aware Ingestion Mode for Python and TypeScript/JavaScript with AST-aware chunks, code graph, blast-radius reports, and deterministic codebase wiki export.
> - Read-only Governance CLI: `thr doctor`, `thr lint`, `thr graph-check`, `thr provenance-check`, `thr eval-gates`, `thr export-wiki`, and `thr stale-claims` with stable JSON output and deterministic exit codes.
> - Constrained contradiction/supersession chain v1 over claim/review semantics, exposing tenant-local `supersedes`, `contradicts`, and `invalidates` links without automatic truth inference or ranking changes.
> - Tests-after + QA: backend/provider contract tests, frontend unit tests, env-gated live provider tests, and real-backend Playwright smoke tests.
> **Effort**: XL
> **Parallel**: YES - 15 waves
> **Critical Path**: Task 1 → Task 2 → Tasks 3-5 → Tasks 6-12 → Tasks 13-19 → Tasks 22/27 → Tasks 28-34 → Tasks 35-37 → Tasks 38-40 → Tasks 41-43 → Tasks 44-47 → Tasks 48-53 → Tasks 54-61 → Tasks 62-68 → Tasks 69-72 → Final Verification

## Context
### Original Request
User requested maximum-search investigation of the web server to identify every mockup, fake, placeholder, and not-yet-implemented element, then plan complete implementation.

### Interview Summary
- Scope is architecture-level: dashboard FastAPI backend, React frontend, provider registry, provider readiness/config, ingestion/retrieval/graph/eval/trace/feedback APIs, and web-exposed core services.
- User selected **Implement all providers** for optional/scaffold providers: Qdrant, Weaviate, Neo4j, Graphiti, Mem0, Brave, Exa, Temporal, Langfuse.
- User selected **Tests-after + QA**.
- User added three required secondary UI fixes: Database Browser expanded content must render directly under the selected entry, File Upload standby button/zone must regain proper shape/color, and Database Browser download button must work.
- User added **Obsidian integration** as required if absent; selected read-only sync, both backend-local vault path and uploaded zip/folder snapshot access, notes + graph visibility, merge into this plan, and tests-after + QA.
- User asked to add Feature A from `docs/research/open-source-rag-inspiration.md`: MCP Surface. Evaluation accepted it as high compatibility, medium complexity, high worthiness, read-only first, after `/v1` contract cleanup.
- User asked to add Feature B from `docs/research/open-source-rag-inspiration.md`: Ingestion Review Queue. Evaluation accepted it as high compatibility, medium-high complexity, high worthiness; v1 is candidate facts/relations only, with generated wiki-summary review deferred.
- User asked to add Feature C from `docs/research/open-source-rag-inspiration.md`: Claim-Level Provenance. Evaluation accepted it as high compatibility, medium-high complexity, very high worthiness; v1 is a normalized claim contract/storage layer, with full contradiction reasoning deferred to Feature H.
- User asked to add Feature D from `docs/research/open-source-rag-inspiration.md`: Deterministic Wiki/Index Export. Evaluation accepted it as high compatibility, medium complexity, high worthiness; v1 is read-only deterministic Markdown/JSON export from existing state, no LLM generation/writeback/editor.
- User asked to add Feature E from `docs/research/open-source-rag-inspiration.md`: Dashboard UX Upgrade. Evaluation accepted it as high compatibility, medium-high complexity, high worthiness; v1 is a workflow workbench layer, not a broad redesign/editor.
- User asked to add Feature F from `docs/research/open-source-rag-inspiration.md`: Code-Aware Ingestion Mode. Evaluation accepted it as medium-high compatibility, high complexity, high worthiness; v1 is optional disabled-by-default Python + TypeScript/JavaScript AST-aware ingestion, not an IDE/LSP/refactoring system.
- User asked to add Feature G from `docs/research/open-source-rag-inspiration.md`: Governance CLI. Evaluation accepted it as high compatibility, medium complexity, high worthiness; v1 is read-only governance commands with stable output/exit codes, not repair/GC/reindex/mutation.
- User asked to add Feature H from `docs/research/open-source-rag-inspiration.md`: Contradiction And Supersession Chains. Evaluation accepted it as high compatibility, medium-high complexity, high worthiness; v1 is explicit chain semantics over claim/review workflows, not automated contradiction inference, ontology truth maintenance, graph editing, ranking changes, or cross-tenant linking.

### Research Summary
- Backend inventory found runtime placeholders: `dashboard/backend/main.py:432` in-memory ingestion jobs, `main.py:642` snippet-as-answer, `main.py:1028` readiness without connection, `main.py:1353` hardcoded eval gates, `main.py:1785` direct `.env` mutation, `main.py:1982`/`2068` unreachable legacy ingestion branch, `src/triple_hybrid_rag/ingestion/service.py:191` stage stubs, `service.py:456` in-memory provenance default, `service.py:521` synthetic evidence spans, `ingestion/ocr.py:917` OCR placeholder text, `core/entity_extractor.py:156` heuristic fallback, `retrieval/service.py:404` silent graph failure, `retrieval/service.py:729` synthetic citation fallback, and `retrieval/service.py:745` `evidence_ready` without true verification.
- Provider inventory found fake/scaffold leakage: `src/triple_hybrid_rag/providers.py:65`/`:1565` config fallback to fake, fake provider classes around `providers.py:313-756`, scaffold registrations at `providers.py:1029`, `1059`, `1083`, `1111`, `1156`, and default fake registration at `providers.py:1179`.
- Frontend inventory found partial wiring: `QueryInterface.tsx:2` uses legacy `/api/retrieve`, `GraphViewer.tsx:1272` and `:1282` use legacy graph routes, `RagStudio.tsx:76` ignores `search_results`, `RagStudio.tsx:172`/`:188` render raw JSON, `RagStudio.tsx:84`/`:70` hardcode feedback targets/outcomes, `RagStudio.tsx:225` lacks trace detail, `ProviderConfig.tsx:51`/`:111`/`:152`/`:177` is shallow/unsafe, `DatabaseBrowser.tsx:680` renders detail card after the full table instead of inline after selected row, `DatabaseBrowser.tsx:652` uses unauthenticated `window.open` download, `FileUpload.tsx:383` renders upload zone as a button requiring standby styling repair, and `task34-dashboard-qa.spec.ts:145` mocks all `/api/*` and `/v1/*` routes.
- Obsidian inventory found no native Obsidian support: `.md` maps to generic text in `loaders.py:73`, `_load_txt()` reads raw UTF-8 in `loaders.py:361`, CLI recursive directory ingestion exists in `cli.py:47`/`:60`, dashboard upload allows `.md` in `dashboard/backend/main.py:2670`, generic markdown structure parsing exists in `semantic_chunker.py:123` and `chunker.py:324`, graph/document/chunk metadata tables exist in `database/schema.sql:33`/`:66`/`:93`/`:151`/`:179`/`:207`, graph APIs exist in `dashboard/backend/main.py:1189`/`:3451`/`:3543`, and no first-party `obsidian`/`wikilink`/`backlink`/frontmatter/vault implementation was found.
- MCP inventory found no first-party MCP implementation or dependency in `src/` or `pyproject.toml`; existing canonical `/v1` routes expose documents/query/graphs/providers/evals/traces/feedback in `dashboard/backend/main.py:1106`/`:1125`/`:1189`/`:1201`/`:1353`/`:1366`/`:1392`, with service seams in `retrieval/service.py`, `provenance.py`, and `capabilities.py` suitable for adapter implementation.
- Review Queue inventory found strong backend foundations but no product surface: `CandidateFactStatus` exists in `src/triple_hybrid_rag/graph/fact_promotion.py:17`, `rag_candidate_facts` stores status/review/promotion metadata in `database/schema.sql:561`, tests cover pending/review-required/conflict/promotion/invalidation in `tests/test_graph_fact_promotion.py:69`, and no `/v1` dashboard review queue APIs were found in `dashboard/backend/main.py`.
- Claim-Level Provenance inventory found evidence/citation/fact foundations but no first-class claims: `EvidenceLink` has source spans in `contracts.py:311`, `Citation` exists in `contracts.py:370`, `ProvenanceRepository` stores evidence/facts/citations/traces in `provenance.py:86`, durable `rag_evidence_links`/`rag_candidate_facts`/`rag_answer_citations` exist in `database/schema.sql:531`/`:561`/`:631`, and `tests/test_provenance_contracts.py:99` verifies source-span evidence durability.
- Deterministic Wiki/Index Export inventory found no Markdown/JSON knowledge export: existing export is limited to OpenAPI via `scripts/export_openapi.py` and graph PNG export at `dashboard/frontend/src/components/GraphViewer.tsx:1396`; persisted documents/chunks/entities/relations/evidence/traces/evals/claims are the source of truth for export.
- Dashboard UX inventory found current navigation and workbench primitives but shallow inspectors: page switch in `dashboard/frontend/src/App.tsx:35`, static nav in `Sidebar.tsx:10`, RAG Studio workbench in `RagStudio.tsx:108`, raw evidence JSON at `RagStudio.tsx:172`, raw graph path JSON at `RagStudio.tsx:187`, and trace list only at `RagStudio.tsx:224`.
- Code-Aware Ingestion inventory found recursive generic ingestion and parser/chunk/provenance seams, but no first-party tree-sitter/AST dependency or symbol-aware implementation in `pyproject.toml` or `src/`; current CLI scanning is document-extension oriented and generic Markdown/code-block parsing is not symbol-aware.
- Governance CLI inventory found only `ingest` and `retrieve` subcommands in `src/triple_hybrid_rag/cli.py:43`, simple extension-based collection at `cli.py:93`, and CLI parser tests in `tests/test_multi_tenancy.py`; no governance command surface exists yet.
- Contradiction/Supersession inventory found adjacent primitives but no first-class chain support: temporal memory marks conflicts via `MemoryStatus.PENDING_CONFLICT` and `MemoryRecord.contradiction` in `src/triple_hybrid_rag/memory.py`; graph promotion detects conflicts and invalidates promoted facts in `src/triple_hybrid_rag/graph/fact_promotion.py`; `rag_temporal_memory` and `rag_candidate_facts` exist in `database/schema.sql`; citation stale-span handling exists, but no source/schema/test implementation of exact `supersedes_claim_id`, `contradicts_claim_id`, chain API, or claim-chain table was found.
- Docs say dashboard `/v1/*` API, provider readiness, ingestion, retrieval, graph, evals, traces, and feedback are required; many external providers were originally optional/scaffold, but user chose full implementation.

### Oracle Review (gaps addressed)
- Sequence contract honesty first, provider implementation second.
- Define “implemented provider” as real client construction, config schema, auth/secret handling, readiness check, tenant isolation, operation behavior, error mapping, and tests.
- Persist jobs/provenance/traces before Temporal/Langfuse/UI drilldown.
- Treat answer synthesis and verification as a separate critical path.
- Do not allow readiness to claim operational success without safe live checks.
- Obsidian should reuse current documents/chunks/entities/relations for v1: store `metadata.obsidian`, create `obsidian_note` and `obsidian_unresolved_note` entities, create `obsidian_links_to` and `obsidian_embeds` relations, and avoid normalized Obsidian tables until performance demands them.
- MCP should be a thin disabled-by-default read-only adapter over stabilized `/v1` services, with stdio first and optional FastAPI-mounted Streamable HTTP/SSE only when enabled.
- Review Queue should use `rag_candidate_facts` as the queue source, add explicit `approved`, `rejected`, and `superseded` statuses, require atomic state transitions/audit events, and keep approval separate from promotion.
- Claim-Level Provenance should be additive: add a `Claim` contract, stable deterministic claim IDs, `rag_claims`, and claim links to candidate facts/citations/evidence without rewriting `EvidenceLink`/`Citation` or implementing contradiction reasoning.
- Deterministic Wiki/Index Export should be read-only over existing tenant-scoped persisted state; API exports may write job state/bundle files, but must not mutate corpus, graph, claims, reviews, providers, or retrieval state.
- Dashboard UX should be a workflow workbench layer over stabilized `/v1` contracts; add navigation/page registry and surface-specific inspectors without broad redesign, editor, writeback, or client-only authoritative state.
- Code-Aware Ingestion should use a new explicit strategy/scanner/parser pipeline, separate code graph persistence, and `RAG_CODE_INGESTION_ENABLED=false` default; do not overload domain `rag_entities`/`rag_relations` with code symbols.
- Governance CLI should be a thin read-only command layer over shared governance services, not duplicated backend logic; `thr lint` means governance/data-contract lint, not source-code formatting/linting.

### Metis Review (gaps addressed)
- Define canonical `/v1/*` contracts and keep `/api/*` only as compatibility shims unless explicitly migrated.
- Bound provider implementation to project contracts, not every vendor feature.
- Use PostgreSQL as canonical persistence unless provider-specific storage is selected.
- No direct `.env` mutation from web requests.
- Every endpoint/provider needs happy-path and failure-path executable checks.
- Obsidian must be opt-in, read-only, idempotent by `tenant_id + vault_id + normalized_path + content_hash`, and protected by local path allow-roots plus upload archive sandboxing.
- MCP must be opt-in via `RAG_MCP_ENABLED=false` by default; tenant auth comes from transport/session claims, caller-provided `tenant_id` is only a requested scope, and all tools must share `/v1` policy/redaction/limits.
- Review Queue v1 must enforce tenant/reviewer policy from auth/session headers, not client-supplied `reviewed_by`; actions write append-only audit events and never physically delete rejected candidates.
- Claim-Level Provenance must define exact `claim_id`, `source_span_id`, `source_checksum`, `review_status`, `supersedes_claim_id`, and `contradicts_claim_id` semantics; same claim text from different source spans remains distinct in v1.
- Deterministic Wiki/Index Export must define artifact tree, stable slugs, canonical JSON/Markdown serialization, deterministic zip metadata, redaction profile, graph caps, manifest/hash rules, and tenant policy before implementation.
- Dashboard UX must use canonical `/v1` APIs/hooks, preserve tenant headers/policy, render corpus/evidence/claim/Markdown text as untrusted escaped content, and keep raw JSON only as optional debug detail.
- Code-Aware Ingestion must never execute code, start language servers, run package manager hooks, call the network, or index secrets/vendor/build artifacts; parser failures must be honest (`unsupported`, `degraded`, `parse_error`) and never emit fake symbols.
- Governance CLI must define stable JSON schemas, human-readable defaults, deterministic exit codes (`0` pass, `1` findings, `2` usage/config, `3` dependency unavailable, `4` unexpected error), tenant-scoped read-only DB checks, redaction, and no-mutation tests.

## Work Objectives
### Core Objective
Make the web server production-honest: no runtime fake providers, no placeholder content masquerading as real content, no hardcoded eval/answer/verification states, no in-memory-only web-visible state, and no frontend panels that imply unavailable/scaffold functionality is implemented.

### Deliverables
- Runtime/test provider registry split.
- Typed provider capability/readiness/config APIs.
- Safe live readiness probes.
- Full implementations for selected optional providers.
- Durable ingestion job/provenance/evidence/eval/trace/feedback storage.
- Grounded answer generation and verification.
- Canonical `/v1/*` backend and frontend migration.
- Database Browser and File Upload secondary bug fixes.
- Obsidian read-only vault sync from allowed backend-local paths and uploaded snapshots.
- Obsidian note/metadata/link/backlink graph visibility in API and dashboard.
- Read-only MCP adapter surface for query, chunk lookup, graph neighbors, schema validation, provenance checks, eval gate status, and ingestion status.
- First-class claim provenance contract/storage/linkage for candidate facts, citations, evidence spans, and Review Queue display.
- Ingestion Review Queue for candidate facts/relations with evidence drawer, policy gate results, conflict warnings, and auditable state transitions.
- Deterministic wiki/index export via CLI and canonical `/v1` API, sharing one exporter service and emitting reproducible Markdown/JSON/zip bundles.
- Workflow-focused dashboard surfaces for review, source browsing, evidence/claim inspection, graph status overlays, RAG Studio evidence drilldown, and export preview.
- Optional Code-Aware Ingestion Mode with safe repo scanning, AST-aware chunks, code file/module/symbol tables, dependency edges, blast-radius reports, retrieval metadata, and codebase wiki export.
- Governance CLI commands for environment/config doctor, governance lint, graph integrity, provenance integrity, eval gate status, wiki export wrapper, and stale claim reporting.
- Contradiction/Supersession Chains for tenant-local claim links, review/promote/invalidate workflow integration, read-only API/dashboard surfacing, export/governance stale-claim reporting, and regression coverage.
- Full automated and manual-agent QA evidence.

### Definition of Done (verifiable conditions with commands)
- `uv run pytest tests/ -q` passes or only documented env-gated external-provider tests skip because required env vars are absent.
- `uv run ruff check src/ tests/ dashboard/backend/` passes.
- `uv run mypy src/` passes or produces only pre-existing documented warnings unrelated to changed files.
- `cd dashboard/frontend && npm run build` passes.
- `cd dashboard/frontend && npm run lint` passes after frontend cleanup tasks.
- Real backend smoke: `curl -skS https://localhost:8009/v1/providers | jq` contains no runtime `fake` provider marked selectable/ready.
- Real backend smoke: `curl -skS https://localhost:8009/v1/evals | jq` returns persisted/computed gate states, not hardcoded `not_configured` samples.
- Real backend smoke: `/v1/query` returns generated answer metadata distinguishing retrieval evidence, answer generation, and verification status.
- Playwright real-backend smoke covers Providers, Query Interface, RAG Studio, Graph, Database Browser, traces, and feedback without route mocks.
- Obsidian smoke: syncing a fixture vault reports counts for notes, chunks, tags, links, backlinks, unresolved links, and graph edges; second sync is idempotent and does not duplicate documents/chunks/edges.
- MCP smoke: an MCP client lists exactly the eight approved read-only tools, proves disabled-by-default behavior, executes happy/failure paths under tenant policy, and confirms no mutation/admin tools are exposed.
- Review Queue smoke: seed a `review_required` candidate, list/detail it through `/v1/ingestion/review/candidate-facts`, approve/promote it into `/v1/graphs`, reject another candidate without graph materialization, and prove cross-tenant actions fail.
- Claim provenance smoke: persist claims linked to evidence/candidate facts/citations, prove stable ID behavior, prove review status/supersedes/contradicts fields round-trip, and prove cross-tenant claim links are rejected.
- Deterministic export smoke: export the same fixture twice and prove byte-identical logical Markdown/JSON files plus matching content hash, while cross-tenant rows, secrets, absolute paths, and unredacted traces are absent.
- Dashboard UX smoke: navigate all new workflow screens, open review/source/claim/evidence/export/graph inspectors, prove structured UI replaces raw JSON primary panels, and verify XSS-safe rendering without route mocks.
- Code-Aware Ingestion smoke: with feature disabled, code mode refuses safely; when enabled, fixture Python/TS projects produce expected chunks/symbols/edges/blast-radius/wiki output while secrets/vendor/build artifacts are excluded.
- Governance CLI smoke: all seven commands parse, emit human and `--json` output, map pass/warn/error/dependency failures to deterministic exit codes, redact secrets/paths, and do not mutate DB rows.
- Contradiction/Supersession smoke: fixture claims can be linked as `supersedes`, `contradicts`, and `invalidates` within one tenant; cross-tenant links fail; chain status appears in `/v1` claim/review/graph/export/governance surfaces; stale-claim checks report without mutation.

### Must Have
- Test fakes are allowed only in test registries, fixtures, explicit dev/test profile, or mocked frontend stories/tests.
- Production/runtime APIs must never silently choose `fake` as selected provider.
- Scaffold providers must either be fully implemented by this plan or unavailable until configured and passing readiness.
- Secrets must never render raw in the frontend DOM, API payloads, logs, traces, or evidence files.
- External readiness probes must enforce SSRF protections, host allow/deny lists, timeouts, no lifecycle mutation by default, and redaction.
- `/v1/*` is the canonical dashboard contract; `/api/*` remains only compatibility where explicitly listed.
- Obsidian v1 is read-only sync only: no vault file writes, no destructive deletion, no live watcher, no plugin execution, no Canvas/Dataview emulation, and no frontend markdown renderer parity requirement.
- Obsidian sync uses explicit mode/API/config and must not change generic `.md` ingestion behavior.
- MCP Feature A is read-only with respect to corpus/config/provider/admin state; query/audit trace writes are allowed only if they happen through the same redacted canonical `/v1/query` behavior.
- MCP exposes exactly eight tools in Feature A: `thr_query`, `thr_get_chunk`, `thr_multi_get`, `thr_graph_neighbors`, `thr_schema_validate`, `thr_provenance_check`, `thr_eval_gate_status`, `thr_ingestion_status`.
- Review Queue v1 is candidate facts/relations only: queued items come from `rag_candidate_facts`; states include `candidate_pending`, `review_required`, `approved`, `rejected`, `promoted`, `conflict_detected`, `superseded`, `invalidated`, and `deleted`; reviewer permission is a tenant-scoped policy check requiring authenticated subject headers.
- Claim-Level Provenance v1 is identity/storage/display plumbing only: no automated contradiction reasoning, no claim clustering, no confidence calibration, no retrieval ranking changes, and no answer generation redesign.
- Deterministic Wiki/Index Export v1 exports only existing persisted state: no LLM summaries/generation, no editor, no Obsidian writeback, no graph/review mutation, and no raw trace dump.
- Dashboard UX v1 is workflow-specific: page registry/navigation, Review Queue, Source Browser, Claim/Evidence inspector, RAG Studio evidence inspector, graph overlays, and Export Preview only.
- Code-Aware Ingestion v1 is optional and disabled by default; supported languages are Python and TypeScript/JavaScript only; unsupported files use configured fallback or skip with explicit parser status.
- Governance CLI v1 is read-only: `doctor`, `lint`, `graph-check`, `provenance-check`, `eval-gates`, `export-wiki`, `stale-claims`; `export-wiki` may write only to explicit `--output`, otherwise stdout.
- Contradiction/Supersession v1 is tenant-local and explicit: accepted link types are `supersedes`, `contradicts`, and `invalidates`; links originate from deterministic review/promote/invalidate/import metadata, never from unreviewed semantic guessing; `contradicts` means disputed, not globally false; superseded/disputed/invalidated claims remain stored and auditable.

### Must NOT Have
- No direct `.env` mutation from a web request.
- No OCR placeholder text stored as searchable document content.
- No heuristic entity fallback without explicit status/confidence/provenance.
- No snippet-as-answer masquerading as generated answer.
- No `verification_status=evidence_ready` meaning factual verification.
- No raw JSON dumps as the only UI for citations/evidence/graph paths.
- No provider “ready” state based only on policy/config shape.
- No Obsidian vault writeback, file mutation, link rewriting, live file watching, plugin dependency, Canvas/Dataview/Tasks full emulation, or normalized Obsidian tables for v1.
- No local path import outside configured allowed roots; no symlink escape, path traversal, zip-slip, nested archive extraction, or unsupported extension ingestion.
- No MCP ingestion mutation, reindex, delete, provider configuration, feedback submission, eval mutation, arbitrary filesystem access, lifecycle operations, admin tools, unbounded chunk output, unbounded graph dumps, or direct DB access bypassing policy checks.
- No generated wiki-summary review, free-form graph editing, batch approve/reject, physical deletion on reject, client-supplied reviewer identity trust, raw HTML rendering of candidate/evidence text, or silent promotion of low-evidence/conflicted candidates.
- No use of metadata as the primary store for required claim fields, no merging identical claim text across different source spans, no treating `contradicts_claim_id` as verified contradiction, no `review_status=approved` auto-promoting graph facts, and no raw claim/source text in logs.
- No nondeterministic export ordering, wall-clock values inside deterministic content hashes, user/source filename path traversal, unbounded graph exports, raw secrets/provider credentials/absolute paths/raw image bytes/unredacted sensitive traces, or unreviewed facts presented as authoritative.
- No Markdown editing/writeback, Obsidian writeback, generated wiki editing, free-form graph editing, broad design-system/theme overhaul, auth redesign, animation/polish-only tasks, client-only authoritative review/tag/export state, or `dangerouslySetInnerHTML` for untrusted content.
- No live repo watchers, automatic editing/refactoring/PR generation, package-manager/build/test execution, full LSP replacement, broad language support, default code ingestion, speculative call graph edges, source execution, or fake symbol/edge creation.
- No governance CLI `gc`, repair, reindex, push, sync, auto-fix, provider config mutation, ingestion mutation, graph mutation, review queue mutation, schema changes, audit writes, or live LLM/API eval runs by default.
- No automated contradiction inference engine, ontology-backed truth maintenance, claim clustering, confidence calibration, retrieval ranking changes, answer-generation changes, cross-tenant claim links, graph editing, automatic deletion/hiding of superseded claims, or treating `contradicts` as a globally verified truth verdict.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: tests-after + QA with pytest, ruff, mypy, npm build/lint, Vitest/component tests where added, and Playwright real-backend smoke.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.sisyphus/evidence/task-{N}-{slug}.{ext}`.
- External provider live checks are env-gated: tests must skip with explicit reason when required credentials/services are absent; mocked contract tests must still run.

## Execution Strategy
### Parallel Execution Waves
> Target: 5-8 tasks per wave. <3 per wave (except final) = under-splitting.
> Extract shared dependencies as Wave-1 tasks for max parallelism.

Wave 1: Task 1 contract inventory; Task 2 provider registry split; Task 3 config/secrets model; Task 4 persistence schema; Task 5 readiness conditions.
Wave 2: Task 6 baseline providers; Task 7 vector providers; Task 8 graph providers; Task 9 memory providers; Task 10 web-search providers; Task 11 Temporal; Task 12 Langfuse.
Wave 3: Task 13 durable ingestion/provenance; Task 14 parser/OCR cleanup; Task 15 entity fallback/status; Task 16 answer synthesis; Task 17 verification/evals; Task 18 retrieval error/evidence semantics.
Wave 4: Task 19 canonical `/v1` backend route completion; Task 20 frontend provider panel; Task 21 RAG Studio; Task 22 legacy frontend migration; Task 23 operational/config/tenant UI.
Wave 5: Task 24 API typegen/docs; Task 25 E2E/integration test harness; Task 26 regression cleanup and route mock separation; Task 27 secondary UI bugfixes.
Wave 6: Task 28 Obsidian contract/parser; Task 29 vault source acquisition/security; Task 30 idempotent sync/metadata ingestion; Task 31 Obsidian graph relations; Task 32 Obsidian API contracts; Task 33 Obsidian dashboard surfaces; Task 34 Obsidian e2e/security regression suite.
Wave 7: Task 35 MCP contract/config/transport; Task 36 MCP read-only tool adapter implementation; Task 37 MCP docs/smoke/regression suite.
Wave 8: Task 38 Review Queue contract/state machine/API; Task 39 Review Queue dashboard; Task 40 Review Queue docs/types/e2e/security regression suite.
Wave 9: Task 41 Claim contract/stable ID/schema; Task 42 Claim persistence/linkage/API integration; Task 43 Claim provenance docs/dashboard/review queue regression coverage.
Wave 10: Task 44 Wiki/export contract and canonicalization; Task 45 exporter service and CLI; Task 46 canonical export API/download; Task 47 export docs/smoke/security regression suite.
Wave 11: Task 48 dashboard page registry/navigation; Task 49 Source Browser + shared Claim/Evidence inspector; Task 50 structured RAG Studio citation/evidence inspector; Task 51 graph status/supersession overlays; Task 52 Export Preview; Task 53 dashboard UX docs/types/e2e regression suite.
Wave 12: Task 54 code ingestion config/capability/contract; Task 55 safe code source scanner; Task 56 Python + TS/JS AST chunking; Task 57 code graph persistence; Task 58 code retrieval/provenance; Task 59 blast-radius reports; Task 60 codebase wiki export; Task 61 code ingestion docs/security/e2e regression suite.
Wave 13: Task 62 governance CLI framework/output contract; Task 63 `thr doctor` + `thr lint`; Task 64 `thr graph-check` + `thr provenance-check`; Task 65 `thr eval-gates` + `thr stale-claims`; Task 66 `thr export-wiki` wrapper; Task 67 governance CLI docs; Task 68 governance CLI regression/no-mutation suite.
Wave 14: Task 69 contradiction/supersession chain contract/schema; Task 70 review/promotion integration and audit; Task 71 read-only chain API/dashboard surfacing; Task 72 export/governance/docs/regression coverage.
Wave 15: Final verification wave.

### Dependency Matrix (full, all tasks)
- T1 blocks all tasks.
- T2 blocks T5-T12, T20, T24-T26.
- T3 blocks T5-T12, T20, T23.
- T4 blocks T11, T12, T13, T17, T19, T21, T25.
- T5 blocks T6-T12 and T20.
- T6-T12 block T20 and provider portions of T25.
- T13-T15 block ingestion/provenance portions of T16-T19 and T21-T22.
- T16-T18 block T19 and RAG Studio QA in T21.
- T19 blocks T21-T26.
- T20-T23 block T25-T26.
- T24 supports T20-T23 and blocks final docs acceptance.
- T25-T27 block T33-T34 and final verification.
- T28 blocks T30-T34.
- T29 blocks T30, T32-T34.
- T30 blocks T31-T34.
- T31 blocks T32-T34.
- T32 blocks T33-T34.
- T33-T34 block final verification.
- T35 blocks T36-T37.
- T36 blocks T37.
- T35-T37 are blocked by T3, T4, T13, T17, T18, T19 and block final verification.
- T38 blocks T39-T40.
- T39 blocks T40.
- T38-T40 are blocked by T4, T13, T15, T17, T19, T22 and block final verification.
- T41 blocks T42-T43.
- T42 blocks T43.
- T41-T43 are blocked by T4, T13, T16, T17, T19, T38 and block final verification.
- T44 blocks T45-T47.
- T45 blocks T46-T47.
- T46 blocks T47.
- T44-T47 are blocked by T4, T13, T17, T19, T24, T38-T43 and block final verification.
- T48 blocks T49-T53.
- T49 blocks T50-T53.
- T50-T52 block T53.
- T48-T53 are blocked by T22, T24, T27, T38-T47 and block final verification.
- T54 blocks T55-T61.
- T55 blocks T56-T61.
- T56 blocks T57-T61.
- T57 blocks T58-T61.
- T58 blocks T59-T61.
- T59-T60 block T61.
- T54-T61 are blocked by T3, T4, T13, T24, T44-T47 and block final verification.
- T62 blocks T63-T68.
- T63 blocks T67-T68.
- T64-T66 block T67-T68.
- T62-T68 are blocked by T3, T4, T13, T17, T24, T38-T47, T54-T61 and block final verification.
- T69 blocks T70-T72.
- T70 blocks T71-T72.
- T71 blocks T72.
- T69-T72 are blocked by T4, T13, T19, T24, T38-T43, T44-T53, T62-T68 and block final verification.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 5 tasks → deep, unspecified-high.
- Wave 2 → 7 tasks → deep, ultrabrain for provider architecture if needed.
- Wave 3 → 6 tasks → deep, unspecified-high.
- Wave 4 → 5 tasks → visual-engineering, deep.
- Wave 5 → 4 tasks → writing, unspecified-high, visual-engineering.
- Wave 6 → 7 tasks → deep, unspecified-high, visual-engineering.
- Wave 7 → 3 tasks → deep, unspecified-high, writing.
- Wave 8 → 3 tasks → deep, visual-engineering, unspecified-high.
- Wave 9 → 3 tasks → deep, unspecified-high, visual-engineering.
- Wave 10 → 4 tasks → deep, unspecified-high, writing.
- Wave 11 → 6 tasks → visual-engineering, unspecified-high.
- Wave 12 → 8 tasks → deep, unspecified-high, writing.
- Wave 13 → 7 tasks → deep, unspecified-high, writing.
- Wave 14 → 4 tasks → deep, unspecified-high, visual-engineering, writing.
- Wave 15 → 4 final review agents.

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Create canonical fake/placeholder inventory and `/v1` contract ledger

  **What to do**: Create a tracked runtime inventory source such as `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` plus test fixture metadata listing each fake/mock/scaffold/placeholder item found in research. Classify each as `runtime fake`, `test fake`, `placeholder backend`, `placeholder frontend`, `scaffold provider`, `documentation drift`, or `intentional compatibility shim`. Define canonical `/v1/*` endpoints and explicit compatibility status for `/api/*` routes. Include provider minimum implementation contract: config schema, client creation, readiness, operations, tenant isolation, errors, tests.
  **Must NOT do**: Do not delete fakes yet; do not change runtime behavior in this task except adding tests that document current leakage if needed.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: documentation/contract ledger with technical references.
  - Skills: `[]` - No skill required.
  - Omitted: `visual-engineering` - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: all tasks | Blocked By: none

  **References**:
  - Pattern: `README.md:1` - current required/optional provider posture.
  - Pattern: `dashboard/README.md:3` - dashboard required surfaces.
  - Pattern: `docs/api-reference.md:28` - canonical `/v1/*` endpoints.
  - Finding: `.sisyphus/plans/web-server-real-implementation.md:43` - consolidated research summary in this plan.

  **Acceptance Criteria**:
  - [ ] `uv run python scripts/export_openapi.py --check` passes or ledger documents exact OpenAPI drift to fix in later tasks.
  - [ ] `uv run pytest tests/test_docs_consistency.py -q` passes after adding/updating docs consistency expectations.
  - [ ] Ledger contains every research finding from backend, frontend, tests, docs, Oracle, and Metis summaries.

  **QA Scenarios**:
  ```
  Scenario: Ledger classifies runtime fakes
    Tool: Bash
    Steps: Run `uv run python - <<'PY'` to parse the ledger text and assert required class labels exist for provider fake leakage, snippet answer, hardcoded evals, frontend legacy routes, and mocked e2e.
    Expected: Script exits 0 and prints all required classes found.
    Evidence: .sisyphus/evidence/task-1-ledger-classes.txt

  Scenario: Missing classification fails docs check
    Tool: Bash
    Steps: Run docs consistency tests added by this task against the ledger.
    Expected: Tests fail if any required classification heading is missing; pass in final code.
    Evidence: .sisyphus/evidence/task-1-ledger-docs-test.txt
  ```

  **Commit**: YES | Message: `docs(web): inventory incomplete runtime surfaces` | Files: docs/tests only

- [x] 2. Split runtime provider registry from test fake registry

  **What to do**: Refactor `src/triple_hybrid_rag/providers.py` so default runtime registry excludes `fake` providers. Move fake registration behind explicit `build_test_provider_registry()` or `enable_test_providers=True` constructor path used only by tests. Add metadata fields `test_only`, `scaffold`, `production_ready`, and `requires_configuration` to `ProviderCapabilities`. Change `/v1/providers` and `/v1/providers/config` to use runtime registry unless `RAG_PROVIDER_TEST_MODE=true` in non-production. Update tests to inject test registry explicitly.
  **Must NOT do**: Do not leave `fake` in `registry.allowed_values()` for runtime mode; do not break tests that intentionally use fakes.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: provider architecture and test refactor.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend/test only.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: T5-T12, T20, T24-T26 | Blocked By: T1

  **References**:
  - Runtime leak: `src/triple_hybrid_rag/providers.py:1179` - `_register_fake_factories` registers fake for most kinds.
  - Runtime leak: `dashboard/backend/main.py:1201` - `/v1/providers` enumerates registry values.
  - Runtime leak: `dashboard/backend/main.py:1239` - `/v1/providers/config` enumerates registry options.
  - Test pattern: `tests/contracts/fake_providers.py:33` - legitimate no-network fake support.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_provider_factories.py tests/contracts/test_fake_providers.py dashboard/backend/tests/test_provider_config_api.py -q` passes.
  - [ ] New test asserts runtime registry contains no `fake` provider values by default.
  - [ ] New test asserts explicit test registry contains `fake` provider values for test-only contract tests.

  **QA Scenarios**:
  ```
  Scenario: Runtime provider list excludes fake
    Tool: Bash
    Steps: Start backend, run `curl -skS https://localhost:8009/v1/providers | jq '.. | strings'`.
    Expected: Output contains no standalone `fake` provider marked selectable or ready.
    Evidence: .sisyphus/evidence/task-2-runtime-providers.json

  Scenario: Test registry still supports fake
    Tool: Bash
    Steps: Run focused fake-provider contract tests.
    Expected: Fake provider tests pass through explicit test registry, not runtime registry.
    Evidence: .sisyphus/evidence/task-2-test-registry.txt
  ```

  **Commit**: YES | Message: `fix(providers): isolate fake providers from runtime registry` | Files: `src/triple_hybrid_rag/providers.py`, provider tests, dashboard backend tests

- [x] 3. Replace fake selected-provider fallbacks and direct `.env` mutation with typed runtime config

  **What to do**: Add explicit provider config fields/defaults for every provider kind or a DB-backed `rag_runtime_config` table for dashboard-managed overrides. Selected provider fallback must be `postgres`, `local_file`, `db`, `disabled`, or a documented baseline per kind, never `fake`. Replace `POST /api/config` direct `.env` writes with validated runtime config update semantics: allow non-secret values in DB override, secret values only by env var reference or write-only secret handle. Preserve `/api/config` as compatibility shim returning masked values and scope (`global` vs `tenant`).
  **Must NOT do**: Do not store raw API keys in plaintext DB fields; do not write `.env` from web requests.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: config, security, migrations.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend first; UI later in T23.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: T5-T12, T20, T23 | Blocked By: T1

  **References**:
  - Runtime fallback: `src/triple_hybrid_rag/providers.py:65` - `CONFIG_FIELD_BY_KIND` missing fields.
  - Runtime fallback: `src/triple_hybrid_rag/providers.py:1565` - configured provider fallback behavior.
  - Placeholder/risk: `dashboard/backend/main.py:1785` - direct `.env` mutation.
  - Existing config: `src/triple_hybrid_rag/config.py:270` onward - provider config fields.

  **Acceptance Criteria**:
  - [ ] Runtime selected provider for every provider kind is never `fake` unless explicit test mode is active.
  - [ ] `POST /api/config` no longer mutates `.env`; compatibility route returns structured error or persisted override result.
  - [ ] Secret-like keys are masked in `/api/config`, `/v1/providers/config`, logs, and frontend tests.
  - [ ] `uv run pytest tests/test_config_migration.py dashboard/backend/tests/test_provider_config_api.py -q` passes.

  **QA Scenarios**:
  ```
  Scenario: Config API cannot leak secrets
    Tool: Bash
    Steps: Seed runtime config with a value named `brave_api_key=super-secret-test-value`; call config/provider endpoints.
    Expected: Raw secret string is absent; response shows masked/write-only metadata.
    Evidence: .sisyphus/evidence/task-3-secret-redaction.json

  Scenario: Fake fallback blocked
    Tool: Bash
    Steps: Run Python snippet creating default settings and provider config payload for every provider kind.
    Expected: No selected provider is `fake`; unconfigured optional providers show `disabled` or `configured=false`.
    Evidence: .sisyphus/evidence/task-3-no-fake-fallback.txt
  ```

  **Commit**: YES | Message: `fix(config): replace fake provider fallbacks with typed runtime config` | Files: config, backend config/provider routes, tests, migrations

- [x] 4. Add durable persistence for jobs, provenance, traces, feedback, evals, readiness, and runtime config

  **What to do**: Extend `database/schema.sql` and startup schema upgrades for durable `rag_workflow_jobs`, provenance receipts/evidence/source spans, query traces, feedback, eval runs/gates, provider readiness snapshots, and runtime config overrides. Replace process-local defaults in backend construction with DB-backed repositories. Add migration/backfill logic for existing local DBs.
  **Must NOT do**: Do not depend on in-memory dicts for any web-visible status; do not require infrastructure beyond Postgres baseline for local mode.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: DB schema and service construction.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: T11, T12, T13, T17, T19, T21, T25 | Blocked By: T1

  **References**:
  - Placeholder: `dashboard/backend/main.py:432` - in-memory ingestion jobs.
  - Existing schema pattern: `dashboard/backend/main.py:112` - `_ensure_dashboard_schema` idempotent local upgrades.
  - Placeholder: `src/triple_hybrid_rag/ingestion/service.py:456` - in-memory provenance default.
  - Existing DB schema: `database/schema.sql:669` - `rag_workflow_jobs` table.

  **Acceptance Criteria**:
  - [ ] Backend restart preserves ingestion job status, traces, feedback, eval runs, provider readiness, and config overrides.
  - [ ] `uv run pytest tests/test_workflow_jobs.py tests/test_query_traces.py tests/test_provenance_contracts.py -q` passes with new persistence cases.
  - [ ] New migration tests validate idempotent schema upgrades.

  **QA Scenarios**:
  ```
  Scenario: Ingestion job survives backend restart
    Tool: Bash
    Steps: Start backend, create a test ingestion job, restart backend, call job status endpoint.
    Expected: Same job ID and status are returned from DB-backed store.
    Evidence: .sisyphus/evidence/task-4-job-restart.json

  Scenario: Provider readiness snapshot persists
    Tool: Bash
    Steps: Run readiness check for an unconfigured provider, restart backend, list readiness history.
    Expected: Last snapshot is visible with timestamp and reason.
    Evidence: .sisyphus/evidence/task-4-readiness-persist.json
  ```

  **Commit**: YES | Message: `feat(web): persist dashboard runtime state` | Files: schema, backend stores, tests

- [x] 5. Implement condition-based provider readiness with safe live probes

  **What to do**: Redesign `/v1/providers/readiness` and provider config payloads to return condition arrays: `Configured`, `PolicyAllowed`, `EndpointSafe`, `Reachable`, `Authenticated`, `ModelCompatible`, `DimensionsCompatible`, `Ready`. Add safe probe interface per provider kind. Probes must enforce SSRF guards from `dashboard/backend/main.py` unsafe host logic, timeout budgets, redaction, no lifecycle mutation, and optional `connection_attempted=true` only when actually connected. Store readiness snapshots from T4.
  **Must NOT do**: Do not mark provider `ready` based only on config shape; do not connect to blocked/private endpoints.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: security-sensitive provider readiness contract.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: T6-T12, T20 | Blocked By: T2, T3

  **References**:
  - Placeholder: `dashboard/backend/main.py:1028` - `_provider_readiness_payload` policy/config-only.
  - Placeholder: `dashboard/backend/main.py:1077` - external provider warnings.
  - Placeholder: `dashboard/backend/main.py:1333` - lifecycle controls always false.
  - Security pattern: `dashboard/backend/main.py:69` - unsafe provider hostnames.

  **Acceptance Criteria**:
  - [ ] Readiness API returns condition objects for all provider kinds.
  - [ ] Unsafe endpoints are blocked before network I/O.
  - [ ] Missing key, invalid key, timeout, 429, 5xx, dimension mismatch, and success cases have tests.
  - [ ] `uv run pytest tests/test_provider_endpoint_security.py dashboard/backend/tests/test_provider_config_api.py -q` passes.

  **QA Scenarios**:
  ```
  Scenario: Unsafe endpoint blocked
    Tool: Bash
    Steps: POST readiness request with endpoint `http://169.254.169.254/latest/meta-data`.
    Expected: `EndpointSafe=False`, `connection_attempted=false`, HTTP 200/400 per contract, no network attempt.
    Evidence: .sisyphus/evidence/task-5-unsafe-endpoint.json

  Scenario: Provider timeout degrades clearly
    Tool: Bash
    Steps: Use mocked slow HTTP server/provider probe exceeding timeout.
    Expected: `Reachable=False`, reason `timeout`, redacted config, persisted readiness snapshot.
    Evidence: .sisyphus/evidence/task-5-timeout.json
  ```

  **Commit**: YES | Message: `feat(providers): add condition based readiness probes` | Files: backend provider readiness, provider interfaces, tests

- [x] 6. Implement and set honest baseline providers for local/Postgres runtime

  **What to do**: Ensure production/local default providers are real: Postgres pgvector vector store, Postgres FTS lexical store, SQL graph store, local file object storage, DB workflow provider, DB/OTel observability, DocumentLoader parser, configured OCR provider, local_vrag/Jina/OpenAI embedding/rerank/LLM where configured. Add config defaults and provider capability metadata. Baseline must be enough for dashboard without optional external providers.
  **Must NOT do**: Do not use fake providers as local defaults; do not mark optional external providers as ready by default.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: baseline provider conformance.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T20, T25 | Blocked By: T2-T5

  **References**:
  - Baseline docs: `README.md:1` - Postgres pgvector, SQL graph, dashboard required.
  - Store adapters: `src/triple_hybrid_rag/retrieval/stores.py:130` and `:225` - Postgres search functions.
  - Existing object storage: `src/triple_hybrid_rag/object_storage.py`.
  - Provider registry: `src/triple_hybrid_rag/providers.py`.

  **Acceptance Criteria**:
  - [ ] `/v1/providers/config` shows baseline providers selected and configured/unconfigured accurately.
  - [ ] Baseline ingestion/query works with only Postgres + local configured model server.
  - [ ] `uv run pytest tests/contracts/test_provider_factories.py tests/contracts/test_vector_store_contract.py tests/contracts/test_lexical_store_contract.py -q` passes.

  **QA Scenarios**:
  ```
  Scenario: Baseline provider selection is real
    Tool: Bash
    Steps: Call `/v1/providers/config` in default local config.
    Expected: Selected vector/lexical/graph/workflow/object/observability providers are real baseline names, never `fake`.
    Evidence: .sisyphus/evidence/task-6-baseline-providers.json

  Scenario: Baseline retrieval uses Postgres stores
    Tool: Bash
    Steps: Ingest small markdown fixture and query `/v1/query`.
    Expected: Search results return from Postgres lexical/semantic channels with trace provider payload matching baseline providers.
    Evidence: .sisyphus/evidence/task-6-baseline-query.json
  ```

  **Commit**: YES | Message: `feat(providers): establish real baseline runtime providers` | Files: providers, config, tests, docs

- [x] 7. Fully implement Qdrant and Weaviate vector providers

  **What to do**: Replace injected-client scaffolds with concrete Qdrant and Weaviate adapters: client creation from typed config, collection/index creation, tenant/collection namespace mapping, vector dimensions, metadata filters, upsert, search, delete, health/readiness, error mapping, and close lifecycle. Add optional compose/profile docs or env-gated live tests. Preserve Postgres as baseline.
  **Must NOT do**: Do not count wrappers requiring externally injected clients as complete; do not leak cross-tenant vectors.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: external vector store adapters and integration tests.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T20, T25 | Blocked By: T2-T5

  **References**:
  - Scaffold: `src/triple_hybrid_rag/providers.py:1029` - Qdrant/Weaviate registration marked scaffold.
  - Scaffold: `src/triple_hybrid_rag/retrieval/stores.py:310` - external vector store wrappers.
  - Schema contract: `database/schema.sql:317` - semantic search shape to preserve at app level.
  - Tests: `tests/contracts/test_vector_store_contract.py`.

  **Acceptance Criteria**:
  - [ ] Unit/contract tests pass for Qdrant and Weaviate with mocked clients.
  - [ ] Env-gated live tests pass when `QDRANT_URL` or `WEAVIATE_URL` is set.
  - [ ] Readiness reports dimensions/collection state accurately.
  - [ ] Tenant filters are included in every query/upsert/delete.

  **QA Scenarios**:
  ```
  Scenario: Qdrant vector CRUD and search
    Tool: Bash
    Steps: Run `QDRANT_URL=http://localhost:6333 uv run pytest tests/integration/test_qdrant_provider.py -q` when service is available; otherwise assert skip reason.
    Expected: Upsert/search/delete works with tenant filter and correct dimensions, or explicit env skip.
    Evidence: .sisyphus/evidence/task-7-qdrant.txt

  Scenario: Weaviate readiness catches dimension mismatch
    Tool: Bash
    Steps: Run mocked readiness test with configured dimension 768 vs store dimension 1024.
    Expected: `DimensionsCompatible=False`, provider not ready.
    Evidence: .sisyphus/evidence/task-7-weaviate-dimension.txt
  ```

  **Commit**: YES | Message: `feat(providers): implement qdrant and weaviate vector stores` | Files: stores/providers/config/tests/docs

- [x] 8. Fully implement Neo4j graph provider

  **What to do**: Implement Neo4j adapter with driver creation, schema constraints/indexes, tenant/collection scoping, entity/relation writes, neighborhood/path traversal, chunk/evidence mapping, health/readiness, auth/timeouts, close lifecycle, and error mapping. Add `/v1/graphs` compatibility layer so SQL graph and Neo4j produce the same frontend contract.
  **Must NOT do**: Do not expose Neo4j as ready without driver/auth/schema validation; do not replace SQL graph baseline.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph backend adapter and schema mapping.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T19, T20, T25 | Blocked By: T2-T5

  **References**:
  - Scaffold: `src/triple_hybrid_rag/providers.py:1083` - Neo4j graph provider registration.
  - Scaffold: `src/triple_hybrid_rag/graph/backends.py:1` - graph backend interfaces.
  - SQL baseline: `src/triple_hybrid_rag/graph/sql_fallback.py`.
  - Frontend consumer: `dashboard/frontend/src/components/GraphViewer.tsx:1272`.

  **Acceptance Criteria**:
  - [ ] Neo4j mocked contract tests cover write, query, traversal, health, and errors.
  - [ ] Env-gated live test passes with `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`.
  - [ ] `/v1/graphs` returns same node/edge schema for SQL and Neo4j providers.

  **QA Scenarios**:
  ```
  Scenario: Neo4j graph traversal preserves tenant isolation
    Tool: Bash
    Steps: Seed tenant A and B graph data in mocked/live adapter; query tenant A paths.
    Expected: Tenant B nodes/edges never appear.
    Evidence: .sisyphus/evidence/task-8-neo4j-tenant.txt

  Scenario: Neo4j unavailable reports not ready
    Tool: Bash
    Steps: Run readiness with invalid URI.
    Expected: `Reachable=False`, sanitized error reason, no dashboard crash.
    Evidence: .sisyphus/evidence/task-8-neo4j-unavailable.json
  ```

  **Commit**: YES | Message: `feat(providers): implement neo4j graph backend` | Files: graph/providers/config/tests/docs

- [x] 9. Fully implement Graphiti and Mem0 memory providers

  **What to do**: Implement memory-provider adapters for Graphiti and Mem0 with typed config, client creation, tenant/subject scoping, memory CRUD, search, delete/retention, readiness, auth/timeouts, and error mapping. Ensure memory graph data is explicitly separate from corpus graph data as docs require. Add web API exposure only through readiness/provider config unless memory-backed retrieval is enabled by gate.
  **Must NOT do**: Do not mix personal/temporal memory with document corpus graph; do not enable memory retrieval by default without eval/policy gate.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: memory semantics, privacy, provider adapters.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T20, T25 | Blocked By: T2-T5

  **References**:
  - Scaffold: `src/triple_hybrid_rag/providers.py:1111` - Graphiti/Mem0 memory providers.
  - Existing temporal memory schema: `database/schema.sql:265`.
  - Existing memory module: `src/triple_hybrid_rag/memory.py`.
  - Docs: `docs/ENHANCEMENT_GUIDE.md:24` - memory providers optional/scaffold.

  **Acceptance Criteria**:
  - [ ] Contract tests cover create/search/update/delete/retention per provider.
  - [ ] Provider readiness checks config/auth/reachability without leaking secrets.
  - [ ] Memory retrieval remains disabled unless feature flags/eval gates allow it.

  **QA Scenarios**:
  ```
  Scenario: Mem0 memory CRUD is tenant scoped
    Tool: Bash
    Steps: Run mocked Mem0 contract tests creating memories for tenant A and B.
    Expected: Search tenant A returns only tenant A memories.
    Evidence: .sisyphus/evidence/task-9-mem0-tenant.txt

  Scenario: Graphiti unavailable does not affect corpus graph
    Tool: Bash
    Steps: Configure invalid Graphiti endpoint and query `/v1/graphs` using SQL graph.
    Expected: Corpus graph still works; Graphiti readiness shows unavailable.
    Evidence: .sisyphus/evidence/task-9-graphiti-degrade.json
  ```

  **Commit**: YES | Message: `feat(providers): implement graphiti and mem0 memory adapters` | Files: memory/providers/config/tests/docs

- [x] 10. Fully implement Brave and Exa web search providers

  **What to do**: Complete Brave and Exa providers with typed config, API client calls, timeout/rate-limit handling, query/result schema normalization, citation/source metadata, tenant policy gates, SSRF and blocked-host validation for result URLs, readiness probes, and env-gated live tests. Include SearXNG readiness parity if present in config so all web-search providers share one contract.
  **Must NOT do**: Do not enable web search by default; do not allow arbitrary result fetching/crawling from provider results in this task.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: external APIs, security, policy.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T20, T25 | Blocked By: T2-T5

  **References**:
  - Scaffold: `src/triple_hybrid_rag/providers.py:1156` - Brave/Exa registration.
  - Fake: `src/triple_hybrid_rag/web_search.py:149` - `FakeWebSearchProvider`.
  - Policy docs: `docs/ARCHITECTURE.md:37` - web search disabled/gated.
  - Security tests: `tests/test_web_search_security.py`.

  **Acceptance Criteria**:
  - [ ] Mocked tests cover success, missing key, invalid key, timeout, 429, malformed response, and blocked result host.
  - [ ] Env-gated live tests pass with `BRAVE_API_KEY` and `EXA_API_KEY`.
  - [ ] Web search provider results include normalized citations/source URIs and policy metadata.

  **QA Scenarios**:
  ```
  Scenario: Brave API rate limit is explicit
    Tool: Bash
    Steps: Run mocked Brave provider test returning HTTP 429.
    Expected: Provider returns structured rate-limit error; readiness/query does not mark ready.
    Evidence: .sisyphus/evidence/task-10-brave-429.txt

  Scenario: Exa result host blocklist enforced
    Tool: Bash
    Steps: Mock Exa result URL on blocked host and run web search normalization.
    Expected: Blocked result is removed or marked denied with reason.
    Evidence: .sisyphus/evidence/task-10-exa-blocked-host.txt
  ```

  **Commit**: YES | Message: `feat(providers): implement brave and exa web search` | Files: web_search/providers/config/tests/docs

- [x] 11. Fully implement Temporal workflow provider

  **What to do**: Implement Temporal provider with typed config, client creation, namespace/task queue config, workflow submission/status/cancel/retry semantics mapped to existing `rag_workflow_jobs`, idempotency keys, readiness, error handling, and DB fallback. Add migration path so dashboard can use DB workflow provider locally and Temporal when configured.
  **Must NOT do**: Do not replace DB job store for local baseline; do not start workflows without durable job IDs and retry policy.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: workflow orchestration and idempotency.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T13, T19, T25 | Blocked By: T2-T5

  **References**:
  - Fake: `src/triple_hybrid_rag/providers.py:736` - `FakeWorkflowProvider`.
  - Docs: `docs/ARCHITECTURE.md:38` - Temporal optional.
  - Existing workflow jobs: `src/triple_hybrid_rag/workflows.py`.
  - Schema: `database/schema.sql:669` - `rag_workflow_jobs`.

  **Acceptance Criteria**:
  - [ ] Mocked Temporal tests cover submit/status/cancel/retry/idempotency.
  - [ ] Env-gated live tests pass with Temporal service config or skip explicitly.
  - [ ] Backend ingestion job endpoints work identically with DB or Temporal provider.

  **QA Scenarios**:
  ```
  Scenario: Temporal submit is idempotent
    Tool: Bash
    Steps: Submit same ingestion job twice with same idempotency key in mocked Temporal provider.
    Expected: One workflow ID; status endpoint maps to one dashboard job.
    Evidence: .sisyphus/evidence/task-11-temporal-idempotency.txt

  Scenario: DB fallback works when Temporal unconfigured
    Tool: Bash
    Steps: Clear Temporal config and create ingestion job.
    Expected: DB workflow provider handles job; Temporal readiness shows unconfigured.
    Evidence: .sisyphus/evidence/task-11-db-fallback.json
  ```

  **Commit**: YES | Message: `feat(providers): implement temporal workflow provider` | Files: workflows/providers/config/tests/docs

- [x] 12. Fully implement Langfuse observability provider

  **What to do**: Implement Langfuse observability provider with typed config, client creation, trace/span/score/feedback export, redaction, batching/flush/close, readiness, and fallback to local DB/OTel observability. Ensure dashboard `/v1/traces` still reads local redacted traces even if Langfuse export fails.
  **Must NOT do**: Do not send secrets/raw document text to Langfuse unless redaction policy allows; do not make query execution fail solely because export fails.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: observability, redaction, external service.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: T19, T21, T25 | Blocked By: T2-T5

  **References**:
  - Fake: `src/triple_hybrid_rag/providers.py:756` - fake observability.
  - Existing module: `src/triple_hybrid_rag/observability.py`.
  - Docs: `docs/ARCHITECTURE.md:39` - Langfuse optional.
  - Dashboard traces: `dashboard/backend/main.py` `/v1/traces` routes.

  **Acceptance Criteria**:
  - [ ] Mocked Langfuse tests verify trace, score, feedback, redaction, retry/failure behavior.
  - [ ] Env-gated live tests pass with Langfuse config or skip explicitly.
  - [ ] `/v1/traces` remains populated from local DB regardless of Langfuse export state.

  **QA Scenarios**:
  ```
  Scenario: Langfuse export redacts secrets
    Tool: Bash
    Steps: Run mocked export with metadata containing API key-like value.
    Expected: Export payload contains redacted value; raw secret absent.
    Evidence: .sisyphus/evidence/task-12-langfuse-redaction.txt

  Scenario: Langfuse outage degrades nonfatally
    Tool: Bash
    Steps: Mock Langfuse client failure during query trace export.
    Expected: Query returns normally; local trace persisted; provider condition shows export failure.
    Evidence: .sisyphus/evidence/task-12-langfuse-outage.json
  ```

  **Commit**: YES | Message: `feat(providers): implement langfuse observability` | Files: observability/providers/config/tests/docs

- [x] 13. Make ingestion jobs, stages, provenance, and evidence fully durable and stage-accurate

  **What to do**: Replace dashboard in-memory `ingestion_jobs` status with durable job store reads. Refactor `LegacyIngestorStrategy` so parse/OCR/chunk/embed/store stages do actual stage work with resumable outputs, or collapse only genuinely atomic legacy operations into honest stages. Inject DB-backed provenance repository; persist real receipts/evidence/source spans. Remove unreachable legacy branch from `run_ingestion` after migrating any needed behavior.
  **Must NOT do**: Do not leave unreachable code containing alternate ingestion behavior; do not report stages complete if work happens later in `store` only.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: ingestion orchestration and persistence.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: T16-T19, T21-T22 | Blocked By: T4, T11

  **References**:
  - Placeholder: `dashboard/backend/main.py:432` - in-memory jobs.
  - Unreachable path: `dashboard/backend/main.py:1982` and `:2068` - legacy pipeline after return.
  - Stage stubs: `src/triple_hybrid_rag/ingestion/service.py:191`.
  - Synthetic evidence: `src/triple_hybrid_rag/ingestion/service.py:521`.

  **Acceptance Criteria**:
  - [ ] Restart during ingestion does not lose job status.
  - [ ] Each stage status corresponds to actual persisted stage output or is removed/renamed honestly.
  - [ ] Evidence links include real document/chunk IDs and spans when source text has offsets.
  - [ ] `uv run pytest tests/test_unified_ingestion_service.py tests/test_document_receipts.py tests/test_workflow_jobs.py -q` passes.

  **QA Scenarios**:
  ```
  Scenario: Stage failure resumes accurately
    Tool: Bash
    Steps: Inject failure at chunk stage, rerun job with same job ID.
    Expected: Parse/OCR outputs reused; chunk resumes; status history accurate.
    Evidence: .sisyphus/evidence/task-13-stage-resume.json

  Scenario: Evidence spans persist
    Tool: Bash
    Steps: Ingest known text fixture and query citation evidence.
    Expected: Evidence includes persisted source span offsets matching fixture text.
    Evidence: .sisyphus/evidence/task-13-evidence-spans.json
  ```

  **Commit**: YES | Message: `feat(ingestion): make dashboard ingestion durable and stage accurate` | Files: ingestion/backend/schema/tests

- [x] 14. Replace parser/OCR placeholders with structured unavailable states and real provider paths

  **What to do**: Ensure parser provider uses `DocumentLoader`/layout parser for real PDF/DOCX/CSV/TXT/MD/image handling. Replace OCR placeholder content in `ingestion/ocr.py` with structured skipped/failed artifact state; image-only documents without OCR must fail clearly or store non-searchable image artifact, not fake text. Align frontend accepted formats with backend `/api/info` or `/v1` equivalent.
  **Must NOT do**: Do not store `[OCR not available...]` as chunk text; do not pretend fake parser output is real.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: ingestion parsing/OCR correctness.
  - Skills: `[]`.
  - Omitted: `visual-engineering` except small FileUpload format sync.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: T19, T22 | Blocked By: T13

  **References**:
  - Fake parser: `src/triple_hybrid_rag/providers.py:431`.
  - OCR placeholder: `src/triple_hybrid_rag/ingestion/ocr.py:917`.
  - Loader: `src/triple_hybrid_rag/ingestion/loaders.py`.
  - Frontend formats: `dashboard/frontend/src/components/FileUpload.tsx:5`.

  **Acceptance Criteria**:
  - [ ] Image-only ingestion without OCR config returns structured failure/skipped state, not searchable placeholder text.
  - [ ] Parser provider tests cover PDF/DOCX/CSV/TXT/MD/image paths.
  - [ ] Frontend accepted formats come from backend info contract.

  **QA Scenarios**:
  ```
  Scenario: OCR unavailable does not pollute retrieval
    Tool: Bash
    Steps: Disable OCR and ingest image-only fixture; query for `OCR not available`.
    Expected: Query returns zero matches for placeholder text; job shows OCR unavailable reason.
    Evidence: .sisyphus/evidence/task-14-ocr-unavailable.json

  Scenario: Supported formats match backend
    Tool: Playwright
    Steps: Open File Upload and inspect accepted extensions after `/api/info` load.
    Expected: UI formats include backend-supported `.doc`, `.tiff`, `.tif`, `.bmp` when advertised.
    Evidence: .sisyphus/evidence/task-14-formats.png
  ```

  **Commit**: YES | Message: `fix(ingestion): remove parser and ocr placeholder content` | Files: ingestion/providers/frontend/tests

- [x] 15. Make entity extraction fallback explicit and configurable

  **What to do**: Change entity extraction fallback behavior so heuristic fallback is either disabled in production or explicitly recorded as fallback mode with extractor/provider metadata, confidence, warnings, and dashboard-visible status. Add config flags for fail-open vs fail-closed. Persist extraction mode and errors in workflow job metadata.
  **Must NOT do**: Do not silently populate production graph with heuristic entities after model/API failure.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph quality and fallback policy.
  - Skills: `[]`.
  - Omitted: `visual-engineering` except consuming status later.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: T19, T21, T22 | Blocked By: T13

  **References**:
  - Fallback: `src/triple_hybrid_rag/core/entity_extractor.py:156`.
  - Graph store: `src/triple_hybrid_rag/core/entity_extractor.py` `GraphEntityStore`.
  - Frontend ingestion result: `dashboard/frontend/src/components/FileUpload.tsx:177`.

  **Acceptance Criteria**:
  - [ ] Forced NER failure produces visible fallback/failure status per config.
  - [ ] Stored entities include extractor/provider/fallback metadata and confidence.
  - [ ] Dashboard job status exposes entity extraction status/result/error accurately.

  **QA Scenarios**:
  ```
  Scenario: Fail-closed entity extraction
    Tool: Bash
    Steps: Configure entity extraction fail-closed and force NER API failure.
    Expected: Job records entity extraction failed; no heuristic entities inserted.
    Evidence: .sisyphus/evidence/task-15-fail-closed.json

  Scenario: Explicit fallback mode
    Tool: Bash
    Steps: Configure fallback allowed and force NER API failure.
    Expected: Entities inserted with `fallback=true`, extractor metadata, and warning in job status.
    Evidence: .sisyphus/evidence/task-15-fallback-mode.json
  ```

  **Commit**: YES | Message: `fix(graph): make entity extraction fallback explicit` | Files: entity extraction, ingestion jobs, tests

- [x] 16. Implement grounded answer synthesis for `/v1/query`

  **What to do**: Replace `_answer_from_retrieval()` snippet response with grounded LLM answer synthesis using configured/allowed LLM provider. Inputs: query, packed context, citations/evidence, tenant policy, runtime budget. Outputs: answer text, cited labels, model/provider metadata, generation status, refusal status, and trace steps. If LLM unconfigured, return retrieval-only response with `answer_status=retrieval_only`, not fake answer. Enforce citation labels from citation objects.
  **Must NOT do**: Do not default to `FakeLLMProvider`; do not invent citations; do not call external LLM for sensitive collection unless policy allows.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: core query semantics and policy.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: T19, T21 | Blocked By: T6, T13

  **References**:
  - Placeholder: `dashboard/backend/main.py:642` - `_answer_from_retrieval`.
  - Fake LLM: `src/triple_hybrid_rag/providers.py:378`.
  - Citation helpers: `src/triple_hybrid_rag/citations.py`.
  - Retrieval service metadata: `src/triple_hybrid_rag/retrieval/service.py:259`.

  **Acceptance Criteria**:
  - [ ] `/v1/query` distinguishes `retrieval_only`, `generated`, `refused`, and `generation_failed` answer statuses.
  - [ ] Generated answer includes only citation labels present in citation objects.
  - [ ] Sensitive collection external LLM denial returns policy error/degraded retrieval-only response per contract.
  - [ ] Tests cover unconfigured LLM, local LLM success, provider failure, policy denial.

  **QA Scenarios**:
  ```
  Scenario: Unconfigured LLM returns retrieval-only honestly
    Tool: Bash
    Steps: Clear LLM provider config and query `/v1/query` with results.
    Expected: `answer_status=retrieval_only`, search results and citations present, no fake-answer text.
    Evidence: .sisyphus/evidence/task-16-retrieval-only.json

  Scenario: Generated answer uses citation labels
    Tool: Bash
    Steps: Configure mocked LLM to produce answer with `[c1]`; query known fixture.
    Expected: Answer contains `[c1]`; metadata links `[c1]` to actual evidence.
    Evidence: .sisyphus/evidence/task-16-generated-citation.json
  ```

  **Commit**: YES | Message: `feat(query): add grounded answer synthesis` | Files: backend query, providers, citations, tests

- [x] 17. Implement answer verification and real eval gate endpoint

  **What to do**: Replace hardcoded `/v1/evals` and unconditional `evidence_ready` semantics with persisted/computed eval gates. Add verification stage after answer synthesis: citation coverage, answer support, abstention/refusal reason, contradiction/unsupported claim checks using deterministic citation verifier and optional LLM-as-judge when configured. Persist eval runs/gates and expose thresholds, last run, required_for, status, evidence, stale state, and failure reasons.
  **Must NOT do**: Do not call a result `verified` because retrieval returned chunks; do not hardcode `not_configured` samples.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: verification/evaluation semantics.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: T19, T21, T23 | Blocked By: T4, T16

  **References**:
  - Placeholder: `dashboard/backend/main.py:1353` - hardcoded eval gates.
  - Placeholder: `src/triple_hybrid_rag/retrieval/service.py:745` - `verification_status`.
  - Evaluation package: `src/triple_hybrid_rag/evaluation/`.
  - Citation verifier tests: `tests/test_citation_verifier.py`.

  **Acceptance Criteria**:
  - [ ] `/v1/evals` returns DB-backed or computed gate records with timestamps and reasons.
  - [ ] `/v1/query` verification status cannot be `verified` unless verification ran.
  - [ ] Unsupported generated answer becomes `verification_failed` or `abstain` per policy.
  - [ ] `uv run pytest tests/test_citation_verifier.py tests/test_evaluation_harness.py dashboard/backend/tests/test_api_contracts.py -q` passes.

  **QA Scenarios**:
  ```
  Scenario: Unsupported answer fails verification
    Tool: Bash
    Steps: Mock LLM answer containing a claim not present in evidence.
    Expected: `/v1/query` returns verification failure with unsupported claim reason.
    Evidence: .sisyphus/evidence/task-17-unsupported-answer.json

  Scenario: Eval gate endpoint reflects persisted run
    Tool: Bash
    Steps: Insert or run a test eval result for retrieval quality.
    Expected: `/v1/evals` returns pass/fail/stale status from persisted data, not hardcoded samples.
    Evidence: .sisyphus/evidence/task-17-evals.json
  ```

  **Commit**: YES | Message: `feat(evals): add persisted gates and answer verification` | Files: evals/backend/retrieval/tests/schema

- [x] 18. Surface retrieval channel errors and prefer persisted evidence

  **What to do**: Change graph/search/rerank/channel failures from silent fallbacks to explicit trace metadata warnings while preserving partial results. Update retrieval SQL/functions or post-processing to attach persisted evidence IDs/source spans when available; synthetic `candidate-{rank}` evidence must be marked `generated_fallback=true`. Add context-pack and citation metadata for source documents/pages.
  **Must NOT do**: Do not fail entire query for one optional channel unless required by route policy; do not hide channel errors.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: retrieval trace/error semantics.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: T19, T21 | Blocked By: T13, T17

  **References**:
  - Silent fallback: `src/triple_hybrid_rag/retrieval/service.py:404` - graph candidates warning then `[]`.
  - Synthetic evidence: `src/triple_hybrid_rag/retrieval/service.py:729`.
  - SQL search: `database/schema.sql:281` and `:317`.
  - Dashboard query channels: `dashboard/backend/main.py:1179`.

  **Acceptance Criteria**:
  - [ ] Trace metadata includes channel failures with `channel`, `stage`, `reason`, `degraded=true`.
  - [ ] Persisted evidence IDs are used when available; synthetic evidence is labeled as fallback.
  - [ ] RAG Studio can display channel warnings and evidence source cleanly.

  **QA Scenarios**:
  ```
  Scenario: Graph outage degrades visibly
    Tool: Bash
    Steps: Force graph search exception and query `/v1/query`.
    Expected: Response has lexical/semantic results plus trace warning for graph channel.
    Evidence: .sisyphus/evidence/task-18-graph-degrade.json

  Scenario: Persisted evidence preferred
    Tool: Bash
    Steps: Query known ingested chunk with persisted evidence link.
    Expected: Citation evidence ID is persisted ID, not `candidate-1` fallback.
    Evidence: .sisyphus/evidence/task-18-persisted-evidence.json
  ```

  **Commit**: YES | Message: `feat(retrieval): expose channel errors and persisted evidence` | Files: retrieval/schema/backend/tests

- [x] 19. Complete canonical `/v1` backend contracts and compatibility shims

  **What to do**: Make `/v1/*` the complete dashboard contract for documents, query, graphs, graph entity detail, providers, readiness, evals, traces, feedback, ingestion jobs, database browsing, chunk images, and document downloads. Legacy `/api/*` routes should delegate to `/v1` services or be documented compatibility shims. Add header-aware signed/download/blob endpoints so frontend can fetch protected images/downloads with tenant/subject context.
  **Must NOT do**: Do not leave frontend-critical features only on `/api/*` if no `/v1` equivalent exists; do not break legacy routes without compatibility tests.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: API contract completion and compatibility.
  - Skills: `[]`.
  - Omitted: `visual-engineering` until frontend tasks.

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: T20-T26 | Blocked By: T13-T18

  **References**:
  - Existing v1 query: `dashboard/backend/main.py:1125`.
  - Legacy retrieve shim: `dashboard/backend/main.py:2821`.
  - Legacy graph frontend need: `dashboard/frontend/src/components/GraphViewer.tsx:1282`.
  - API docs: `docs/api-reference.md:28`.

  **Acceptance Criteria**:
  - [ ] OpenAPI includes all canonical `/v1` endpoints needed by frontend.
  - [ ] Legacy `/api/*` routes used by existing UI delegate to canonical service or return deprecation metadata.
  - [ ] Tenant headers are honored consistently for documents, chunks/images, downloads, graphs, traces, feedback.
  - [ ] `uv run pytest dashboard/backend/tests/test_api_contracts.py dashboard/backend/tests/test_dashboard_uses_canonical_services.py -q` passes.

  **QA Scenarios**:
  ```
  Scenario: Versioned graph entity detail exists
    Tool: Bash
    Steps: Call `/v1/graphs/entities/{entity_id}` for seeded graph entity.
    Expected: Response includes entity, mentions, relations, tenant-scoped source chunks.
    Evidence: .sisyphus/evidence/task-19-graph-entity.json

  Scenario: Protected document download uses tenant context
    Tool: Bash
    Steps: Download document as allowed tenant and as disallowed tenant.
    Expected: Allowed returns file/signed URL; disallowed returns policy error.
    Evidence: .sisyphus/evidence/task-19-download-auth.txt
  ```

  **Commit**: YES | Message: `feat(api): complete canonical v1 dashboard contracts` | Files: backend routes/services/docs/tests

- [x] 20. Upgrade frontend provider panel to full capability/readiness workbench

  **What to do**: Rewrite `ProviderConfig` to display all provider kinds/options from `/v1/providers/config`, selected markers, production/test/scaffold badges, capability matrix, config summaries with frontend secret masking, readiness conditions per option, independent readiness buttons, collection policy preview, and lifecycle controls only when backend supports them. Defensive UI must hide or warn if `fake` appears unexpectedly.
  **Must NOT do**: Do not render raw secrets; do not show only the selected provider; do not imply unconfigured providers are ready.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: complex dashboard UI/UX.
  - Skills: `[]`.
  - Omitted: `deep` - Backend contract already provided.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: T25-T26 | Blocked By: T5-T12, T19

  **References**:
  - Frontend shallow selected-only: `dashboard/frontend/src/components/ProviderConfig.tsx:111`.
  - Frontend raw config display: `ProviderConfig.tsx:152`.
  - Frontend readiness selected-only: `ProviderConfig.tsx:51`.
  - Backend contract: `/v1/providers`, `/v1/providers/config`, `/v1/providers/readiness` from T19.

  **Acceptance Criteria**:
  - [ ] Provider panel shows every provider kind and every option from backend.
  - [ ] Readiness checks can run for non-selected provider options.
  - [ ] Raw secret test value never appears in DOM.
  - [ ] Fake/scaffold/test-only providers are hidden or clearly blocked per backend flags.
  - [ ] `cd dashboard/frontend && npm run build && npm run lint` passes after frontend cleanup.

  **QA Scenarios**:
  ```
  Scenario: Non-selected provider readiness check
    Tool: Playwright
    Steps: Open Providers panel, expand vector store options, click readiness for Weaviate while Postgres is selected.
    Expected: Network request sends `provider_name=weaviate`; readiness conditions render under Weaviate option.
    Evidence: .sisyphus/evidence/task-20-provider-readiness.png

  Scenario: Secret masking in provider config
    Tool: Playwright
    Steps: Mock/backend seed provider config containing raw sentinel secret.
    Expected: DOM text does not include sentinel; UI shows masked/write-only value.
    Evidence: .sisyphus/evidence/task-20-secret-mask.txt
  ```

  **Commit**: YES | Message: `feat(frontend): build provider readiness workbench` | Files: ProviderConfig, hooks, types, tests

- [x] 21. Complete RAG Studio explainability workbench

  **What to do**: Upgrade RAG Studio to render `/v1/query` answer status, generated/retrieval-only/refused states, `search_results` with channel/source/document/page/modality/scores, citations linked to evidence/source spans, structured graph paths, trace detail drilldown via `/v1/traces/{trace_id}`, provider/eval context, feedback target selection for answer/citation/entity/relation, and negative/neutral/positive ratings. Remove raw JSON as primary UI; keep expandable debug JSON only.
  **Must NOT do**: Do not hardcode rating/outcome/target IDs; do not ignore `search_results`; do not require raw JSON to understand evidence.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: rich UI/UX workbench.
  - Skills: `[]`.
  - Omitted: `deep` - Backend contracts completed.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: T25-T26 | Blocked By: T16-T19

  **References**:
  - Incomplete query explorer: `dashboard/frontend/src/components/RagStudio.tsx:76`.
  - Raw evidence: `RagStudio.tsx:172`.
  - Raw graph paths: `RagStudio.tsx:188`.
  - Hardcoded feedback: `RagStudio.tsx:84` and `:70`.
  - Trace list only: `RagStudio.tsx:225`.

  **Acceptance Criteria**:
  - [ ] RAG Studio displays answer, search results, citations, evidence, graph paths, verification details, and trace detail without raw JSON as primary display.
  - [ ] Feedback sends selected target kind/id and selected rating/outcome/comment.
  - [ ] Query with unsupported answer displays verification failure or retrieval-only status clearly.
  - [ ] Frontend unit tests cover query result rendering and feedback payloads.

  **QA Scenarios**:
  ```
  Scenario: Query displays linked evidence and results
    Tool: Playwright
    Steps: Select rare-earth tenant, run `critical minerals` in RAG Studio.
    Expected: Answer appears with status, result cards show scores/channels, citation click highlights evidence/source span.
    Evidence: .sisyphus/evidence/task-21-rag-studio-query.png

  Scenario: Negative citation feedback targets selected citation
    Tool: Playwright
    Steps: Select citation `c1`, choose unhelpful/incorrect, submit comment.
    Expected: `/v1/feedback` payload has `target_kind=citation`, selected citation ID, chosen rating/outcome.
    Evidence: .sisyphus/evidence/task-21-feedback.json
  ```

  **Commit**: YES | Message: `feat(frontend): complete rag studio explainability workbench` | Files: RagStudio, hooks, types, tests

- [x] 22. Migrate Query Interface, Graph Viewer, Database Browser, and File Upload to canonical contracts

  **What to do**: Upgrade Query Interface to `/v1/query` or merge behavior with RAG Studio. Move Graph Viewer to `/v1/graphs` and new `/v1/graphs/entities/{id}`. Move Database Browser to canonical document/chunk APIs, use batch delete endpoint, add pagination/search/filter/sort, replace `window.open` downloads and `<img src>` protected images with header-aware fetch/blob URLs, replace native alert/confirm with app state, and display OCR/image/text states. File Upload should fetch supported formats and real entity extraction status.
  **Must NOT do**: Do not leave tenant-sensitive image/download routes using browser tag/window open without headers; do not silently keep old legacy calls except explicit compatibility shims.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: multiple UI surfaces and API hooks.
  - Skills: `[]`.
  - Omitted: `quick` - Too broad.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: T25-T26 | Blocked By: T19

  **References**:
  - Query legacy: `dashboard/frontend/src/components/QueryInterface.tsx:2`.
  - Graph legacy: `GraphViewer.tsx:1272`, `GraphViewer.tsx:1282`.
  - Database batch gap: `DatabaseBrowser.tsx:83`.
  - Protected image issue: `DatabaseBrowser.tsx:298`.
  - Download issue: `DatabaseBrowser.tsx:649`.
  - File formats: `FileUpload.tsx:5`.

  **Acceptance Criteria**:
  - [ ] Network assertions show canonical `/v1` calls for query/graph/document flows where contracts exist.
  - [ ] Non-default tenant image/download works with tenant headers.
  - [ ] Database browser pagination reaches documents beyond first page.
  - [ ] File upload format list matches backend-supported formats.

  **QA Scenarios**:
  ```
  Scenario: Graph Viewer uses v1 endpoints
    Tool: Playwright
    Steps: Open Graph Visualization and click a node.
    Expected: Network includes `/v1/graphs` and `/v1/graphs/entities/{id}`; no legacy graph API call except documented shim.
    Evidence: .sisyphus/evidence/task-22-graph-v1.json

  Scenario: Protected chunk image uses authorized fetch
    Tool: Playwright
    Steps: Select non-default tenant with image chunk and open Database Browser chunk details.
    Expected: Image loads through authorized fetch/blob path; no 401/403; no raw `<img src=/api/chunks...>` path.
    Evidence: .sisyphus/evidence/task-22-image-auth.png
  ```

  **Commit**: YES | Message: `feat(frontend): migrate dashboard surfaces to canonical contracts` | Files: frontend components/hooks/types/tests

- [x] 23. Harden Config, Tenant, Metrics, and dashboard operational UI

  **What to do**: Update ConfigPanel for typed controls, enum selects, secret write-only/masked values, global vs tenant config scope, accurate reload errors, and no `.env` write assumptions. Update TenantManager to create/edit tenant config/policy where supported, prevent deleting selected tenant or switch safely, and clarify admin semantics. Update MetricsDashboard to distinguish required/optional/experimental/gated states using provider/eval/readiness APIs, not hardcoded red/green feature list. Replace stale frontend README.
  **Must NOT do**: Do not display raw API keys; do not treat disabled experimental features as failures; do not use stale Vite template README.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: UI hardening and docs.
  - Skills: `[]`.
  - Omitted: `deep` except backend contract consumption.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: T25-T26 | Blocked By: T3, T17, T19

  **References**:
  - Config free text/secrets: `dashboard/frontend/src/components/ConfigPanel.tsx:279`.
  - Config reload false success: `ConfigPanel.tsx:187`.
  - Tenant limited config: `TenantManager.tsx:37`, `TenantManager.tsx:49`, `TenantManager.tsx:68`.
  - Metrics hardcoded feature list: `MetricsDashboard.tsx:101`.
  - README stale: `dashboard/frontend/README.md:1`.

  **Acceptance Criteria**:
  - [ ] Config UI never renders raw secret values and uses typed controls where backend metadata defines options.
  - [ ] Tenant delete selected-tenant flow switches safely or blocks action with message.
  - [ ] Metrics show optional/experimental/gated states neutrally with reasons.
  - [ ] Frontend README documents real dashboard setup, tests, and API contracts.

  **QA Scenarios**:
  ```
  Scenario: Config reload failure shows error
    Tool: Playwright
    Steps: Mock/backend force config reload failure and click reload.
    Expected: Visible error banner; no false success text.
    Evidence: .sisyphus/evidence/task-23-config-reload-error.png

  Scenario: Experimental disabled is neutral
    Tool: Playwright
    Steps: Open Metrics with advanced features disabled by gate.
    Expected: UI labels them `gated/disabled by default`, not red error.
    Evidence: .sisyphus/evidence/task-23-metrics-gated.png
  ```

  **Commit**: YES | Message: `feat(frontend): harden operational dashboard panels` | Files: frontend config/tenant/metrics/docs/tests

- [x] 24. Generate or consolidate frontend API types and update API/docs contracts

  **What to do**: Eliminate duplicated/stale frontend API types by generating TypeScript types from OpenAPI or creating a single shared typed contract source. Update `docs/api-reference.md`, `dashboard/README.md`, and frontend README to match implemented behavior. Add docs consistency checks for provider fake isolation, readiness conditions, answer status, verification status, and optional provider configuration.
  **Must NOT do**: Do not keep divergent `useApi.ts` and `src/types/index.ts` definitions; do not document scaffold providers as production-ready unless implemented and gated.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: docs/type contracts.
  - Skills: `[]`.
  - Omitted: `visual-engineering`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: final docs acceptance | Blocked By: T19-T23

  **References**:
  - Stale types: `dashboard/frontend/src/types/index.ts:1`.
  - Hook types: `dashboard/frontend/src/hooks/useApi.ts`.
  - OpenAPI exporter: `scripts/export_openapi.py`.
  - Docs: `docs/api-reference.md`, `dashboard/README.md`, `dashboard/frontend/README.md`.

  **Acceptance Criteria**:
  - [ ] `uv run python scripts/export_openapi.py --check` passes.
  - [ ] Frontend build fails on API type drift and passes after generated/types update.
  - [ ] Docs describe no runtime fake leakage, readiness conditions, provider config, answer/verification statuses, and live-test gating.

  **QA Scenarios**:
  ```
  Scenario: OpenAPI contract and frontend types match
    Tool: Bash
    Steps: Run OpenAPI export/type generation check and frontend build.
    Expected: Both pass; no duplicate stale type definitions remain.
    Evidence: .sisyphus/evidence/task-24-typegen.txt

  Scenario: Docs reject fake provider as production-ready
    Tool: Bash
    Steps: Run docs consistency test scanning provider docs for fake-as-ready wording.
    Expected: Test passes; docs only mention fake as test-only/dev-only.
    Evidence: .sisyphus/evidence/task-24-docs-fake.txt
  ```

  **Commit**: YES | Message: `docs(api): align dashboard contracts and generated frontend types` | Files: docs/frontend types/scripts/tests

- [x] 25. Add real-backend Playwright and provider integration harness

  **What to do**: Keep existing mocked E2E as contract/UI scaffold, but add a real-backend Playwright smoke suite that starts or assumes Postgres/backend/frontend, seeds tenant/document fixtures, and exercises Providers, Query Interface, RAG Studio, Graph, Database Browser, traces, feedback, images/downloads, and config/metrics. Add env-gated live provider integration tests for Qdrant, Weaviate, Neo4j, Graphiti, Mem0, Brave, Exa, Temporal, Langfuse; missing env must skip with explicit reason.
  **Must NOT do**: Do not rely only on mocked `/api/*` and `/v1/*` intercepts for final QA; do not make paid external tests mandatory without env vars.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: test harness across backend/frontend/providers.
  - Skills: [`playwright`] - Browser QA required.
  - Omitted: `writing` - Not docs-focused.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: final verification | Blocked By: T20-T24

  **References**:
  - Mocked e2e: `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts:145`.
  - Existing scripts: dashboard startup commands in `AGENTS.md`.
  - Tests: `tests/contracts/`, `dashboard/backend/tests/`.

  **Acceptance Criteria**:
  - [ ] Existing mocked E2E is renamed/labeled as mocked contract test.
  - [ ] New real-backend Playwright smoke runs without route mocks.
  - [ ] Provider live tests skip explicitly when env/service absent and pass when present.
  - [ ] Evidence files include network request summaries proving real `/v1` calls.

  **QA Scenarios**:
  ```
  Scenario: Real-backend RAG Studio smoke
    Tool: Playwright
    Steps: Start backend/frontend, seed fixture, select tenant, run RAG Studio query.
    Expected: `/v1/query` returns 200, UI displays answer status/search results/citations/evidence/trace, no console errors.
    Evidence: .sisyphus/evidence/task-25-rag-studio-real.png

  Scenario: Provider live tests are env-gated
    Tool: Bash
    Steps: Run provider integration test suite without external env vars.
    Expected: Tests skip with explicit provider/env reasons; no false pass marked live.
    Evidence: .sisyphus/evidence/task-25-provider-skips.txt
  ```

  **Commit**: YES | Message: `test(web): add real backend dashboard smoke coverage` | Files: frontend e2e, provider integration tests, scripts/docs

- [x] 26. Final regression cleanup: lint, route-mock separation, and AI-slop removal

  **What to do**: Resolve frontend lint failures found previously (`ConfigPanel`, `DatabaseBrowser`, `GraphViewer`, `RagStudio`, `TenantManager`, `TenantContext`, `types/index.ts`). Remove dead code, duplicated types, and raw JSON-only debug UI. Ensure route mocks are confined to mocked suites and not used by real-backend suite. Run focused AI-slop cleanup on touched large frontend/backend files: no overbroad `any`, no vague TODOs, no placeholder comments, no native alerts/confirms where app state exists.
  **Must NOT do**: Do not suppress lint rules globally; do not leave new TODO placeholders.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-cutting cleanup and regression.
  - Skills: `[]`.
  - Omitted: `quick` - Large surface.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: final verification | Blocked By: T20-T25

  **References**:
  - Known lint failures from prior run: `ConfigPanel.tsx`, `DatabaseBrowser.tsx`, `GraphViewer.tsx`, `RagStudio.tsx`, `TenantManager.tsx`, `TenantContext.tsx`, `src/types/index.ts`.
  - Mocked E2E: `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts`.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run lint` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `uv run ruff check src/ tests/ dashboard/backend/` passes.
  - [ ] Repository search for runtime fake leakage markers passes custom test/allowlist.

  **QA Scenarios**:
  ```
  Scenario: Runtime fake marker allowlist
    Tool: Bash
    Steps: Run custom script scanning runtime paths for `fake`, `placeholder`, `TODO`, `NotImplementedError` outside approved test/dev allowlist.
    Expected: No unapproved runtime fake/placeholder markers remain.
    Evidence: .sisyphus/evidence/task-26-marker-scan.txt

  Scenario: Full frontend quality gate
    Tool: Bash
    Steps: Run `npm run lint && npm run build` in dashboard/frontend.
    Expected: Both commands exit 0.
    Evidence: .sisyphus/evidence/task-26-frontend-quality.txt
  ```

  **Commit**: YES | Message: `chore(web): clean dashboard regressions and fake marker leaks` | Files: touched frontend/backend/tests

- [x] 27. Fix secondary dashboard UI bugs: inline database details, upload standby styling, and document download

  **What to do**: Fix the three user-reported secondary UI regressions explicitly. In Database Browser, render expanded document details as an inline row immediately after the selected document row instead of rendering a single detail card after the entire table/list. Preserve chunks/entities/relations tabs and collapse behavior. Fix the download button so it uses the authenticated/header-aware download flow from Task 19/22 rather than `window.open`, shows loading/error/success state, and works for non-default tenants. In File Upload, repair the standby upload zone/button shape and color so the idle state matches dashboard design tokens and does not look like a broken native button; keep keyboard accessibility and drag/drop states.
  **Must NOT do**: Do not use unauthenticated `window.open` for downloads; do not move expanded details to the bottom of the list; do not remove button semantics/accessibility from upload zone just to fix styling.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: UI layout, styling, accessibility, and interaction bugfixes.
  - Skills: `[]`.
  - Omitted: `deep` - Backend download contract should already exist from Task 19.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: final verification | Blocked By: T19, T22

  **References**:
  - Database detail state: `dashboard/frontend/src/components/DatabaseBrowser.tsx:19` - selected/expanded document state.
  - Database detail renderer: `DatabaseBrowser.tsx:147` - `renderDocumentDetails()` creates detail card.
  - Current bottom placement: `DatabaseBrowser.tsx:680` - detail card rendered after document table body/list.
  - Broken download path: `DatabaseBrowser.tsx:652` - `window.open('/api/documents/{id}/download')` cannot send tenant headers.
  - Upload standby zone: `dashboard/frontend/src/components/FileUpload.tsx:383` - upload zone rendered as button with `upload-zone` class.
  - Upload idle contents: `FileUpload.tsx:402` - active vs standby state.

  **Acceptance Criteria**:
  - [ ] Expanding a document inserts its details directly beneath that document row, before the next document row, in the DOM and visual order.
  - [ ] Collapsing or expanding another document removes/moves the inline detail row correctly without jumping to the bottom.
  - [ ] Download button fetches through authenticated API helper/blob/signed URL flow and works for `rare-earth` tenant with `X-Tenant-ID`, `X-Subject-ID`, and `X-Subject-Tenants` context.
  - [ ] Download failures render an inline/toast error without `alert()`.
  - [ ] File Upload idle/standby zone has correct rounded shape, border, background/color, hover, focus-visible, and dragging states.
  - [ ] `cd dashboard/frontend && npm run lint && npm run build` passes.

  **QA Scenarios**:
  ```
  Scenario: Database details render under selected entry
    Tool: Playwright
    Steps: Open Database Browser, select tenant `rare-earth`, click the first document details button, then inspect DOM order for the expanded detail panel.
    Expected: The detail panel is immediately after the selected document row and before the next document row; screenshot shows it under the entry, not at bottom.
    Evidence: .sisyphus/evidence/task-27-db-inline-details.png

  Scenario: Database download works with tenant headers
    Tool: Playwright
    Steps: Intercept/download from Database Browser for a document with `has_file=true` under `rare-earth`; click download.
    Expected: Request includes tenant/subject context or uses signed URL; browser download event succeeds; no console/network 401/403.
    Evidence: .sisyphus/evidence/task-27-db-download.json

  Scenario: Upload standby zone visual/accessibility regression
    Tool: Playwright
    Steps: Open File Upload with no active uploads, capture upload zone idle, hover, focus-visible, and dragging states.
    Expected: Zone has intended dashboard shape/color in each state and remains keyboard-activatable.
    Evidence: .sisyphus/evidence/task-27-upload-standby.png
  ```

  **Commit**: YES | Message: `fix(frontend): repair database browser and upload secondary interactions` | Files: `dashboard/frontend/src/components/DatabaseBrowser.tsx`, `dashboard/frontend/src/components/FileUpload.tsx`, hooks/types/tests

- [x] 28. Define Obsidian v1 contract and parser

  **What to do**: Add an opt-in Obsidian parser boundary before generic Markdown loading. Parse `.md` notes into body text plus structured `metadata.obsidian` fields: `vault_id`, `vault_name`, `note_path`, `note_title`, `frontmatter`, `frontmatter_errors`, `tags`, `aliases`, `headings`, `wikilinks`, `embeds`, `unresolved_links`, `source_kind`, `source_hash`, and `import_run_id`. Support `[[Note]]`, `[[Note|alias]]`, `[[Note#Heading]]`, `[[Note#Heading|alias]]`, `[[Note^block-id]]`, embeds `![[file.png]]`, Markdown links, YAML `tags`, inline `#tags`, and quoted frontmatter links. Ignore wikilinks inside fenced code blocks. Make malformed YAML non-fatal: ingest body text and record parse errors.
  **Must NOT do**: Do not change generic `.md` ingestion unless explicit Obsidian mode is selected; do not require the Obsidian app/plugin; do not implement Dataview/Tasks/Canvas semantics.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: parser/data-contract work with edge cases and tests.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI work.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: T30-T34 | Blocked By: T1, T13, T14

  **References**:
  - Existing Markdown mapping: `src/triple_hybrid_rag/ingestion/loaders.py:73` - `.md` currently maps to generic text.
  - Raw text loader: `src/triple_hybrid_rag/ingestion/loaders.py:361` - current UTF-8 text load behavior to preserve for non-Obsidian mode.
  - Generic Markdown structure: `src/triple_hybrid_rag/ingestion/semantic_chunker.py:123` - existing heading/code/list/table parsing cues.
  - Existing heading labels: `src/triple_hybrid_rag/core/chunker.py:324` - current heading extraction pattern.
  - Test gap: no existing Obsidian parser tests; create focused `tests/test_obsidian_parser.py`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_obsidian_parser.py -v` passes with exact assertions for frontmatter, tags, aliases, wikilinks, embeds, heading links, unresolved links, malformed YAML, and fenced-code false positives.
  - [ ] Generic Markdown ingestion tests still pass unchanged for non-Obsidian `.md` files.
  - [ ] Parser returns stable vault-relative POSIX paths and never exposes arbitrary absolute host paths in public metadata.

  **QA Scenarios**:
  ```
  Scenario: Parser extracts Obsidian note metadata
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_parser.py::test_parse_note_frontmatter_links_tags_aliases -v`.
    Expected: Test exits 0 and asserts aliases, tags, wikilinks, embeds, headings, and body text exactly.
    Evidence: .sisyphus/evidence/task-28-parser-metadata.txt

  Scenario: Parser tolerates malformed YAML
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_parser.py::test_malformed_frontmatter_records_error_without_aborting -v`.
    Expected: Test exits 0; body text is returned and `metadata.obsidian.frontmatter_errors` is populated.
    Evidence: .sisyphus/evidence/task-28-parser-yaml-error.txt
  ```

  **Commit**: YES | Message: `feat(obsidian): add read-only note parser contract` | Files: parser module, ingestion exports, `tests/test_obsidian_parser.py`

- [x] 29. Add safe Obsidian vault source acquisition for path and upload snapshots

  **What to do**: Implement source acquisition for two confirmed input modes: backend-local vault path and uploaded zip/folder snapshot. Local paths must be under configured allowed roots, reject traversal, reject symlinks escaping allowed roots, and skip hidden/plugin folders by default (`.obsidian`, `.trash`, `.git`). Upload snapshots must extract in a sandbox, reject zip-slip paths, absolute paths, symlinks, nested archives, unsupported extensions, oversize archives, excessive expanded size, excessive file count, and oversize individual files. Both modes emit a common read-only vault snapshot manifest consumed by sync.
  **Must NOT do**: Do not write to vault files; do not watch filesystem changes; do not accept unrestricted host paths; do not process nested archives by default.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: filesystem/archive security and source normalization.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI beyond API payload contracts.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: T30, T32-T34 | Blocked By: T3, T4, T13

  **References**:
  - CLI recursive file ingestion: `src/triple_hybrid_rag/cli.py:47` and `src/triple_hybrid_rag/cli.py:60` - existing directory ingestion concept.
  - Dashboard upload allowlist: `dashboard/backend/main.py:2670` - existing upload extension policy to extend safely.
  - OCR text-only formats: `src/triple_hybrid_rag/ingestion/ocr.py:42` - `.md`/`.markdown` treated as text.
  - Configuration source: `src/triple_hybrid_rag/config.py` - add allowed-root and limit settings using existing `RAGConfig` pattern.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_obsidian_security.py -v` passes for local path traversal, symlink escape, zip-slip, nested archive, oversized archive, excessive file count, unsupported extension, and hidden folder skip cases.
  - [ ] Source acquisition returns the same manifest schema for local path and upload snapshot.
  - [ ] Public API responses contain vault-relative paths only, never raw absolute backend filesystem paths.

  **QA Scenarios**:
  ```
  Scenario: Local path allow-root enforcement
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_security.py::test_local_path_outside_allowed_roots_is_rejected -v`.
    Expected: Test exits 0; sync rejects path and ingests zero notes.
    Evidence: .sisyphus/evidence/task-29-local-path-security.txt

  Scenario: Upload zip-slip rejection
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_security.py::test_zip_slip_snapshot_is_rejected -v`.
    Expected: Test exits 0; archive is rejected before extraction outside sandbox.
    Evidence: .sisyphus/evidence/task-29-zip-slip.txt
  ```

  **Commit**: YES | Message: `feat(obsidian): add safe vault source acquisition` | Files: source acquisition module, config, dashboard backend upload path, security tests

- [x] 30. Implement idempotent Obsidian sync into documents, chunks, and metadata

  **What to do**: Add an Obsidian sync service that consumes parser output and vault manifests. Identity is `tenant_id + vault_id + normalized_path`; `vault_id` is explicit user-provided when supplied, otherwise generated from vault name plus source fingerprint/upload id and stored in sync results. Re-sync behavior: unchanged notes are skipped by content hash; changed notes replace/update corresponding document/chunk metadata; missing notes are marked stale in `metadata.obsidian.stale=true` for v1, not deleted. Store `metadata.obsidian` on documents and chunks, preserve `tags`/`title`, and record sync counts for notes, chunks, tags, links, embeds, unresolved links, stale notes, skipped notes, and errors.
  **Must NOT do**: Do not delete documents/chunks on missing source files in v1; do not duplicate documents/chunks/entities on repeated sync; do not bypass tenant/access policy.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: ingestion lifecycle, idempotency, tenant metadata, and tests.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-cutting persistence behavior.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: T31-T34 | Blocked By: T28, T29, T13, T14

  **References**:
  - Legacy ingestion metadata: `src/triple_hybrid_rag/ingestion/ingest.py:762` - current document metadata write is shallow.
  - Document metadata schema: `database/schema.sql:33` - document rows include `metadata JSONB`, title, tags, path.
  - Chunk metadata schema: `database/schema.sql:66` and `database/schema.sql:93` - parent/child chunks can carry metadata.
  - Receipts/provenance schema: `database/schema.sql:426` - richer provenance artifacts if Task 13 has completed.
  - Receipt contract: `src/triple_hybrid_rag/contracts.py:221` - source URI/checksum/metadata pattern.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_obsidian_sync.py -v` passes for first sync, repeated sync, changed note update, stale note marking, tenant isolation, and metadata propagation into chunks.
  - [ ] `uv run pytest tests/test_obsidian_sync.py::test_sync_same_vault_twice_does_not_duplicate_documents_chunks_or_edges -v` proves idempotency.
  - [ ] Sync result JSON includes concrete counts: `notes`, `chunks`, `tags`, `links`, `backlinks`, `embeds`, `unresolved_links`, `stale_notes`, `skipped_notes`, `errors`.

  **QA Scenarios**:
  ```
  Scenario: Repeat sync is idempotent
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_sync.py::test_sync_same_vault_twice_does_not_duplicate_documents_chunks_or_edges -v`.
    Expected: Test exits 0; second sync reports stable replacement/skip counts and no duplicate documents/chunks.
    Evidence: .sisyphus/evidence/task-30-idempotent-sync.txt

  Scenario: Missing note becomes stale, not deleted
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_sync.py::test_missing_note_marked_stale_not_deleted -v`.
    Expected: Test exits 0; document remains queryable only with stale marker policy defined by test.
    Evidence: .sisyphus/evidence/task-30-stale-note.txt
  ```

  **Commit**: YES | Message: `feat(obsidian): sync vault notes into rag metadata` | Files: sync service, ingestion integration, metadata tests

- [x] 31. Materialize Obsidian note graph edges and backlinks

  **What to do**: Convert parsed Obsidian links into graph entities and relations. Create one `rag_entities` row per resolved note with `entity_type='obsidian_note'` and canonical name based on `vault_id + normalized_path`; create placeholder `entity_type='obsidian_unresolved_note'` for unresolved/ambiguous targets with `metadata.resolved=false`. Store `rag_relations` edges using `relation_type='obsidian_links_to'` and `relation_type='obsidian_embeds'`; derive backlinks by querying incoming `obsidian_links_to` relations, not by writing duplicate backlink data. Namespace Obsidian relation/entity types to avoid collision with LLM-extracted entities.
  **Must NOT do**: Do not mix Obsidian note entities with generic extracted entity names without type namespace; do not drop unresolved links; do not require normalized Obsidian tables for v1.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph identity and relation semantics.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend graph work only.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: T32-T34 | Blocked By: T28, T30

  **References**:
  - Graph entity schema: `database/schema.sql:151` - `rag_entities` table.
  - Graph relation schema: `database/schema.sql:179` - `rag_relations` table.
  - Graph mentions schema: `database/schema.sql:207` - mention-to-chunk mapping.
  - SQL graph retrieval: `src/triple_hybrid_rag/graph/sql_fallback.py:21` - graph traversal/search pattern.
  - Entity extractor storage: `src/triple_hybrid_rag/core/entity_extractor.py:237` and `:683` - current entity/candidate-fact behavior to keep distinct from deterministic Obsidian links.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_obsidian_graph.py -v` passes for resolved links, aliases, embeds, unresolved placeholders, ambiguous links, backlinks via incoming relations, and tenant isolation.
  - [ ] Graph edges have explicit `obsidian_links_to` / `obsidian_embeds` relation types.
  - [ ] Graph retrieval and existing entity extraction tests continue to pass without Obsidian graph pollution.

  **QA Scenarios**:
  ```
  Scenario: Obsidian links become typed graph edges
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_graph.py::test_wikilinks_materialize_note_entities_and_edges -v`.
    Expected: Test exits 0; graph contains note nodes and `obsidian_links_to` edge with expected metadata.
    Evidence: .sisyphus/evidence/task-31-graph-edges.txt

  Scenario: Unresolved links remain visible
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_graph.py::test_unresolved_link_creates_placeholder_entity -v`.
    Expected: Test exits 0; unresolved target node has `entity_type=obsidian_unresolved_note` and `resolved=false`.
    Evidence: .sisyphus/evidence/task-31-unresolved-links.txt
  ```

  **Commit**: YES | Message: `feat(obsidian): materialize vault links in graph` | Files: graph sync code, graph tests, metadata helpers

- [x] 32. Expose Obsidian sync, notes, and graph data through canonical dashboard APIs

  **What to do**: Add canonical `/v1` API contracts for Obsidian source operations and visibility: start sync from allowed local path, upload snapshot sync, get sync status/result, list Obsidian notes, get note detail, and filter graph by Obsidian entity/relation types. Responses must include safe vault-relative paths, frontmatter/tags/aliases/outlinks/backlinks/unresolved links/embeds/chunk counts/graph edge counts, and never raw absolute local paths. Legacy `/api/*` compatibility may wrap only if required by existing dashboard components; new work must target `/v1/*`.
  **Must NOT do**: Do not expose arbitrary filesystem browsing; do not add writeback endpoints; do not mutate `.env`; do not return raw secrets or absolute paths.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: API contracts, tenant policy, upload handling, and graph filters.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - UI consumes this later.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: T33-T34 | Blocked By: T19, T29-T31

  **References**:
  - Canonical graphs route: `dashboard/backend/main.py:1189` - `/v1/graphs` wrapper pattern.
  - Legacy graph data route: `dashboard/backend/main.py:3451` - graph node/edge payload source.
  - Entity detail route: `dashboard/backend/main.py:3543` - mentions/incoming/outgoing detail pattern.
  - Database document APIs: `dashboard/backend/main.py:2904`, `:3099`, `:3150`, `:3390` - document/detail/download/list APIs.
  - API contract tests: `dashboard/backend/tests/test_api_contracts.py:214` - existing `/v1` coverage pattern.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_obsidian_api_contracts.py -v` passes for local-path sync, upload snapshot sync, status/result, notes list, note detail, and graph filters.
  - [ ] OpenAPI export includes new `/v1/obsidian/*` or agreed canonical equivalent paths and schemas.
  - [ ] API tests assert tenant headers are enforced and raw absolute paths are absent.

  **QA Scenarios**:
  ```
  Scenario: Uploaded vault snapshot sync returns concrete counts
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_obsidian_api_contracts.py::test_upload_snapshot_sync_returns_counts -v`.
    Expected: Test exits 0; response includes notes/chunks/tags/links/backlinks/unresolved/edges counts.
    Evidence: .sisyphus/evidence/task-32-upload-api-counts.txt

  Scenario: Obsidian graph filter returns typed edges
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_obsidian_api_contracts.py::test_graph_filter_includes_obsidian_relation_types -v`.
    Expected: Test exits 0; graph response contains `obsidian_note`, `obsidian_unresolved_note`, `obsidian_links_to`, and `obsidian_embeds` payloads.
    Evidence: .sisyphus/evidence/task-32-graph-api.txt
  ```

  **Commit**: YES | Message: `feat(api): expose obsidian vault sync and graph data` | Files: dashboard backend routes/schemas/tests, OpenAPI docs

- [x] 33. Add Obsidian dashboard surfaces for sync, notes, and graph visibility

  **What to do**: Add frontend UI for the confirmed v1: initiate read-only sync from allowed backend path or uploaded vault snapshot, show sync results/counts/errors, list/filter Obsidian notes, show note detail with frontmatter/tags/aliases/outlinks/backlinks/unresolved links/chunks, and filter GraphViewer to Obsidian note/unresolved nodes and `obsidian_links_to`/`obsidian_embeds` edges. Use existing API hook/tenant-header patterns and existing DatabaseBrowser/GraphViewer primitives. Add explicit copy explaining read-only behavior and no vault writes.
  **Must NOT do**: Do not build a full Obsidian renderer; do not implement vault writeback controls; do not show raw JSON as the only detail view; do not expose absolute backend paths in UI.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: dashboard workflows, graph UI, upload/path forms, and accessibility.
  - Skills: `[]`.
  - Omitted: `ultrabrain` - UI work is complex but bounded by API contracts.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: T34 | Blocked By: T22, T27, T32

  **References**:
  - Upload UI supported formats: `dashboard/frontend/src/components/FileUpload.tsx:5` and upload zone `FileUpload.tsx:383` - extend without regressing existing upload behavior.
  - Graph visualization: `dashboard/frontend/src/components/GraphViewer.tsx:1`, `:172`, `:1480` - Reagraph mapping and controls.
  - Graph API hook: `dashboard/frontend/src/hooks/useApi.ts:990` - current graph fetch pattern.
  - Database detail layout: `dashboard/frontend/src/components/DatabaseBrowser.tsx:147` and `:680` - detail patterns after Task 27 inline placement.
  - Frontend test coverage gap: add tests for Obsidian UI behavior because current coverage is mostly `RagStudio.test.tsx`.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run` passes with Obsidian component/API-hook tests added or documented equivalent command used by project scripts.
  - [ ] `cd dashboard/frontend && npm run lint && npm run build` passes.
  - [ ] UI shows read-only sync state and counts for notes/chunks/tags/links/backlinks/unresolved links/edges.
  - [ ] Graph filter displays Obsidian note/unresolved nodes and link/embed edges without breaking non-Obsidian graph views.

  **QA Scenarios**:
  ```
  Scenario: User uploads vault snapshot and sees sync summary
    Tool: Playwright
    Steps: Open dashboard Obsidian/import surface, upload fixture vault zip, select tenant `rare-earth`, click sync, wait for result.
    Expected: Summary displays exact counts for notes, chunks, tags, links, backlinks, unresolved links, and graph edges; UI says read-only/no vault writes.
    Evidence: .sisyphus/evidence/task-33-upload-sync-ui.png

  Scenario: Obsidian graph filter shows vault links
    Tool: Playwright
    Steps: Open Graph view, enable Obsidian filter, search for a fixture note title, inspect visible node/edge labels.
    Expected: Graph shows matching `obsidian_note` node, linked note/unresolved node, and `obsidian_links_to` edge.
    Evidence: .sisyphus/evidence/task-33-graph-filter.png
  ```

  **Commit**: YES | Message: `feat(frontend): add obsidian sync and graph dashboard` | Files: frontend components/hooks/tests/styles

- [x] 34. Add Obsidian end-to-end, security, and regression verification suite

  **What to do**: Add fixture vaults and tests that verify the full read-only Obsidian workflow across parser, source acquisition, sync, metadata, graph, API, and frontend. Include normal vault, malformed frontmatter, duplicate note titles in different folders, alias resolution, unresolved links, embeds, code-fenced false positives, stale note re-sync, local path security failures, upload archive security failures, tenant isolation, and real-backend Playwright smoke. Integrate into existing tests-after strategy without requiring external services.
  **Must NOT do**: Do not rely on user’s real vault; do not require Obsidian app/plugin; do not leave fixtures with secrets/personal notes; do not mock `/v1/obsidian/*` in the real-backend smoke.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-stack regression suite and QA orchestration.
  - Skills: `[]`.
  - Omitted: `quick` - Multi-layer test suite.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: final verification | Blocked By: T28-T33

  **References**:
  - Existing synthetic platform flow: `tests/test_end_to_end_platform_flow.py:361` - canonical flow pattern.
  - Existing API contract tests: `dashboard/backend/tests/test_api_contracts.py:214` - route/schema test style.
  - Existing frontend E2E mock separation issue: `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts:145` - ensure Obsidian real-backend smoke is not route-mocked.
  - Existing markdown tests: `tests/test_p1_enhancements.py:345` - generic markdown structure baseline.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_obsidian_parser.py tests/test_obsidian_security.py tests/test_obsidian_sync.py tests/test_obsidian_graph.py dashboard/backend/tests/test_obsidian_api_contracts.py -v` passes.
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run build` passes.
  - [ ] Real-backend Playwright Obsidian smoke passes without route mocks and captures evidence.
  - [ ] Security regression tests prove rejected inputs ingest zero documents/chunks/edges.

  **QA Scenarios**:
  ```
  Scenario: Full Obsidian fixture vault smoke
    Tool: Playwright
    Steps: Start real backend/frontend, upload fixture vault snapshot, inspect sync summary, open note detail, open graph filter, query note content.
    Expected: Counts are correct, note metadata is visible, graph edges are visible, query retrieves note content, and no route mocks are active.
    Evidence: .sisyphus/evidence/task-34-obsidian-e2e.png

  Scenario: Obsidian security regression suite
    Tool: Bash
    Steps: Run `uv run pytest tests/test_obsidian_security.py -v`.
    Expected: Traversal/symlink/zip-slip/nested archive/oversize/unsupported extension cases all reject and ingest zero records.
    Evidence: .sisyphus/evidence/task-34-security-suite.txt
  ```

  **Commit**: YES | Message: `test(obsidian): add end-to-end sync and security coverage` | Files: fixture vaults, pytest suites, Playwright tests, QA scripts

- [x] 35. Define MCP Surface contract, config gate, transport, and schemas

  **What to do**: Add the Feature A MCP contract as a thin adapter over canonical `/v1`/service seams. Define exactly eight tools and stable JSON schemas: `thr_query`, `thr_get_chunk`, `thr_multi_get`, `thr_graph_neighbors`, `thr_schema_validate`, `thr_provenance_check`, `thr_eval_gate_status`, and `thr_ingestion_status`. Add `RAG_MCP_ENABLED=false` production default, stdio-first transport, optional FastAPI-mounted Streamable HTTP/SSE only when explicitly enabled, and an SDK dependency decision: use official Python MCP SDK/FastMCP-style server if license/package review passes; otherwise keep a minimal adapter with identical schemas. Define tenant/auth model: transport/session claims are authoritative; any `tenant_id` argument is only a requested scope and must match authorized claims. Define hard default caps for `top_k`, chunk bytes, `multi_get` count, graph depth/nodes/edges, timeout, total response bytes, and redaction.
  **Must NOT do**: Do not implement tool business logic yet; do not expose MCP by default; do not add mutation/admin tools; do not accept caller-supplied tenant IDs without auth-policy validation.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: integration contract, transport/security boundary, and schema design.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI work.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: T36-T37 | Blocked By: T1, T3, T4, T13, T17, T18, T19

  **References**:
  - Source recommendation: `docs/research/open-source-rag-inspiration.md:416` - MCP Surface backlog item and tool list.
  - Canonical query route: `dashboard/backend/main.py:1125` - `/v1/query` semantics to mirror.
  - Canonical graph route: `dashboard/backend/main.py:1189` - `/v1/graphs` semantics to mirror.
  - Eval route: `dashboard/backend/main.py:1353` - must be durable/computed after Task 17 before MCP exposes it.
  - Retrieval seam: `src/triple_hybrid_rag/retrieval/service.py:87` - canonical retrieval orchestration.
  - Provenance seam: `src/triple_hybrid_rag/provenance.py:87` - repository boundary for chunk/provenance reads.
  - Capability/eval seam: `src/triple_hybrid_rag/capabilities.py:672` - gate status helpers.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/mcp/test_mcp_contract.py -v` passes and asserts the exact tool set, schema fields, default disabled config, transport selection, and caps.
  - [ ] `RAG_MCP_ENABLED` defaults to disabled in production/runtime config and is documented.
  - [ ] Tool schemas label retrieved corpus text as untrusted `document_content`, never as instructions.
  - [ ] Contract docs explicitly state read-only means no corpus/config/provider/admin mutation while allowing canonical redacted query/audit traces.

  **QA Scenarios**:
  ```
  Scenario: MCP is disabled by default
    Tool: Bash
    Steps: Run `uv run pytest tests/mcp/test_mcp_contract.py::test_mcp_disabled_by_default -v`.
    Expected: Test exits 0; MCP server is not mounted/started unless `RAG_MCP_ENABLED=true`.
    Evidence: .sisyphus/evidence/task-35-mcp-disabled-default.txt

  Scenario: MCP tool set is exactly approved read-only tools
    Tool: Bash
    Steps: Run `uv run pytest tests/mcp/test_mcp_contract.py::test_exact_readonly_tool_schema_set -v`.
    Expected: Test exits 0; listed tools equal the eight approved names and no mutation/admin tools appear.
    Evidence: .sisyphus/evidence/task-35-mcp-tool-contract.txt
  ```

  **Commit**: YES | Message: `feat(mcp): define readonly tool surface contract` | Files: MCP contract/config/docs/tests

- [x] 36. Implement read-only MCP adapter tools over canonical services

  **What to do**: Implement the eight approved MCP tools by delegating to canonical service seams or `/v1`-equivalent shared handlers. `thr_query` delegates to canonical query/retrieval behavior with `top_k` and timeout caps. `thr_get_chunk` and `thr_multi_get` use tenant-scoped chunk/provenance lookup, cap text bytes and batch size, preserve request order, and return per-item errors. `thr_graph_neighbors` uses tenant-scoped graph lookup with depth/node/edge/time caps. `thr_schema_validate` validates only bundled known schemas and has no repair/write side effects. `thr_provenance_check` reads existing provenance/evidence/citation consistency only and does not recompute/mutate. `thr_eval_gate_status` reports durable/computed gate state only. `thr_ingestion_status` reports existing durable ingestion job/document status only and cannot start/retry/cancel/delete jobs. Apply the same tenant policy, provider/capability/eval gates, redaction, and error mapping as canonical `/v1` routes.
  **Must NOT do**: Do not duplicate retrieval fusion, SQL graph traversal, provenance, eval, auth, or ingestion business logic; do not bypass `/v1` policy; do not expose raw absolute paths, credentials, provider internals, raw sensitive traces, or unbounded content.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: cross-service adapter implementation with security/policy enforcement.
  - Skills: `[]`.
  - Omitted: `quick` - Multi-service integration.

  **Parallelization**: Can Parallel: NO | Wave 7 | Blocks: T37 | Blocked By: T35

  **References**:
  - Query route/service: `dashboard/backend/main.py:1125`, `src/triple_hybrid_rag/retrieval/service.py:142` - retrieval behavior source of truth.
  - Documents route: `dashboard/backend/main.py:1106` - document listing shape and tenant behavior.
  - Graph route/API: `dashboard/backend/main.py:1189`, `dashboard/backend/main.py:3451`, `src/triple_hybrid_rag/graph/sql_fallback.py:21` - graph response/traversal source.
  - Provenance repository: `src/triple_hybrid_rag/provenance.py:87` - provenance/chunk/citation read boundary.
  - Capabilities/eval gates: `src/triple_hybrid_rag/capabilities.py:672` - status reporting and gate semantics.
  - Durable ingestion/provenance tasks: T13 and T17 - MCP status tools must expose durable state, not placeholders.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/mcp/test_mcp_readonly_tools.py -v` passes for every tool's happy path and failure path.
  - [ ] Authorized tenant succeeds and wrong tenant is denied for every tool.
  - [ ] Oversized `top_k`, chunk byte, `multi_get`, graph depth/node/edge, timeout, and response-size requests are rejected or clipped with explicit structured errors.
  - [ ] Redaction tests prove secrets, raw absolute paths, provider credentials, sensitive trace fields, and provider internals are absent from MCP responses and errors.
  - [ ] Parity tests prove `thr_query`, graph status, eval status, and ingestion status align with canonical `/v1` behavior.

  **QA Scenarios**:
  ```
  Scenario: MCP query honors canonical tenant policy
    Tool: Bash
    Steps: Run `uv run pytest tests/mcp/test_mcp_readonly_tools.py::test_thr_query_denies_wrong_tenant -v`.
    Expected: Test exits 0; wrong tenant receives structured denial and no corpus content.
    Evidence: .sisyphus/evidence/task-36-mcp-query-tenant.txt

  Scenario: MCP graph neighbors are capped
    Tool: Bash
    Steps: Run `uv run pytest tests/mcp/test_mcp_readonly_tools.py::test_thr_graph_neighbors_enforces_depth_and_size_caps -v`.
    Expected: Test exits 0; depth/node/edge limits are enforced and no unrestricted graph dump is possible.
    Evidence: .sisyphus/evidence/task-36-mcp-graph-caps.txt
  ```

  **Commit**: YES | Message: `feat(mcp): implement readonly service adapter tools` | Files: MCP server/adapter modules, service wrappers, tests

- [x] 37. Add MCP documentation, client smoke, and regression suite

  **What to do**: Document MCP enablement, transports, auth/tenant behavior, tool schemas, limits, redaction, and read-only scope. Add backend integration tests plus an agent-executable MCP client smoke script such as `scripts/smoke_mcp_surface.py --server ...` that starts/connects to the enabled MCP surface, lists tools, executes representative happy/failure calls with fixture data (`mcp-fixture-tenant`, `mcp-doc-001`, `mcp-chunk-001`), and verifies no mutation/admin tools exist. Integrate MCP checks into the broader tests-after and real-backend smoke strategy without requiring manual client inspection.
  **Must NOT do**: Do not require a human MCP client session; do not include real secrets or user corpus in fixtures; do not use route mocks for real MCP smoke; do not expose MCP in default production docs as enabled.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: integration tests, smoke tooling, docs, and regression coverage.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI required for Feature A.

  **Parallelization**: Can Parallel: NO | Wave 7 | Blocks: final verification | Blocked By: T35-T36

  **References**:
  - API docs pattern: `docs/api-reference.md` - document canonical contracts and note MCP adapter relationship.
  - Dashboard backend API tests: `dashboard/backend/tests/test_api_contracts.py:214` - route/schema test style.
  - Existing smoke/evidence conventions: Tasks 25-26 - route mock separation and real-backend smoke.
  - Source backlog: `docs/research/open-source-rag-inspiration.md:416` - MCP tool list and inspirations.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/mcp/test_mcp_contract.py tests/mcp/test_mcp_readonly_tools.py dashboard/backend/tests/test_mcp_surface.py -v` passes.
  - [ ] `uv run python scripts/smoke_mcp_surface.py --server stdio` or documented equivalent local command passes and captures tool-list plus representative calls.
  - [ ] Smoke asserts exact tool set equals `thr_query`, `thr_get_chunk`, `thr_multi_get`, `thr_graph_neighbors`, `thr_schema_validate`, `thr_provenance_check`, `thr_eval_gate_status`, `thr_ingestion_status`.
  - [ ] Smoke asserts no ingestion mutation, reindex, delete, provider config, feedback submission, eval mutation, filesystem, lifecycle, or admin tools are listed.
  - [ ] Docs include enablement, disabled-by-default posture, auth/tenant model, transport options, output caps, and redaction guarantees.

  **QA Scenarios**:
  ```
  Scenario: MCP client smoke lists exact approved tools
    Tool: Bash
    Steps: Run `uv run python scripts/smoke_mcp_surface.py --server stdio --assert-tool-set`.
    Expected: Script exits 0; exact eight-tool list is printed; mutation/admin tools are absent.
    Evidence: .sisyphus/evidence/task-37-mcp-tool-smoke.txt

  Scenario: MCP regression suite covers read-only/security guarantees
    Tool: Bash
    Steps: Run `uv run pytest tests/mcp/test_mcp_contract.py tests/mcp/test_mcp_readonly_tools.py dashboard/backend/tests/test_mcp_surface.py -v`.
    Expected: Tests exit 0; tenant mismatch, unknown IDs, oversized requests, redaction, disabled default, and no-mutation assertions pass.
    Evidence: .sisyphus/evidence/task-37-mcp-regression.txt
  ```

  **Commit**: YES | Message: `test(mcp): add readonly surface smoke coverage` | Files: MCP docs, smoke script, MCP tests, fixtures

- [x] 38. Add Ingestion Review Queue state machine and canonical `/v1` APIs

  **What to do**: Implement Feature B v1 as a tenant-safe review workflow over `rag_candidate_facts`. Add explicit statuses `approved`, `rejected`, and `superseded` alongside existing `candidate_pending`, `review_required`, `conflict_detected`, `promoted`, `invalidated`, and `deleted`. Define and enforce state transitions: `review_required`/eligible `candidate_pending`/`conflict_detected` → `approved`, `rejected`, or `superseded`; `approved` → `promoted`; `promoted`, `rejected`, `superseded`, `deleted` are terminal for normal review actions. Add canonical APIs: `GET /v1/ingestion/review/candidate-facts`, `GET /v1/ingestion/review/candidate-facts/{id}`, `POST /v1/ingestion/review/candidate-facts/{id}/approve`, `POST /v1/ingestion/review/candidate-facts/{id}/reject`, `POST /v1/ingestion/review/candidate-facts/{id}/promote`, and `POST /v1/ingestion/review/candidate-facts/{id}/supersede`. Use filters `status`, `document_id`, `entity`, `relation_type`, `created_after`, cursor, and limit. Reviewer identity comes from authenticated subject/session headers; client-supplied `reviewed_by` is ignored/rejected. Mutations run atomically with row locking or optimistic preconditions (`expected_status` or `expected_updated_at`) and write append-only audit events containing `from_status`, `to_status`, actor, tenant, reason, timestamp, policy version, and override details when present.
  **Must NOT do**: Do not add generated wiki-summary review; do not add free-form graph editing; do not add batch approve/reject; do not physically delete rejected candidates; do not auto-promote `review_required` or conflicted candidates without policy checks and explicit authorized override metadata.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: state machine, API, persistence, policy gates, and graph promotion semantics.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend/API work only.

  **Parallelization**: Can Parallel: NO | Wave 8 | Blocks: T39-T40 | Blocked By: T4, T13, T15, T17, T19

  **References**:
  - Candidate status enum: `src/triple_hybrid_rag/graph/fact_promotion.py:17` - existing lifecycle states.
  - Candidate record fields: `src/triple_hybrid_rag/graph/fact_promotion.py:42` - candidate payload/review metadata.
  - Promotion service: `src/triple_hybrid_rag/graph/fact_promotion.py:270` and `:286` - promotion entrypoints and policy behavior.
  - Candidate facts schema: `database/schema.sql:561` - status/review/promoted relation fields.
  - Candidate indexes: `database/schema.sql:608` - owner/status/signature indexes.
  - Existing tests: `tests/test_graph_fact_promotion.py:69` - pending/review/conflict/promotion/invalidation patterns.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_graph_fact_promotion.py dashboard/backend/tests/test_ingestion_review_queue_api.py -v` passes.
  - [ ] OpenAPI export includes all `/v1/ingestion/review/candidate-facts*` routes and schemas.
  - [ ] Approve/reject/promote/supersede actions enforce tenant policy and reviewer attribution from auth/session context.
  - [ ] Insufficient-evidence candidates cannot be approved/promoted without explicit `override_reason`, failed gate list, actor, timestamp, and policy version.
  - [ ] Concurrent mutation attempts on the same candidate return one success and one conflict response; repeated successful promote returns existing `promoted_relation_id` without duplicate graph relation.

  **QA Scenarios**:
  ```
  Scenario: Review queue lists only tenant-visible candidates
    Tool: Bash
    Steps: Seed `review_required` candidates for tenants A and B, then run backend API test for `GET /v1/ingestion/review/candidate-facts?status=review_required` as tenant A.
    Expected: Tenant A sees only its candidate; Tenant B candidate is absent; response includes evidence summary and no raw inaccessible source content.
    Evidence: .sisyphus/evidence/task-38-review-list-tenant.txt

  Scenario: Promotion is policy-gated and idempotent
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_ingestion_review_queue_api.py::test_approve_then_promote_creates_one_relation_only -v`.
    Expected: First promote returns `status=promoted` with relation id; repeated promote returns same relation id and does not create duplicates.
    Evidence: .sisyphus/evidence/task-38-review-promote-idempotent.txt
  ```

  **Commit**: YES | Message: `feat(review): add candidate fact review queue api` | Files: graph promotion state machine, schema/migration, backend routes/schemas/tests

- [x] 39. Add dashboard Review Queue surface for candidate facts and relations

  **What to do**: Add a dashboard review queue screen integrated with canonical `/v1` APIs. Provide queue list/table/cards with filters for status, document, entity, relation type, and created date; detail drawer/page with subject/predicate/object, confidence, source document/chunk links, citations/evidence, policy gate results, conflict context, metadata, and audit history; action controls for approve, reject, promote, and supersede with required reason/override fields when policy gates fail. Render all candidate/evidence text as escaped untrusted content. Add empty/loading/error states, tenant-aware messages, conflict/missing-evidence warnings, and no raw JSON as the primary UI.
  **Must NOT do**: Do not add generated wiki-summary review UI; do not add free-form graph editing; do not use raw HTML rendering; do not trust client-entered reviewer identity; do not show inaccessible evidence/citations.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: dashboard workflow, forms, evidence display, accessibility, and safe rendering.
  - Skills: `[]`.
  - Omitted: `deep` - Backend contract must already exist from T38.

  **Parallelization**: Can Parallel: NO | Wave 8 | Blocks: T40 | Blocked By: T22, T38

  **References**:
  - Existing frontend API hook patterns: `dashboard/frontend/src/hooks/useApi.ts` - use tenant headers and canonical `/v1` patterns.
  - RAG Studio structured display patterns: `dashboard/frontend/src/components/RagStudio.tsx` - evidence/trace panels after T21.
  - Database detail layout after T27: `dashboard/frontend/src/components/DatabaseBrowser.tsx` - inline/detail patterns.
  - Graph UI relation visibility: `dashboard/frontend/src/components/GraphViewer.tsx` - link from promoted relation to graph context.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run` passes with review queue component/API-hook tests.
  - [ ] `cd dashboard/frontend && npm run lint && npm run build` passes.
  - [ ] Review queue UI can list, filter, inspect, approve, reject, promote, and supersede fixture candidates through canonical `/v1` APIs.
  - [ ] Candidate/evidence text containing `<script>alert(1)</script>` renders as escaped text and triggers no dialog/script execution.

  **QA Scenarios**:
  ```
  Scenario: Reviewer approves and promotes candidate from dashboard
    Tool: Playwright
    Steps: Open Review Queue as tenant `rare-earth`, filter `review_required`, open fixture candidate, inspect evidence, approve with reason, then promote.
    Expected: UI shows `promoted` status, relation id, audit entry, and Graph view includes promoted relation.
    Evidence: .sisyphus/evidence/task-39-review-approve-promote.png

  Scenario: Candidate text is escaped in review UI
    Tool: Playwright
    Steps: Open fixture candidate containing `<script>alert(1)</script>` in fact text/evidence; monitor dialogs and DOM text.
    Expected: No dialog fires; script appears only as escaped text; action controls remain functional.
    Evidence: .sisyphus/evidence/task-39-review-xss.png
  ```

  **Commit**: YES | Message: `feat(frontend): add candidate fact review queue` | Files: frontend review components/hooks/tests/styles

- [x] 40. Add Review Queue docs, OpenAPI/types, and end-to-end regression coverage

  **What to do**: Document Review Queue scope, statuses, transitions, reviewer policy, override semantics, audit events, and v1 exclusions. Update API reference/OpenAPI/frontend types. Add backend, graph promotion, tenant isolation, concurrency, audit, and Playwright real-backend tests. Fixtures must seed review-required, conflict-detected, insufficient-evidence, approved, rejected, superseded, and promoted candidates without relying on live LLM extraction. Include regression checks proving rejected/superseded candidates are not physically deleted and do not appear in graph retrieval as canonical relations.
  **Must NOT do**: Do not rely on manual reviewer validation; do not use route mocks for real-backend review smoke; do not store test evidence with secrets or personal data.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-stack docs/types/e2e/security regression suite.
  - Skills: `[]`.
  - Omitted: `quick` - Multi-layer validation.

  **Parallelization**: Can Parallel: NO | Wave 8 | Blocks: final verification | Blocked By: T38-T39

  **References**:
  - API docs: `docs/api-reference.md` - add canonical review queue contract.
  - OpenAPI exporter: `scripts/export_openapi.py` - verify route schemas.
  - Existing graph promotion tests: `tests/test_graph_fact_promotion.py` - extend state/transition coverage.
  - Existing dashboard API tests: `dashboard/backend/tests/test_api_contracts.py` - route/schema style.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_graph_fact_promotion.py dashboard/backend/tests/test_ingestion_review_queue_api.py tests/test_review_queue_tenant_isolation.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes.
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run build` passes.
  - [ ] Real-backend Playwright Review Queue smoke passes without route mocks and captures approve/promote, reject, cross-tenant denial, and XSS evidence.
  - [ ] Documentation states generated wiki-summary review, batch approve/reject, and free-form graph editing are out of scope for v1.

  **QA Scenarios**:
  ```
  Scenario: Real-backend review queue workflow
    Tool: Playwright
    Steps: Seed fixture review candidates, open dashboard Review Queue, approve/promote one candidate, reject another, then open Graph view.
    Expected: Promoted relation appears in graph; rejected candidate does not; audit history is visible for both actions.
    Evidence: .sisyphus/evidence/task-40-review-e2e.png

  Scenario: Review queue API security regression
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_ingestion_review_queue_api.py tests/test_review_queue_tenant_isolation.py -v`.
    Expected: Tenant mismatch, stale precondition, insufficient evidence without override, conflict without override, and physical-delete-on-reject cases all fail safely.
    Evidence: .sisyphus/evidence/task-40-review-security.txt
  ```

  **Commit**: YES | Message: `test(review): add review queue e2e and policy coverage` | Files: docs, OpenAPI/types, backend/frontend/e2e tests, fixtures

- [x] 41. Add Claim-Level Provenance contract, stable IDs, and durable schema

  **What to do**: Implement Feature C v1 as an additive first-class claim provenance layer. Add `Claim` and `ClaimReviewStatus` contracts near existing provenance contracts. Required claim fields: `claim_id`, `tenant_id`, `claim_text`, `normalized_claim_text`, `source_document_id`, `source_chunk_id`, `source_span_id`, `evidence_ids`, `source_checksum`, `extractor_id`, `extractor_version`, `compiler_model`, `model_id`, `provider`, `provider_version`, `extraction_strategy`, `confidence`, `review_status`, nullable `supersedes_claim_id`, nullable `contradicts_claim_id`, `metadata`, `created_at`, and `updated_at`. Add `stable_claim_id(...)` deterministic helper using tenant, normalized claim text, source checksum, source span/evidence signature, extractor id/version, and model/provider version; exclude mutable fields such as confidence, metadata, review status, timestamps, reviewer, and supersession links. Add durable `rag_claims` table plus `rag_claim_links` table keyed by `tenant_id`, `owner_type`, `owner_id`, and `claim_id` for candidate facts, citations, answers/traces, and future wiki exports. Add indexes for `(tenant_id, review_status, created_at DESC)`, `(tenant_id, source_document_id, source_chunk_id)`, `(tenant_id, normalized_claim_text)`, and claim links by owner/claim.
  **Must NOT do**: Do not replace `EvidenceLink` or `Citation`; do not store required claim fields only in JSON metadata; do not implement automated contradiction reasoning or claim clustering; do not merge identical claim text across different source spans.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: contract/schema design, deterministic identity, and migration safety.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend/domain only.

  **Parallelization**: Can Parallel: NO | Wave 9 | Blocks: T42-T43 | Blocked By: T4, T13

  **References**:
  - Evidence contract: `src/triple_hybrid_rag/contracts.py:311` - source-span evidence link to preserve.
  - Citation contract: `src/triple_hybrid_rag/contracts.py:370` - citations remain valid and layer claim IDs via metadata/links.
  - Provenance repository: `src/triple_hybrid_rag/provenance.py:86` - repository pattern to extend.
  - Evidence schema: `database/schema.sql:531` - exact source-span evidence links.
  - Candidate facts schema: `database/schema.sql:561` - candidate facts to link with claims.
  - Answer citations schema: `database/schema.sql:631` - answer citations to link with claims.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_provenance_contracts.py tests/test_database_migrations.py -v` passes.
  - [ ] `Claim.to_dict()` / `Claim.from_dict()` round-trip preserves every required field.
  - [ ] `stable_claim_id(...)` is stable across re-ingestion with same tenant, normalized text, source checksum/span signature, extractor/model/provider version.
  - [ ] `stable_claim_id(...)` changes when tenant, normalized claim text, source evidence signature, or extractor/model/provider version changes.
  - [ ] Fresh database schema and additive migration include `rag_claims`, `rag_claim_links`, indexes, and tenant isolation/RLS policy.

  **QA Scenarios**:
  ```
  Scenario: Claim contract round-trip preserves provenance fields
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_provenance_contracts.py::test_claim_round_trip_preserves_required_fields -v`.
    Expected: Test exits 0; all claim identity/source/review/supersession fields match exactly.
    Evidence: .sisyphus/evidence/task-41-claim-contract.txt

  Scenario: Stable claim IDs are deterministic and tenant-scoped
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_provenance_contracts.py::test_stable_claim_id_changes_on_tenant_or_source_signature -v`.
    Expected: Test exits 0; same inputs produce same ID, tenant/source/model changes produce different IDs.
    Evidence: .sisyphus/evidence/task-41-stable-claim-id.txt
  ```

  **Commit**: YES | Message: `feat(provenance): add claim contract and schema` | Files: contracts, provenance helpers, schema/migrations, claim contract tests

- [x] 42. Link claims to candidate facts, evidence, citations, and canonical APIs

  **What to do**: Extend `ProvenanceRepository` and database adapters/routes to persist, retrieve, list, and link claims. Add repository methods for `put_claim`, `get_claim`, `list_claims`, `link_claim_to_owner`, and `claims_for_owner`, enforcing tenant isolation on claim reads/writes/links/supersedes/contradicts references. Link extracted candidate facts to claims idempotently during extraction/promotion; expose linked claim provenance in candidate fact detail/review queue API without removing existing evidence/citation fields. Allow answer citations/traces to expose linked `claim_ids` via metadata or `rag_claim_links`; do not require full answer claim extraction unless the answer synthesis seam already emits claim splits. Add canonical `/v1` response schemas for claim list/detail where needed by Review Queue and provenance inspectors.
  **Must NOT do**: Do not change retrieval ranking, answer generation behavior, or citation verifier truth logic; do not let `review_status=approved` auto-promote graph facts; do not allow cross-tenant claim links or cross-tenant supersedes/contradicts references.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: persistence/API integration across provenance, extraction, citations, and review queue.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-cutting feature.

  **Parallelization**: Can Parallel: NO | Wave 9 | Blocks: T43 | Blocked By: T41, T16, T17, T19, T38

  **References**:
  - Provenance repository storage maps: `src/triple_hybrid_rag/provenance.py:94` - extend with claims/links.
  - Evidence persistence: `src/triple_hybrid_rag/provenance.py:239` - owner evidence indexing pattern.
  - Candidate fact persistence: `src/triple_hybrid_rag/provenance.py:258` - candidate facts and evidence links.
  - Retrieval citations/source spans: `src/triple_hybrid_rag/retrieval/service.py:738` and `:760` - answer evidence/citation path.
  - Entity extraction candidate insert: `src/triple_hybrid_rag/core/entity_extractor.py:683` - attach/link claim IDs during extraction.
  - Review Queue APIs: T38 - candidate detail must show linked claim provenance.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_provenance_repository.py tests/test_claim_provenance_api.py tests/test_graph_fact_promotion.py -v` passes.
  - [ ] Candidate fact detail includes linked `claim_id`, source checksum, source span/evidence IDs, extraction strategy/model/provider, confidence, review status, and nullable supersedes/contradicts references.
  - [ ] Citation/trace payloads can expose linked `claim_ids` without breaking existing citation verifier tests.
  - [ ] Cross-tenant claim links, supersedes links, and contradicts links are rejected.
  - [ ] Missing optional claim fields in legacy evidence/citation flows remain backward-compatible.

  **QA Scenarios**:
  ```
  Scenario: Candidate fact claim link is idempotent
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_provenance_repository.py::test_candidate_fact_claim_link_is_idempotent -v`.
    Expected: Test exits 0; repeated extraction/linking creates one claim and one owner link.
    Evidence: .sisyphus/evidence/task-42-candidate-claim-link.txt

  Scenario: Citation payload exposes claim IDs without verifier regression
    Tool: Bash
    Steps: Run `uv run pytest tests/test_citation_verifier.py tests/test_claim_provenance_api.py::test_answer_citation_exposes_claim_ids -v`.
    Expected: Tests exit 0; verifier behavior unchanged and claim IDs appear in response metadata/link payload.
    Evidence: .sisyphus/evidence/task-42-citation-claim-link.txt
  ```

  **Commit**: YES | Message: `feat(provenance): link claims to facts and citations` | Files: provenance repository/adapters, extraction/retrieval/API integration, tests

- [x] 43. Surface claim provenance in Review Queue/docs and add regression coverage

  **What to do**: Update Review Queue and provenance-facing dashboard/API/docs to display claim provenance fields: `claim_id`, claim text, source document/chunk/span, source checksum, extractor/compiler/model/provider/version, extraction strategy, confidence, review status, evidence IDs, supersedes/contradicts references, and audit/review state. Add filters by claim review status and claim ID where useful. Render claim/evidence text as untrusted escaped content. Document v1 scope and explicit deferrals: automated contradiction reasoning, claim clustering, confidence calibration, and retrieval ranking changes are out of scope; wiki export materialization is out of scope for Feature C and handled by Feature D tasks 44-47. Add full regression tests covering claim contract round-trip, schema, repository, API, Review Queue display, tenant isolation, legacy compatibility, invalid confidence, and XSS safety.
  **Must NOT do**: Do not add contradiction reasoning UI beyond displaying nullable/manual references; do not treat `contradicts_claim_id` as verified contradiction; do not expose raw source text/checksums/logs across tenants; do not require manual verification.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-stack docs, UI display, API shape, and regression testing.
  - Skills: `[]`.
  - Omitted: `quick` - Multiple surfaces.

  **Parallelization**: Can Parallel: NO | Wave 9 | Blocks: final verification | Blocked By: T39, T41-T42

  **References**:
  - Review Queue dashboard: T39 - add claim provenance display to candidate detail/evidence drawer.
  - API docs: `docs/api-reference.md` - add claim schemas and review queue claim fields.
  - Provenance tests: `tests/test_provenance_contracts.py:99` - preserve existing evidence/citation durability.
  - Database migration tests: `tests/test_database_migrations.py:99` - extend schema assertions.
  - Dashboard API contracts: `dashboard/backend/tests/test_api_contracts.py` - add claim fields to relevant routes.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_provenance_contracts.py tests/test_claim_provenance_repository.py tests/test_claim_provenance_api.py tests/test_provenance_contracts.py tests/test_database_migrations.py -v` passes.
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run build` passes with claim provenance display tests.
  - [ ] Review Queue candidate detail displays claim provenance fields and escapes claim/source/evidence text.
  - [ ] Docs state Feature C does not implement automated contradiction reasoning, claim clustering, confidence calibration, or retrieval ranking changes; docs point wiki export materialization to Feature D tasks 44-47.

  **QA Scenarios**:
  ```
  Scenario: Review Queue displays claim provenance safely
    Tool: Playwright
    Steps: Open Review Queue candidate detail for fixture with linked claim containing source/evidence text and nullable supersedes/contradicts references.
    Expected: Claim ID, source checksum, evidence IDs, model/extraction strategy, review status, and references are visible; text is escaped; no script executes.
    Evidence: .sisyphus/evidence/task-43-claim-review-display.png

  Scenario: Claim provenance regression suite
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_provenance_contracts.py tests/test_claim_provenance_repository.py tests/test_claim_provenance_api.py tests/test_provenance_contracts.py tests/test_database_migrations.py -v`.
    Expected: Tests exit 0; happy path, legacy compatibility, invalid confidence, review status update, supersedes/contradicts persistence, and tenant isolation all pass.
    Evidence: .sisyphus/evidence/task-43-claim-regression.txt
  ```

  **Commit**: YES | Message: `test(provenance): add claim provenance regression coverage` | Files: docs, API schemas, frontend display/tests, provenance tests

- [x] 44. Define deterministic wiki/index export contract, schemas, and canonicalization

  **What to do**: Define Feature D v1 export as a read-only deterministic artifact contract over existing tenant-scoped persisted state. Specify bundle tree, Markdown templates, JSON schemas, manifest shape, schema version, slug/collision rules, stable sorting, canonical JSON serialization, Markdown newline/Unicode normalization, deterministic zip metadata, content hash vs manifest hash, redaction profile, graph caps, and fixture expectations. Default v1 surfaces are CLI plus canonical `/v1/exports/wiki` API; no rich dashboard editor. Required logical files for fixtures include `manifest.json`, `index.md`, `documents/{document_id}-{slug}.md`, `entities/{entity_id}-{slug}.md`, `relations/{relation_id}-{slug}.md`, `claims/{claim_id}-{slug}.md`, `graph/neighborhoods/{entity_id}.json`, `reports/evals/eval-gate-summary.json`, and `reports/traces/{trace_id}.json`. Deterministic content must exclude volatile wall-clock values from `content_hash`; `generated_at` may appear only in manifest metadata and a separate `manifest_hash`.
  **Must NOT do**: Do not implement exporter logic yet; do not call LLMs; do not generate summaries; do not add an editor, writeback, graph mutation, review mutation, or Obsidian vault writer.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: deterministic artifact contract, security/redaction, schema and hash design.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 10 | Blocks: T45-T47 | Blocked By: T4, T13, T17, T19, T38-T43

  **References**:
  - Feature source: `docs/research/open-source-rag-inspiration.md:466` - deterministic wiki/index export backlog.
  - Existing OpenAPI export pattern: `scripts/export_openapi.py` - deterministic export/check command style.
  - Existing graph PNG export only: `dashboard/frontend/src/components/GraphViewer.tsx:1396` - current non-knowledge export limitation.
  - Claim provenance tasks: T41-T43 - claim IDs/review statuses must be included in export contract.
  - Review Queue tasks: T38-T40 - review statuses determine authoritative/non-authoritative labels.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_wiki_export_contracts.py -v` passes.
  - [ ] Contract defines exact bundle paths, schemas, slug collision behavior, sorting keys, redaction profile, graph caps, and checksum rules.
  - [ ] Contract states unreviewed/candidate facts are exported as `non_authoritative`, never as canonical truth.
  - [ ] Contract states absent summaries emit `summary_status="missing"` and never trigger LLM generation.

  **QA Scenarios**:
  ```
  Scenario: Export contract fixture paths are stable
    Tool: Bash
    Steps: Run `uv run pytest tests/test_wiki_export_contracts.py::test_fixture_bundle_paths_are_exact_and_stable -v`.
    Expected: Test exits 0; required manifest/index/document/entity/relation/claim/graph/report paths match contract exactly.
    Evidence: .sisyphus/evidence/task-44-export-contract-paths.txt

  Scenario: Export canonicalization excludes volatile timestamps from content hash
    Tool: Bash
    Steps: Run `uv run pytest tests/test_wiki_export_contracts.py::test_generated_at_excluded_from_content_hash -v`.
    Expected: Test exits 0; content hash is stable while manifest hash changes only when manifest metadata changes.
    Evidence: .sisyphus/evidence/task-44-export-hash-rules.txt
  ```

  **Commit**: YES | Message: `feat(export): define deterministic wiki bundle contract` | Files: export contracts/schemas/tests/docs

- [x] 45. Implement deterministic exporter service and CLI over existing state

  **What to do**: Implement `src/triple_hybrid_rag/export/wiki.py` or equivalent with pure snapshot builders, tenant-scoped data access, deterministic renderers, and CLI command `thr export wiki --tenant ... --collection ... --output ... --format markdown,json,zip`. Fetch only persisted state: documents, chunks, entities, relations, mentions, evidence links, candidate facts, claims, citations, traces, eval status, and review metadata. Build a logical bundle tree first, then serialize Markdown/JSON/zip with stable ordering, sorted JSON keys, UTF-8/LF output, sanitized stable filenames, fixed zip entry metadata, and explicit truncation markers for capped graph neighborhoods. Use read-only repeatable-read transaction where possible. CLI and API must share this same service.
  **Must NOT do**: Do not write to Postgres except optional export job state handled by T46; do not call LLMs; do not recompute facts/claims/evals; do not alter review state; do not export raw absolute paths, provider credentials, raw image bytes, or unredacted trace metadata.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: deterministic service implementation, data access, serialization, and CLI integration.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-cutting exporter.

  **Parallelization**: Can Parallel: NO | Wave 10 | Blocks: T46-T47 | Blocked By: T44

  **References**:
  - Provenance repository: `src/triple_hybrid_rag/provenance.py:86` - evidence/citation/claim source pattern after T41-T43.
  - Database evidence/facts/citations: `database/schema.sql:531`, `:561`, `:631` - persisted export source tables.
  - Graph tables: `database/schema.sql:151`, `:179`, `:207` - entity/relation/mention export source.
  - CLI patterns: `src/triple_hybrid_rag/cli.py` - add export subcommand consistent with existing CLI.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_wiki_export_determinism.py tests/test_wiki_export_service.py -v` passes.
  - [ ] Running the same fixture export twice produces byte-identical logical Markdown/JSON files and identical `content_hash`.
  - [ ] CLI output and service output are equivalent for equivalent inputs.
  - [ ] Missing summaries produce `summary_status="missing"` and no LLM/provider calls.
  - [ ] Graph neighborhood export enforces depth/node/edge caps with deterministic truncation markers.

  **QA Scenarios**:
  ```
  Scenario: Repeated exports are byte-identical
    Tool: Bash
    Steps: Run `uv run pytest tests/test_wiki_export_determinism.py::test_same_snapshot_exports_byte_identical_logical_files -v`.
    Expected: Test exits 0; repeated export files and content hash match exactly.
    Evidence: .sisyphus/evidence/task-45-export-determinism.txt

  Scenario: CLI uses same service as API/export core
    Tool: Bash
    Steps: Run `uv run pytest tests/test_wiki_export_service.py::test_cli_and_service_emit_equivalent_bundle -v`.
    Expected: Test exits 0; CLI and service bundle manifests/logical files are equivalent.
    Evidence: .sisyphus/evidence/task-45-export-cli-equivalence.txt
  ```

  **Commit**: YES | Message: `feat(export): implement deterministic wiki exporter` | Files: export service, CLI, serializers, tests

- [x] 46. Expose canonical wiki export API, status, and download surface

  **What to do**: Add canonical `/v1/exports/wiki` API using the same exporter service as the CLI. Implement `POST /v1/exports/wiki` to start/create an export, `GET /v1/exports/wiki/{job_id}` for status, and `GET /v1/exports/wiki/{job_id}/download` for safe download. API exports may write export job state and bundle files under a configured export directory/object store; this is allowed because it does not mutate corpus/graph/review state. Enforce tenant policy, optional export role/policy flag, collection scope, output caps, redaction, cleanup policy, and safe download authorization. Status must report `pending/running/completed/failed`, stable bundle checksum, file count, byte size, schema version, safe download URL, and redacted error details.
  **Must NOT do**: Do not expose arbitrary filesystem paths; do not serve persisted bundles without authorization checks; do not add dashboard editor/writeback; do not bypass `/v1` tenant policy.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: API/job/download security, tenant policy, and OpenAPI contracts.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend API only.

  **Parallelization**: Can Parallel: NO | Wave 10 | Blocks: T47 | Blocked By: T24, T45

  **References**:
  - Canonical route patterns: `dashboard/backend/main.py:1106`, `:1125`, `:1189` - `/v1` response style.
  - Existing document download route: `dashboard/backend/main.py:3099` - download safety issue already addressed by T27; follow authenticated/header-aware flow.
  - API contract tests: `dashboard/backend/tests/test_api_contracts.py` - extend for export routes.
  - OpenAPI exporter: `scripts/export_openapi.py` - route/schema check.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_wiki_export_api.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes with export schemas/routes included.
  - [ ] Cross-tenant export creation/status/download requests fail with structured denial and no artifact bytes.
  - [ ] API and CLI produce equivalent logical bundle content for equivalent fixture input.
  - [ ] Download response never exposes backend absolute bundle paths.

  **QA Scenarios**:
  ```
  Scenario: Export API creates and downloads authorized bundle
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_wiki_export_api.py::test_create_status_download_export_bundle -v`.
    Expected: Test exits 0; status reaches completed and download returns authorized bundle with expected checksum.
    Evidence: .sisyphus/evidence/task-46-export-api-download.txt

  Scenario: Cross-tenant export download denied
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_wiki_export_api.py::test_cross_tenant_download_is_denied_without_artifact_bytes -v`.
    Expected: Test exits 0; response is 403/404 and contains no bundle content.
    Evidence: .sisyphus/evidence/task-46-export-api-tenant-denial.txt
  ```

  **Commit**: YES | Message: `feat(api): expose deterministic wiki exports` | Files: backend export routes/schemas/jobs/download tests

- [x] 47. Add wiki export docs, smoke, security, and regression coverage

  **What to do**: Document export scope, CLI command, API routes, bundle schema, artifact paths, manifest/hash semantics, redaction profile, caps, tenant policy, cleanup policy, and explicit v1 deferrals. Add smoke and security tests for determinism, tenant isolation, redaction, path safety, zip determinism, graph caps, missing summaries, untrusted Markdown content, API/CLI equivalence, and no-live-provider behavior. Include fixture with `<script>alert(1)</script>` text, cross-tenant rows, fake secret/provider credential values, unsafe source filenames, large graph neighborhood, missing summary, unreviewed candidate fact, reviewed/promoted relation, claim links, trace/eval reports.
  **Must NOT do**: Do not require manual inspection; do not depend on live providers; do not include real user corpus/secrets; do not mark visual prettiness as acceptance criteria.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-stack docs, smoke tooling, security, and regression coverage.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Feature D v1 has no rich dashboard UI.

  **Parallelization**: Can Parallel: NO | Wave 10 | Blocks: final verification | Blocked By: T44-T46

  **References**:
  - API docs: `docs/api-reference.md` - document export routes and schemas.
  - Deployment docs: `docs/DEPLOYMENT_PROFILES.md:80` - backup/export operational context.
  - Feature source: `docs/research/open-source-rag-inspiration.md:466` - export inspiration and scope.
  - Existing test patterns: `tests/test_database_migrations.py`, `dashboard/backend/tests/test_api_contracts.py` - schema/API regression style.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_wiki_export_contracts.py tests/test_wiki_export_determinism.py tests/test_wiki_export_service.py tests/test_wiki_export_security.py dashboard/backend/tests/test_wiki_export_api.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes.
  - [ ] Export smoke proves repeated exports have matching content hashes and byte-identical logical files.
  - [ ] Security tests prove path traversal, unsafe slugs, zip-slip, cross-tenant reads, secret leakage, raw absolute paths, unredacted traces, raw image bytes, and unbounded graph exports fail safely.
  - [ ] Docs explicitly state no LLM generation/summaries, no editor, no Obsidian writeback, no graph/review mutation, and unreviewed facts are non-authoritative.

  **QA Scenarios**:
  ```
  Scenario: Wiki export security regression suite
    Tool: Bash
    Steps: Run `uv run pytest tests/test_wiki_export_security.py -v`.
    Expected: Tests exit 0; traversal, unsafe slug, cross-tenant, secret leakage, raw path, trace redaction, and graph cap cases all pass safely.
    Evidence: .sisyphus/evidence/task-47-export-security.txt

  Scenario: End-to-end deterministic export smoke
    Tool: Bash
    Steps: Run CLI/API fixture export twice and compare logical bundle hashes through `uv run pytest tests/test_wiki_export_determinism.py::test_cli_api_repeated_export_smoke -v`.
    Expected: Test exits 0; repeated CLI/API exports produce equivalent deterministic logical files and content hash.
    Evidence: .sisyphus/evidence/task-47-export-e2e.txt
  ```

  **Commit**: YES | Message: `test(export): add deterministic wiki export coverage` | Files: docs, export tests, fixtures, smoke scripts

- [x] 48. Add dashboard page registry, workflow navigation, and route shell

  **What to do**: Replace the fragile `currentPage` switch/static sidebar pattern with a typed declarative page registry and lightweight hash/history navigation that supports existing pages plus new workflow pages: Review Queue, Sources, Claims/Evidence, and Export Preview. Preserve existing page IDs, keyboard/focus behavior, tenant context, and lazy GraphViewer loading. Add page metadata (id, label, icon, category, feature flag/dependency, description) so future workbench surfaces do not require duplicating switch/sidebar entries. Keep URLs/bookmarks stable, e.g. `#/review-queue`, `#/sources`, `#/claims`, `#/export-preview`, while preserving existing default dashboard behavior.
  **Must NOT do**: Do not add a large router dependency unless required by tests; do not redesign the whole sidebar/theme; do not remove existing pages; do not store authoritative workflow state in localStorage.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: navigation, route shell, accessibility, and frontend architecture.
  - Skills: `[]`.
  - Omitted: `deep` - Backend contracts already handled by prior tasks.

  **Parallelization**: Can Parallel: NO | Wave 11 | Blocks: T49-T53 | Blocked By: T22, T24, T27

  **References**:
  - Current page switch: `dashboard/frontend/src/App.tsx:35` - replace with registry-driven rendering.
  - Current sidebar nav: `dashboard/frontend/src/components/Sidebar.tsx:10` - replace hardcoded item duplication with registry.
  - Existing lazy graph loading: `dashboard/frontend/src/App.tsx:17` - preserve code splitting for GraphViewer.
  - Type source: `dashboard/frontend/src/types` - update `Page` union/registry types.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run lint && npm run build` passes.
  - [ ] Existing pages remain reachable and render through the registry.
  - [ ] New workflow routes render non-mocked shells with loading/empty/unauthorized states tied to canonical API hooks or planned feature gates.
  - [ ] Sidebar keyboard navigation and visible focus work for existing and new nav items.

  **QA Scenarios**:
  ```
  Scenario: Dashboard registry routes all workflow pages
    Tool: Playwright
    Steps: Open dashboard, navigate via sidebar to Dashboard, RAG Studio, Review Queue, Sources, Claims/Evidence, Export Preview, and back to Graph.
    Expected: URL hash/page state updates for each route; page heading matches selected nav; existing pages still render.
    Evidence: .sisyphus/evidence/task-48-dashboard-navigation.png

  Scenario: Sidebar is keyboard accessible
    Tool: Playwright
    Steps: Use Tab/Enter/Arrow navigation through sidebar items to open Review Queue and Sources.
    Expected: Focus indicator is visible, controls have accessible names, and selected page changes without mouse input.
    Evidence: .sisyphus/evidence/task-48-sidebar-keyboard.txt
  ```

  **Commit**: YES | Message: `feat(frontend): add dashboard workflow navigation registry` | Files: `App.tsx`, `Sidebar.tsx`, types, tests/styles

- [x] 49. Add Source Browser and shared Claim/Evidence inspector

  **What to do**: Add a Source Browser page and reusable Claim/Evidence inspector component. Source Browser lists/searches/filters tenant-scoped sources by collection, tags, status, source type, and updated/ingested date using canonical `/v1` document/source/claim/evidence endpoints from prior tasks. Source detail shows safe source metadata, chunks, tags/collections, associated claims, citations, evidence spans, and review/export status. Shared inspector renders claim text, evidence snippets, source document/chunk/span IDs, checksums, confidence, review status, supersedes/contradicts references, extractor/model/provider, and provenance links. Use the same inspector from Source Browser, Review Queue detail, and future RAG Studio links.
  **Must NOT do**: Do not add tag/collection creation/editing; do not add a new ingestion workflow; do not render raw HTML/Markdown unsafely; do not expose raw absolute paths, secrets, inaccessible evidence, or cross-tenant data.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: data-heavy dashboard UI, reusable inspector, safe rendering, filters.
  - Skills: `[]`.
  - Omitted: `quick` - Multi-component workflow.

  **Parallelization**: Can Parallel: NO | Wave 11 | Blocks: T50-T53 | Blocked By: T38-T43, T48

  **References**:
  - Database Browser document patterns: `dashboard/frontend/src/components/DatabaseBrowser.tsx:8` and detail behavior after T27.
  - Claim provenance tasks: T41-T43 - claim/evidence payload fields.
  - Review Queue tasks: T38-T40 - inspector reuse in candidate detail.
  - Existing API hook patterns: `dashboard/frontend/src/hooks/useApi.ts` - tenant headers and canonical API usage.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run lint && npm run build` passes.
  - [ ] Source Browser filters by concrete fixture tag `policy`, collection, and status.
  - [ ] Source detail shows associated claims/evidence/citations using the shared inspector.
  - [ ] Malicious source/claim/evidence text such as `<script>alert("xss")</script>` renders inertly and triggers no script/dialog.
  - [ ] Unauthorized/missing evidence renders safe empty/error state with retry, not crash or raw JSON.

  **QA Scenarios**:
  ```
  Scenario: Source Browser filters by tag and opens evidence inspector
    Tool: Playwright
    Steps: Navigate to Sources, filter by tag `policy`, open first matching source, click linked claim/evidence.
    Expected: Matching source cards/rows show `policy`; inspector displays claim ID, evidence IDs, source span, review status, and safe snippet.
    Evidence: .sisyphus/evidence/task-49-source-browser-inspector.png

  Scenario: Inspector safely renders malicious evidence text
    Tool: Playwright
    Steps: Open fixture source/evidence containing `<script>alert("xss")</script>` and monitor dialogs.
    Expected: No dialog fires; text appears escaped; page remains usable.
    Evidence: .sisyphus/evidence/task-49-inspector-xss.txt
  ```

  **Commit**: YES | Message: `feat(frontend): add source browser and evidence inspector` | Files: source browser, claim/evidence inspector, hooks/types/tests/styles

- [x] 50. Upgrade RAG Studio with structured citation, evidence, graph-path, and trace inspectors

  **What to do**: Replace RAG Studio raw JSON primary displays with structured workbench panels. Citation/Evidence panel must show citation labels, claim IDs when available, document/chunk/span refs, quoted snippets, evidence weights, source titles/URIs redacted by policy, and feedback controls. Graph Paths panel must render path summaries with node/edge labels, relation types, review/claim status badges, and expandable debug JSON only in a `<details>` developer section. Trace Viewer must support trace detail drilldown: steps, durations, providers, redacted inputs/outputs, error states, citations/evidence/claims, and feedback links. Preserve query behavior and feedback submission, but make raw JSON non-primary.
  **Must NOT do**: Do not change retrieval ranking/answer generation; do not show raw JSON as the only UI; do not render raw HTML; do not expose unredacted traces/provider secrets.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: RAG Studio UI/UX, structured inspectors, safe rendering.
  - Skills: `[]`.
  - Omitted: `deep` - Backend contracts are prior tasks.

  **Parallelization**: Can Parallel: YES | Wave 11 | Blocks: T53 | Blocked By: T21, T41-T43, T48-T49

  **References**:
  - RAG Studio workbench: `dashboard/frontend/src/components/RagStudio.tsx:108` - current page structure.
  - Raw evidence JSON: `dashboard/frontend/src/components/RagStudio.tsx:172` - replace primary UI.
  - Raw graph path JSON: `dashboard/frontend/src/components/RagStudio.tsx:187` - replace primary UI.
  - Trace list only: `dashboard/frontend/src/components/RagStudio.tsx:224` - add detail drilldown.
  - Existing RAG Studio tests: `dashboard/frontend/src/components/RagStudio.test.tsx:64` - extend expectations.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run lint && npm run build` passes.
  - [ ] RAG Studio query results render citation/evidence cards, graph path summaries, and trace detail; raw JSON exists only in optional details/debug controls.
  - [ ] Citation/evidence/trace text is escaped and redacted according to API payloads.
  - [ ] Feedback controls still submit answer/citation/entity/relation feedback through `/v1/feedback`.

  **QA Scenarios**:
  ```
  Scenario: RAG Studio shows structured evidence instead of raw JSON primary UI
    Tool: Playwright
    Steps: Run fixture RAG Studio query, inspect answer, citations, evidence, graph paths, and trace detail panels.
    Expected: Cards/summaries show labels, claim IDs, source refs, snippets, scores, and status badges; raw JSON is only inside collapsed debug details.
    Evidence: .sisyphus/evidence/task-50-rag-studio-evidence.png

  Scenario: Feedback still works from structured inspectors
    Tool: Playwright
    Steps: Click answer feedback and citation feedback from structured cards.
    Expected: `/v1/feedback` succeeds and UI shows redacted recorded status.
    Evidence: .sisyphus/evidence/task-50-rag-studio-feedback.txt
  ```

  **Commit**: YES | Message: `feat(frontend): structure rag studio evidence inspectors` | Files: `RagStudio.tsx`, shared inspector components, hooks/types/tests/styles

- [x] 51. Add graph review, claim, temporal, and supersession overlays

  **What to do**: Upgrade GraphViewer to show review/claim/temporal status overlays from canonical `/v1/graphs` or companion `/v1/graphs/overlays` payloads. Nodes/edges must show non-color-only indicators for approved/promoted, rejected, superseded, invalidated, conflict-detected, pending/non-authoritative, Obsidian note/unresolved, and claim-linked states. Add filters/toggles for review status, claim status, source type, relation type, and temporal validity if present. Node/edge detail panel links to Claim/Evidence inspector, Review Queue item, Source Browser source, and Export Preview snapshot when applicable.
  **Must NOT do**: Do not add graph editing/mutation; do not replace graph layout engine unless required; do not use color as the only status indicator; do not render inaccessible hover-only details.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: graph visualization, overlay UX, accessibility, and inspector integration.
  - Skills: `[]`.
  - Omitted: `ultrabrain` - Complex but bounded UI over existing graph component.

  **Parallelization**: Can Parallel: YES | Wave 11 | Blocks: T53 | Blocked By: T31-T32, T38-T43, T48-T49

  **References**:
  - GraphViewer component: `dashboard/frontend/src/components/GraphViewer.tsx:1148` - current graph page.
  - Current graph mapping: `dashboard/frontend/src/components/GraphViewer.tsx:172` - API to Reagraph data transform.
  - Existing graph export: `dashboard/frontend/src/components/GraphViewer.tsx:1396` - preserve PNG export.
  - Obsidian graph task: T31 - note/unresolved node types.
  - Review/claim tasks: T38-T43 - statuses and claim links.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run lint && npm run build` passes.
  - [ ] Graph status overlay shows text/icon/shape indicators for promoted, rejected, superseded, invalidated, conflict, pending, and non-authoritative states.
  - [ ] Filters/toggles work without breaking baseline graph view or PNG export.
  - [ ] Keyboard-accessible node/edge detail panel links to claim/evidence/source/review detail where available.

  **QA Scenarios**:
  ```
  Scenario: Graph overlays show non-color review and claim status
    Tool: Playwright
    Steps: Open Graph view with fixture statuses, enable status overlay, select promoted, rejected, superseded, and pending edges.
    Expected: Each status has visible text/icon/shape label; no status is conveyed only by color.
    Evidence: .sisyphus/evidence/task-51-graph-overlays.png

  Scenario: Graph overlay links to evidence inspector
    Tool: Playwright
    Steps: Select a claim-linked edge and activate Evidence/Claim detail link via keyboard.
    Expected: Claim/Evidence inspector opens with matching claim ID and source span; focus moves predictably.
    Evidence: .sisyphus/evidence/task-51-graph-inspector-link.txt
  ```

  **Commit**: YES | Message: `feat(frontend): add graph status overlays` | Files: `GraphViewer.tsx`, graph hooks/types/tests/styles

- [x] 52. Add deterministic Export Preview dashboard surface

  **What to do**: Add Export Preview page over `/v1/exports/wiki` and related status/download routes. UI shows export configuration summary, manifest, schema version, content hash, manifest hash, file count, byte size, file tree, redaction/cap metadata, non-authoritative warnings, missing summary statuses, and selected escaped Markdown/JSON preview. Provide actions to create export, refresh status, download authorized bundle, and copy safe manifest/checksum values. Preview must not edit content, publish, sync to external systems, or write back to Obsidian.
  **Must NOT do**: Do not add Markdown editor, writeback, publishing, external sync, LLM generation, raw HTML preview, or arbitrary filesystem path exposure.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: export workflow UI, file tree/preview, safe Markdown/JSON rendering.
  - Skills: `[]`.
  - Omitted: `deep` - Export API exists from T46.

  **Parallelization**: Can Parallel: YES | Wave 11 | Blocks: T53 | Blocked By: T44-T48

  **References**:
  - Export API tasks: T44-T47 - bundle schema, status, download, redaction/caps.
  - File download bugfix precedent: T27 - authenticated download flow.
  - Dashboard route shell: T48 - add Export Preview route.
  - Markdown security guardrails: Feature D tasks and this task's XSS criteria.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run lint && npm run build` passes.
  - [ ] Export Preview can create an export, show status, display manifest/checksums/file tree, preview selected Markdown/JSON safely, and download via authenticated API.
  - [ ] Preview shows non-authoritative warning for unreviewed facts and `summary_status="missing"` for absent summaries.
  - [ ] Malicious Markdown/HTML content is escaped/sanitized and no script executes.

  **QA Scenarios**:
  ```
  Scenario: Export Preview shows deterministic manifest and file tree
    Tool: Playwright
    Steps: Navigate to Export Preview, create fixture export, wait for completed status, open manifest and document preview.
    Expected: Content hash, manifest hash, schema version, file count, file tree, redaction/cap metadata, and safe preview are visible.
    Evidence: .sisyphus/evidence/task-52-export-preview.png

  Scenario: Export Preview cannot edit or write back
    Tool: Playwright
    Steps: Inspect Export Preview controls and attempt keyboard navigation through preview content.
    Expected: No editor/writeback/publish controls exist; preview content is read-only; download uses authenticated API.
    Evidence: .sisyphus/evidence/task-52-export-readonly.txt
  ```

  **Commit**: YES | Message: `feat(frontend): add deterministic export preview` | Files: export preview components/hooks/types/tests/styles

- [x] 53. Add dashboard UX docs, generated types, accessibility, and real-backend E2E regression suite

  **What to do**: Update dashboard docs and generated/frontend types for new workflow surfaces. Add component tests and real-backend Playwright tests covering navigation, Review Queue, Source Browser, Claim/Evidence inspector, RAG Studio structured inspectors, Graph overlays, and Export Preview. Real-backend smoke must seed fixtures and hit real `/v1` APIs without route mocks. Add accessibility checks for keyboard navigation, accessible names, visible focus, non-color status indicators, loading/empty/error screen-reader states, and focus management for drawers/details. Add security tests for untrusted source/claim/evidence/Markdown text.
  **Must NOT do**: Do not require manual browser inspection; do not route-mock `/v1` in real-backend smoke; do not add broad visual snapshot-only tests as the only acceptance signal.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-surface QA, accessibility, docs/types, real-backend Playwright.
  - Skills: `[]`.
  - Omitted: `quick` - Multi-surface regression suite.

  **Parallelization**: Can Parallel: NO | Wave 11 | Blocks: final verification | Blocked By: T48-T52

  **References**:
  - Dashboard README: `dashboard/README.md` - update flows table and security/troubleshooting docs.
  - Frontend tests: `dashboard/frontend/src/components/RagStudio.test.tsx:64` - expand component test style.
  - Existing mocked E2E separation issue: `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts:145` - ensure real-backend suite is not route-mocked.
  - Feature surfaces: T48-T52 - all must be covered.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test -- --run && npm run lint && npm run build` passes.
  - [ ] Real-backend Playwright dashboard UX smoke passes without route mocks and captures evidence for all Feature E surfaces.
  - [ ] Accessibility tests verify keyboard operation, accessible names, visible focus, non-color indicators, screen-reader loading/empty/error states, and drawer focus management.
  - [ ] Security tests prove `<script>alert("xss")</script>` in source/claim/evidence/Markdown text is inert across all inspectors/previews.
  - [ ] Docs list v1 surfaces and explicitly defer Markdown editing/writeback, Obsidian writeback, generated wiki editing, graph editing, and design-system overhaul.

  **QA Scenarios**:
  ```
  Scenario: Real-backend dashboard workbench smoke
    Tool: Playwright
    Steps: Seed fixtures, navigate Review Queue, Sources, Claims/Evidence, RAG Studio, Graph overlays, and Export Preview without route mocks.
    Expected: Each surface loads real tenant-scoped `/v1` data, primary workflows complete, and screenshots/evidence are captured.
    Evidence: .sisyphus/evidence/task-53-dashboard-workbench-e2e.png

  Scenario: Dashboard accessibility and XSS regression
    Tool: Playwright
    Steps: Run accessibility workflow over new pages using keyboard only and fixtures containing malicious source/evidence/Markdown strings.
    Expected: Focus/accessibility assertions pass; malicious strings are inert and escaped/sanitized; no dialogs execute.
    Evidence: .sisyphus/evidence/task-53-dashboard-a11y-xss.txt
  ```

  **Commit**: YES | Message: `test(frontend): add dashboard workbench e2e coverage` | Files: docs, generated types, component tests, Playwright real-backend tests, fixtures

- [x] 54. Define Code-Aware Ingestion capability, config, CLI/API contract, and graph namespace

  **What to do**: Add Feature F as an optional disabled-by-default capability. Add config fields such as `rag_code_ingestion_enabled: bool = False`, allowed roots, max files, max file bytes, max total bytes, max archive uncompressed bytes, max depth, parser dependency mode, fallback mode (`skip` or `text_degraded`), and ignore glob settings. Add capability registry entry and CLI/API contract: `thr ingest <repo> --code-aware` is refused unless feature flag and explicit code mode are enabled; normal document ingestion behavior remains unchanged. Define v1 language scope: Python and TypeScript/JavaScript only. Define graph namespace and schema contract: separate code graph tables or equivalent `rag_code_files`, `rag_code_modules`, `rag_code_symbols`, `rag_code_edges`; node types `code_file`, `code_module`, `code_symbol`; relation types `defines`, `imports`, `depends_on`; no `calls` unless deterministic resolution is proven by tests. Define parser statuses: `parsed`, `degraded`, `unsupported`, `parse_error`, `skipped_ignored`, `skipped_binary`, `skipped_oversize`, `skipped_secret`.
  **Must NOT do**: Do not enable code ingestion by default; do not change generic recursive ingestion; do not overload domain `rag_entities`/`rag_relations` with code symbols; do not implement parsing/scanning yet.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: capability contract, config, CLI/API scope, graph namespace, and safety defaults.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 12 | Blocks: T55-T61 | Blocked By: T3, T4, T13

  **References**:
  - Feature source: `docs/research/open-source-rag-inspiration.md:496` - Code-Aware Ingestion Mode backlog.
  - CLI parser: `src/triple_hybrid_rag/cli.py:43` and existing ingest command around `cli.py:47` - add explicit code-aware option without changing defaults.
  - Ingestion service seam: `src/triple_hybrid_rag/ingestion/service.py` - canonical staged ingestion/strategy pattern.
  - Config pattern: `src/triple_hybrid_rag/config.py` - add pydantic settings fields.
  - Existing graph domain schema: `database/schema.sql:151` and `:179` - keep code graph namespaced/separate.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_ingestion_contract.py -v` passes.
  - [ ] With `RAG_CODE_INGESTION_ENABLED=false`, `thr ingest tests/fixtures/codebase_sample --code-aware` refuses safely and normal `thr ingest` behavior is unchanged.
  - [ ] Contract defines exact node/edge types, parser statuses, config defaults, language scope, fallback behavior, and dependency/license review requirements.
  - [ ] Schema migration tests assert code graph storage is tenant-isolated and separate from domain graph entities/relations.

  **QA Scenarios**:
  ```
  Scenario: Code ingestion disabled by default
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_ingestion_contract.py::test_code_ingestion_disabled_refuses_explicit_mode -v`.
    Expected: Test exits 0; explicit code-aware mode is denied with structured reason and normal ingestion is unchanged.
    Evidence: .sisyphus/evidence/task-54-code-disabled-default.txt

  Scenario: Code graph namespace is separate from domain graph
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_ingestion_contract.py::test_code_graph_schema_does_not_use_domain_entities_for_symbols -v`.
    Expected: Test exits 0; contract/schema uses code-specific storage and relation types.
    Evidence: .sisyphus/evidence/task-54-code-graph-namespace.txt
  ```

  **Commit**: YES | Message: `feat(code): define code ingestion capability contract` | Files: config/capability/CLI contract/schema/tests

- [x] 55. Implement safe code repository/source scanner with ignores, caps, and secret exclusion

  **What to do**: Implement code source acquisition scanner for local repos/paths and uploaded archives using strict path safety. Resolve every local path under configured allow roots; reject symlink escape, archive ZipSlip/TarSlip, absolute archive paths, `..` traversal, hardlinks/device files, and extraction root escape. Honor `.gitignore` plus built-in excludes: `.git/**`, `.hg/**`, `.svn/**`, `node_modules/**`, `dist/**`, `build/**`, `.next/**`, `coverage/**`, `vendor/**`, `.venv/**`, `venv/**`, `__pycache__/**`, `*.min.js`, `*.map`, binaries, generated artifacts, lock/vendor artifacts unless explicitly allowed. Skip/redact secret-like files: `.env*`, `*.pem`, `*.key`, `id_rsa*`, `*.p12`, `credentials.json`, `secrets.*`; add simple content detection so `SECRET_TOKEN`/private keys are not embedded. Emit a manifest with parser eligibility, skip status, relative path, file checksum, content hash, language, size, and source root ID without exposing absolute backend paths.
  **Must NOT do**: Do not execute code; do not run package-manager/build/test hooks; do not start LSP servers; do not read beyond caps; do not ingest secrets/vendor/build artifacts.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: source acquisition security, ignore semantics, archive/path safety.
  - Skills: `[]`.
  - Omitted: `quick` - Security-sensitive scanner.

  **Parallelization**: Can Parallel: NO | Wave 12 | Blocks: T56-T61 | Blocked By: T29, T54

  **References**:
  - Obsidian source acquisition task: T29 - reuse archive/path safety guardrails.
  - Existing CLI scanning limitation: `src/triple_hybrid_rag/cli.py:20` and directory ingestion around `cli.py:93` - do not reuse extension-only scanner as-is.
  - Provenance receipts: T13 - scanner manifest must preserve source checksums and safe refs.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_source_scanner.py -v` passes.
  - [ ] Scanner rejects symlink escape, ZipSlip/TarSlip, absolute paths, traversal, oversize files, too many files, binaries, ignored dirs, and secret-like files.
  - [ ] Fixture files `tests/fixtures/codebase_sample/.env` and `tests/fixtures/codebase_sample/private_key.pem` produce no chunks/nodes/embeddings/export content containing `SECRET_TOKEN` or `BEGIN PRIVATE KEY`.
  - [ ] Scanner manifest contains repo-relative paths only, never absolute backend paths.

  **QA Scenarios**:
  ```
  Scenario: Secret files are skipped before embedding/storage
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_source_scanner.py::test_secret_files_are_skipped_and_not_embedded -v`.
    Expected: Test exits 0; `.env` and private key fixtures are skipped and sensitive strings are absent from outputs.
    Evidence: .sisyphus/evidence/task-55-code-secret-skip.txt

  Scenario: Archive traversal is rejected
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_source_scanner.py::test_zip_slip_and_tar_slip_are_rejected -v`.
    Expected: Test exits 0; unsafe archive entries are rejected before extraction outside sandbox.
    Evidence: .sisyphus/evidence/task-55-code-archive-security.txt
  ```

  **Commit**: YES | Message: `feat(code): add safe code source scanner` | Files: source scanner, config, fixtures, security tests

- [x] 56. Implement AST-aware chunking for Python and TypeScript/JavaScript

  **What to do**: Add code parser adapters for Python and TypeScript/JavaScript. Python may use stdlib `ast`; TS/JS uses approved optional parser dependency after license/package review, otherwise returns `parser_status="unsupported"`/`degraded` with no fake symbols. Extract file/module overview chunks and symbol chunks for modules, classes, functions/methods, exported functions/classes, interfaces/types/enums where supported, preserving exact line/column/char/byte spans, content hash, language, file path, module name, symbol name, symbol kind, parser id/version/status, and source root ID. For parse errors, ingestion completes and either skips or line-window text-fallbacks per configured policy with explicit `parse_error`/`degraded` status. Only `parsed` files emit symbol nodes.
  **Must NOT do**: Do not emit fake symbols for unsupported/parser-error files; do not infer call graph edges unless deterministic tests prove reliability; do not execute/import source code; do not require external API keys.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: parser adapters, AST chunking, spans, fallback semantics.
  - Skills: `[]`.
  - Omitted: `quick` - Multi-language parser work.

  **Parallelization**: Can Parallel: NO | Wave 12 | Blocks: T57-T61 | Blocked By: T55

  **References**:
  - Existing generic chunker: `src/triple_hybrid_rag/core/chunker.py` - preserve general chunking but add code-specific strategy.
  - Semantic Markdown parser: `src/triple_hybrid_rag/ingestion/semantic_chunker.py:465` - structure parser pattern, not enough for symbols.
  - Ingestion service strategy seam: `src/triple_hybrid_rag/ingestion/service.py` - add code strategy without disrupting legacy.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_ast_chunking.py -v` passes.
  - [ ] Python fixture `tests/fixtures/codebase_sample/python_app/src/sample_app/math_utils.py` emits module `sample_app.math_utils` and symbol `sample_app.math_utils.add` with exact line/span metadata.
  - [ ] TS/JS fixture emits expected exported symbols when parser dependency is installed; without dependency, file chunks are `unsupported`/`degraded` and emit no fake symbols.
  - [ ] Malformed fixture `tests/fixtures/codebase_sample/python_app/src/sample_app/broken.py` completes ingestion with explicit parse status and configured fallback/skip behavior.

  **QA Scenarios**:
  ```
  Scenario: Python AST chunking emits exact symbol spans
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_ast_chunking.py::test_python_symbol_chunks_have_exact_spans -v`.
    Expected: Test exits 0; `sample_app.math_utils.add` has expected line range, kind, module, and checksum metadata.
    Evidence: .sisyphus/evidence/task-56-python-symbol-spans.txt

  Scenario: Unsupported parser does not fake symbols
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_ast_chunking.py::test_ts_parser_missing_degrades_without_fake_symbols -v`.
    Expected: Test exits 0; TS file has `unsupported`/`degraded` status and no symbol nodes.
    Evidence: .sisyphus/evidence/task-56-parser-degraded.txt
  ```

  **Commit**: YES | Message: `feat(code): add ast aware code chunking` | Files: code parser/chunker modules, fixtures, AST tests

- [x] 57. Persist namespaced code graph nodes and dependency edges

  **What to do**: Persist code graph separately from domain graph. Add code file/module/symbol records with deterministic IDs based on tenant, source root ID, normalized repo-relative path, module path, symbol path, and parser version. Add `defines` edges from files/modules to symbols, `imports` edges for static imports, and `depends_on` edges for resolved local imports/dependencies. Store unresolved/external imports as metadata with `target_status`, not fake internal nodes unless explicitly modeled as external modules. Every node/edge carries tenant ID, source root ID, relative path, file checksum, parser id/version/status, source span, content hash, confidence/source, and provenance evidence IDs. Add RLS/tenant isolation and indexes for file/module/symbol lookup and dependency traversal.
  **Must NOT do**: Do not use domain `rag_entities`/`rag_relations` for code symbols; do not emit speculative `calls` edges in v1; do not mix code graph and business-domain graph without explicit namespaces.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: schema, graph identity, dependency resolution, provenance.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend graph work.

  **Parallelization**: Can Parallel: NO | Wave 12 | Blocks: T58-T61 | Blocked By: T56, T41-T43

  **References**:
  - Existing domain graph schema: `database/schema.sql:151`, `:179`, `:207` - avoid overloading.
  - Provenance evidence schema: `database/schema.sql:531` - link code graph edges to source spans.
  - Claim provenance tasks: T41-T43 - link code-derived claims/facts when applicable.
  - Graph retrieval patterns: `src/triple_hybrid_rag/graph/sql_fallback.py` - use only if namespace-safe.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_graph.py -v` passes.
  - [ ] Fixture graph includes file/module/symbol nodes, `defines`, `imports`, and `depends_on` edges for `sample_app.main -> sample_app.math_utils`.
  - [ ] Code graph records are tenant-isolated and separate from `rag_entities`/`rag_relations`.
  - [ ] Unresolved/external imports are labeled as metadata with target status and do not create fake local symbols.

  **QA Scenarios**:
  ```
  Scenario: Code graph stores resolved imports and symbols
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_graph.py::test_python_fixture_emits_file_module_symbol_and_dependency_edges -v`.
    Expected: Test exits 0; graph has expected file/module/symbol nodes and `defines`/`imports`/`depends_on` edges.
    Evidence: .sisyphus/evidence/task-57-code-graph-edges.txt

  Scenario: Code graph tenant isolation
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_graph.py::test_code_graph_tenant_isolation -v`.
    Expected: Test exits 0; tenant B cannot read tenant A code nodes/edges.
    Evidence: .sisyphus/evidence/task-57-code-graph-tenant.txt
  ```

  **Commit**: YES | Message: `feat(code): persist namespaced code graph` | Files: schema/migrations, graph store, tests

- [x] 58. Integrate code chunks with retrieval, provenance, and safe citations

  **What to do**: Integrate code chunks into existing lexical/semantic retrieval paths while preserving symbol metadata and exact source spans. Search results for code must include language, repo/source root ID, relative path, module, symbol name/kind, line range, parser status, content hash, evidence IDs, and source checksum. Add code-specific citation formatting with file path and line range. Ensure code chunks can participate in claim/provenance where applicable without confusing natural-language claims with code symbols. Add capability/eval gate so code-aware retrieval behavior is disabled until code ingestion capability is enabled and evaluated.
  **Must NOT do**: Do not change non-code retrieval behavior; do not expose absolute paths/secrets; do not mark degraded/unsupported chunks as symbol-precise; do not execute code for retrieval.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: retrieval/provenance integration with code metadata and safety.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-service behavior.

  **Parallelization**: Can Parallel: NO | Wave 12 | Blocks: T59-T61 | Blocked By: T57, T16-T18

  **References**:
  - Retrieval service: `src/triple_hybrid_rag/retrieval/service.py:142` - canonical retrieval path.
  - Citation/evidence conversion: `src/triple_hybrid_rag/retrieval/service.py:760` - evidence link from result pattern.
  - Citation verifier: `src/triple_hybrid_rag/citations.py` - preserve citation safety behavior.
  - Provenance contracts: `src/triple_hybrid_rag/contracts.py:311` - evidence links with source spans.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_retrieval_provenance.py -v` passes.
  - [ ] Retrieval for query `where is add defined` returns `sample_app.math_utils.add` with relative path and exact line range.
  - [ ] Non-code document retrieval tests remain unchanged.
  - [ ] Degraded/unsupported code chunks are labeled honestly and do not show symbol-specific citation claims.

  **QA Scenarios**:
  ```
  Scenario: Code retrieval returns symbol metadata and citations
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_retrieval_provenance.py::test_code_retrieval_preserves_symbol_metadata_and_line_citation -v`.
    Expected: Test exits 0; result includes symbol, file path, line range, evidence ID, and no absolute path.
    Evidence: .sisyphus/evidence/task-58-code-retrieval-citation.txt

  Scenario: Non-code retrieval unaffected
    Tool: Bash
    Steps: Run existing focused retrieval tests plus code retrieval tests.
    Expected: Existing non-code retrieval assertions pass unchanged.
    Evidence: .sisyphus/evidence/task-58-non-code-regression.txt
  ```

  **Commit**: YES | Message: `feat(code): integrate code chunks with retrieval provenance` | Files: retrieval/provenance integration, citation formatting, tests

- [x] 59. Generate deterministic blast-radius reports from code graph

  **What to do**: Add deterministic blast-radius report generation for a file, module, or symbol. Reports include impacted files, symbols, local imports/dependents, upstream/downstream dependency context, unresolved/external imports, parser coverage, skipped/degraded files, confidence/source for each edge, and limitations. Provide CLI/API surface only if code capability is enabled, e.g. `thr code blast-radius --symbol sample_app.math_utils.add` and canonical `/v1/code/blast-radius` if API scope is enabled by T54. Output Markdown/JSON with stable ordering and deterministic hashes.
  **Must NOT do**: Do not claim runtime impact beyond static graph evidence; do not run tests/builds; do not infer speculative call graph impact; do not mutate code or graph state.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph traversal, deterministic reporting, honest limitations.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Backend/reporting work.

  **Parallelization**: Can Parallel: YES | Wave 12 | Blocks: T61 | Blocked By: T57-T58

  **References**:
  - Code graph task: T57 - source of nodes/edges.
  - Deterministic export task: T44-T47 - serialization/hash patterns.
  - MCP task: T35-T37 - future MCP tool can wrap this later, but do not add extra MCP tool in Feature F unless explicitly planned.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_blast_radius.py -v` passes.
  - [ ] Blast-radius report for `sample_app.math_utils.add` includes expected impacted file `src/sample_app/main.py` through resolved local import/dependency.
  - [ ] Reports include parser coverage and limitation sections when unresolved/external/degraded files exist.
  - [ ] Repeated reports over same fixture are byte-identical.

  **QA Scenarios**:
  ```
  Scenario: Blast-radius report includes resolved dependents
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_blast_radius.py::test_symbol_blast_radius_reports_resolved_dependents -v`.
    Expected: Test exits 0; report includes `sample_app.main` dependent and edge evidence.
    Evidence: .sisyphus/evidence/task-59-blast-radius-dependents.txt

  Scenario: Blast-radius reports limitations honestly
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_blast_radius.py::test_report_marks_unresolved_and_degraded_edges -v`.
    Expected: Test exits 0; unresolved/degraded inputs are visible and not treated as complete impact.
    Evidence: .sisyphus/evidence/task-59-blast-radius-limitations.txt
  ```

  **Commit**: YES | Message: `feat(code): add deterministic blast radius reports` | Files: blast-radius service/CLI/API if enabled, tests

- [x] 60. Extend deterministic wiki export with codebase index pages

  **What to do**: Extend Feature D exporter to include deterministic codebase wiki pages when code-aware ingestion data exists. Outputs include file tree, module index, symbol index, per-file pages, per-module pages, per-symbol pages, dependency summary, blast-radius report links, parser coverage, skipped/degraded file list, secret/ignored count summaries, and provenance/evidence line refs. Sort outputs deterministically and reuse export canonicalization/hash rules. Codebase export must be structural and derived from persisted code graph/chunks, not LLM-generated prose.
  **Must NOT do**: Do not generate freeform summaries with LLMs; do not include raw secrets or absolute paths; do not mark degraded/unsupported files as symbol-complete; do not write back to repos.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: export integration across code graph/reports/wiki artifacts.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Export backend only.

  **Parallelization**: Can Parallel: YES | Wave 12 | Blocks: T61 | Blocked By: T44-T47, T57-T59

  **References**:
  - Deterministic export tasks: T44-T47 - extend bundle contract and service.
  - Code graph task: T57 - source of file/module/symbol/edge data.
  - Blast-radius task: T59 - link reports into codebase wiki.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_wiki_export.py -v` passes.
  - [ ] Export includes deterministic pages for file tree, modules, symbols, per-file/per-symbol pages, dependency summary, parser coverage, and skipped/degraded files.
  - [ ] Running codebase wiki export twice yields byte-identical logical Markdown/JSON files and stable content hash.
  - [ ] Secret and ignored file fixtures are absent from exported content except aggregate safe counts.

  **QA Scenarios**:
  ```
  Scenario: Codebase wiki export contains symbol index and file pages
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_wiki_export.py::test_codebase_wiki_exports_symbol_and_file_indexes -v`.
    Expected: Test exits 0; export has module/symbol/file pages with stable paths and expected symbols.
    Evidence: .sisyphus/evidence/task-60-code-wiki-pages.txt

  Scenario: Codebase wiki export is deterministic and secret-safe
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_wiki_export.py::test_codebase_wiki_deterministic_and_secret_safe -v`.
    Expected: Test exits 0; repeated exports match and sensitive fixture strings are absent.
    Evidence: .sisyphus/evidence/task-60-code-wiki-deterministic.txt
  ```

  **Commit**: YES | Message: `feat(export): add deterministic codebase wiki pages` | Files: export extensions, code wiki serializers, tests

- [x] 61. Add Code-Aware Ingestion docs, fixtures, security, and end-to-end regression coverage

  **What to do**: Add fixture repositories for Python and TS/JS plus unsupported/malformed/secret/vendor/build cases. Document v1 scope, config flags, CLI/API usage, supported languages, parser dependency behavior, fallback statuses, ignore patterns, secret policy, graph schema, retrieval metadata, blast-radius semantics, deterministic codebase export, and explicit deferrals. Add end-to-end tests covering disabled default, scanner security, AST chunking, code graph, retrieval/provenance, blast-radius, codebase wiki export, tenant isolation/RLS, no source execution/network, and non-code ingestion regression.
  **Must NOT do**: Do not require external API keys, running infrastructure for unit tests, live parser services, package manager installs from fixture repos, or manual inspection.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: fixtures, docs, security regression, cross-feature e2e coverage.
  - Skills: `[]`.
  - Omitted: `quick` - Broad regression suite.

  **Parallelization**: Can Parallel: NO | Wave 12 | Blocks: final verification | Blocked By: T54-T60

  **References**:
  - Feature source: `docs/research/open-source-rag-inspiration.md:496` - Code-Aware Ingestion backlog.
  - AGENTS testing conventions: no infrastructure/API requirements for non-E2E tests.
  - Existing CLI tests: `tests/test_multi_tenancy.py` and `tests/test_unified_ingestion_service.py` - CLI and ingestion regression patterns.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_code_ingestion_contract.py tests/test_code_source_scanner.py tests/test_code_ast_chunking.py tests/test_code_graph.py tests/test_code_retrieval_provenance.py tests/test_code_blast_radius.py tests/test_code_wiki_export.py -v` passes.
  - [ ] `uv run ruff check src/ tests/` passes for touched files.
  - [ ] `uv run mypy src/` passes or only pre-existing unrelated warnings remain documented.
  - [ ] Docs explicitly state no live watchers, no editing/refactoring/PR generation, no source execution, no package manager/build/test hooks, no full LSP replacement, and no broad language support in v1.
  - [ ] End-to-end fixture proves Python + TS/JS happy paths, unsupported Ruby behavior, malformed Python fallback, secret exclusion, vendor/build ignore, blast-radius output, and codebase wiki export.

  **QA Scenarios**:
  ```
  Scenario: Code-aware ingestion full fixture regression
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_ast_chunking.py tests/test_code_graph.py tests/test_code_retrieval_provenance.py tests/test_code_blast_radius.py tests/test_code_wiki_export.py -v`.
    Expected: Tests exit 0; Python/TS fixtures produce expected chunks, symbols, edges, retrieval metadata, reports, and exports.
    Evidence: .sisyphus/evidence/task-61-code-e2e.txt

  Scenario: Code-aware ingestion security regression
    Tool: Bash
    Steps: Run `uv run pytest tests/test_code_source_scanner.py -v`.
    Expected: Tests exit 0; traversal, symlink, archive, secret, binary, vendor/build, cap, and unsupported cases fail safely or degrade honestly.
    Evidence: .sisyphus/evidence/task-61-code-security.txt
  ```

  **Commit**: YES | Message: `test(code): add code ingestion e2e coverage` | Files: docs, fixtures, code ingestion tests, security tests

- [x] 62. Add Governance CLI framework, output schemas, redaction, and exit-code contract

  **What to do**: Add shared governance framework modules such as `triple_hybrid_rag/governance/` with `GovernanceFinding`, `GovernanceReport`, severity/status enums, redaction helpers, stable JSON renderer, human renderer, and exit-code mapper. Extend `src/triple_hybrid_rag/cli.py` to register read-only governance commands without duplicating business logic. Add common flags: `--json`, `--tenant`, `--collection`, `--strict`, `--fail-on warning|error`, and command-specific `--output` only where relevant. Define exact exit codes: `0` pass, `1` governance findings at/above threshold, `2` invalid CLI usage/config, `3` dependency/infrastructure unavailable, `4` unexpected internal error. JSON output schema includes `command`, `status`, `tenant`, `collection`, `summary`, `findings`, `dependencies`, and `metadata`; each finding includes `id`, `severity`, `code`, `message`, `resource_type`, `resource_id`, and optional redacted `location`.
  **Must NOT do**: Do not implement command-specific checks yet; do not add mutation commands; do not write audit/job/schema state; do not expose secrets, credentials, raw absolute paths, raw prompts, or sensitive document text.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: CLI architecture, stable contracts, exit-code semantics, redaction.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI.

  **Parallelization**: Can Parallel: NO | Wave 13 | Blocks: T63-T68 | Blocked By: T3, T24

  **References**:
  - Feature source: `docs/research/open-source-rag-inspiration.md:510` - Governance CLI backlog.
  - Existing CLI parser: `src/triple_hybrid_rag/cli.py:43` - add subcommands to current parser.
  - Existing CLI tests: `tests/test_multi_tenancy.py:224` - parser argument testing pattern.
  - Redaction patterns: `src/triple_hybrid_rag/observability.py` - reuse redaction semantics.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_governance_cli_contract.py -v` passes.
  - [ ] All seven v1 commands parse: `doctor`, `lint`, `graph-check`, `provenance-check`, `eval-gates`, `export-wiki`, `stale-claims`.
  - [ ] JSON output validates exact schema and stable key ordering.
  - [ ] Exit-code mapper returns exact codes for pass/finding/config/dependency/unexpected cases.
  - [ ] Redaction tests prove secrets and absolute paths are absent from human and JSON output.

  **QA Scenarios**:
  ```
  Scenario: Governance CLI command contract parses all commands
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_contract.py::test_all_governance_commands_parse_common_flags -v`.
    Expected: Test exits 0; all seven commands parse with `--json`, `--tenant`, `--collection`, `--strict`, and `--fail-on` where applicable.
    Evidence: .sisyphus/evidence/task-62-governance-parse.txt

  Scenario: Governance JSON output is stable and redacted
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_contract.py::test_json_schema_and_redaction_are_stable -v`.
    Expected: Test exits 0; schema keys match contract and sensitive fixture values are redacted.
    Evidence: .sisyphus/evidence/task-62-governance-json-redaction.txt
  ```

  **Commit**: YES | Message: `feat(cli): add governance command framework` | Files: governance framework, CLI parser, redaction/output tests

- [x] 63. Implement `thr doctor` and governance `thr lint`

  **What to do**: Implement `thr doctor` and `thr lint` as read-only governance checks. `thr doctor` reports environment/config/backend readiness: config load, required optional feature flags, package/dependency importability, DB connectivity when not `--no-db`, provider posture from safe readiness summaries, capability registry consistency, and tenant policy visibility when `--tenant` is supplied. `thr lint` is governance/data-contract lint, not source-code lint: validate config shape, tenant/collection policy consistency, capability metadata, docs/config consistency, API/output schema assumptions, and planned feature gate posture. Both commands emit human and JSON output using T62 framework and return deterministic exit codes.
  **Must NOT do**: Do not run `ruff`/formatters; do not create tables, run migrations, generate certs, write config, connect to live providers by default, or mutate provider/config/tenant state.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: config/capability/provider checks and CLI integration.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-cutting checks.

  **Parallelization**: Can Parallel: YES | Wave 13 | Blocks: T67-T68 | Blocked By: T62, T3, T5, T17

  **References**:
  - Config: `src/triple_hybrid_rag/config.py` - settings load/validation source.
  - Capability registry: `src/triple_hybrid_rag/capabilities.py` - gate/capability consistency.
  - Provider readiness tasks: T5-T12 - safe provider posture.
  - Deployment docs: `docs/DEPLOYMENT_PROFILES.md` - config/dependency expectations.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_governance_cli_doctor_lint.py -v` passes.
  - [ ] `thr doctor --json --no-db` reports config/dependency checks without requiring infrastructure.
  - [ ] `thr doctor --json` returns exit `3` when DB is required and unavailable, not an uncaught exception.
  - [ ] `thr lint --json --strict` reports governance warnings/errors deterministically and never invokes ruff/formatters.
  - [ ] No command writes config, schema, audit, job, provider, tenant, or corpus state.

  **QA Scenarios**:
  ```
  Scenario: Doctor runs offline without DB
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_doctor_lint.py::test_doctor_no_db_reports_config_without_infrastructure -v`.
    Expected: Test exits 0; command returns structured report and no DB dependency failure.
    Evidence: .sisyphus/evidence/task-63-doctor-no-db.txt

  Scenario: Governance lint is not source-code lint
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_doctor_lint.py::test_lint_does_not_run_ruff_or_mutate_files -v`.
    Expected: Test exits 0; lint checks governance contracts only and writes no files.
    Evidence: .sisyphus/evidence/task-63-governance-lint.txt
  ```

  **Commit**: YES | Message: `feat(cli): add doctor and governance lint` | Files: governance checks, CLI dispatch, tests

- [x] 64. Implement `thr graph-check` and `thr provenance-check`

  **What to do**: Implement DB-backed read-only checks for graph and provenance integrity. `thr graph-check` reads domain graph and code graph stores to report orphaned nodes/edges, cross-tenant inconsistencies, missing provenance, invalid relation refs, invalid/rejected/superseded relation exposure, over-budget graph paths/depth, low-confidence/non-authoritative edges, and code graph namespace issues. `thr provenance-check` verifies document receipts, page/chunk artifacts, evidence links, candidate facts, claims, answer citations, query traces, and review/export references: missing source IDs, invalid offsets, broken references, stale checksums, missing claim links, citation/evidence mismatch, and inaccessible tenant resources. DB-backed checks run in read-only tenant-scoped transactions and set session tenant context before RLS-protected reads.
  **Must NOT do**: Do not delete orphaned rows, backfill graph/provenance, rebuild graph, promote facts, mark claims stale, or write audit/job rows.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph/provenance consistency checks, tenant/RLS, no-mutation DB access.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - CLI/backend only.

  **Parallelization**: Can Parallel: YES | Wave 13 | Blocks: T67-T68 | Blocked By: T62, T13, T31, T38-T43, T57-T58

  **References**:
  - Domain graph schema: `database/schema.sql:151`, `:179`, `:207`.
  - Evidence/provenance schema: `database/schema.sql:531`, `:561`, `:631`.
  - Claim provenance tasks: T41-T43.
  - Code graph tasks: T57-T58.
  - Tenant RLS tests: `tests/test_tenant_isolation.py:278` - preserve tenant isolation model.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_governance_cli_graph_provenance.py -v` passes.
  - [ ] Mixed-tenant fixtures prove tenant A cannot see tenant B graph/provenance findings.
  - [ ] No-mutation tests snapshot row counts before/after commands and assert unchanged.
  - [ ] Dependency-unavailable path returns exit `3` with redacted structured error.
  - [ ] Findings use stable IDs/codes and deterministic order.

  **QA Scenarios**:
  ```
  Scenario: Graph check reports orphaned edge without mutation
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_graph_provenance.py::test_graph_check_reports_orphan_without_deleting -v`.
    Expected: Test exits 0; finding is emitted and row counts are unchanged.
    Evidence: .sisyphus/evidence/task-64-graph-check-no-mutation.txt

  Scenario: Provenance check catches broken citation evidence
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_graph_provenance.py::test_provenance_check_reports_broken_citation_link -v`.
    Expected: Test exits 0; broken citation/evidence reference appears as deterministic finding.
    Evidence: .sisyphus/evidence/task-64-provenance-check.txt
  ```

  **Commit**: YES | Message: `feat(cli): add graph and provenance checks` | Files: governance graph/provenance checks, CLI dispatch, tests

- [x] 65. Implement `thr eval-gates` and `thr stale-claims`

  **What to do**: Implement `thr eval-gates` and `thr stale-claims` as read-only checks. `eval-gates` reads stored/deterministic evaluation artifacts, capability registry gate requirements, and persisted eval status; reports pass/fail/unknown gates and does not run live LLM/API evals by default. If local deterministic eval suite is supported, it must run with `no_network=True` only. `stale-claims` reads claims, candidate facts, evidence links, source chunks, `invalidated_at`, `deleted_at`, promoted relation links, review statuses, and source checksums to report stale/suspect claims without updating statuses. Include filters by tenant, collection, status, age, and severity.
  **Must NOT do**: Do not enable/disable capabilities, run live API evals by default, mark claims stale, update Review Queue, delete claims, or mutate eval/review state.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: eval/capability semantics and claim freshness logic.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-feature checks.

  **Parallelization**: Can Parallel: YES | Wave 13 | Blocks: T67-T68 | Blocked By: T17, T38-T43, T62

  **References**:
  - Capability registry: `src/triple_hybrid_rag/capabilities.py:672` - gate status helper.
  - Evaluation harness: `src/triple_hybrid_rag/evaluation/harness.py` - deterministic eval suite.
  - Claim provenance tasks: T41-T43 - claim freshness fields.
  - Review Queue tasks: T38-T40 - review statuses.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_governance_cli_eval_claims.py -v` passes.
  - [ ] Unknown eval gates emit findings, not crashes.
  - [ ] `eval-gates` default path performs no live network/model calls.
  - [ ] `stale-claims` reports stale/suspect claims with deterministic IDs and does not update claim/review rows.
  - [ ] Tenant isolation and no-mutation tests pass.

  **QA Scenarios**:
  ```
  Scenario: Eval gates reports unknown gates without running live evals
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_eval_claims.py::test_eval_gates_unknown_without_network -v`.
    Expected: Test exits 0; unknown gate finding appears and no model/network call is made.
    Evidence: .sisyphus/evidence/task-65-eval-gates.txt

  Scenario: Stale claims check is read-only
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_eval_claims.py::test_stale_claims_reports_without_status_update -v`.
    Expected: Test exits 0; stale claim finding appears and claim/review row counts/statuses are unchanged.
    Evidence: .sisyphus/evidence/task-65-stale-claims.txt
  ```

  **Commit**: YES | Message: `feat(cli): add eval gates and stale claims checks` | Files: governance eval/claim checks, CLI dispatch, tests

- [x] 66. Implement `thr export-wiki` as Feature D export wrapper

  **What to do**: Implement `thr export-wiki` as a wrapper around Feature D exporter service/CLI, not a parallel exporter. Default behavior writes deterministic bundle content/manifest to stdout or reports a dry-run summary; explicit `--output PATH` may write export artifacts to that path. Support `--tenant`, `--collection`, `--format markdown,json,zip`, `--json`, `--strict`, and `--fail-on`. If Feature D dependencies are unavailable, return exit `3`; if configuration is unsupported/missing, return exit `2`. Do not overwrite existing output paths unless a future-approved explicit overwrite flag exists; for v1, fail safely when output exists.
  **Must NOT do**: Do not implement separate export logic; do not publish remotely, push to git, sync to Obsidian, overwrite files, mutate DB state beyond Feature D's explicit export job behavior, or bypass export redaction/caps.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: CLI wrapper, export integration, file-output safety.
  - Skills: `[]`.
  - Omitted: `deep` - Core export service already exists in T44-T47.

  **Parallelization**: Can Parallel: YES | Wave 13 | Blocks: T67-T68 | Blocked By: T44-T47, T62

  **References**:
  - Export service tasks: T44-T47 - must be the only export implementation.
  - CLI parser: `src/triple_hybrid_rag/cli.py:43` - add subcommand.
  - Export security tests: T47 - reuse redaction/cap behavior.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_governance_cli_export_wiki.py -v` passes.
  - [ ] Running `thr export-wiki --tenant tenant_alpha --json` creates no files by default and emits deterministic JSON/stdout.
  - [ ] Running with `--output <empty-dir>` writes only authorized deterministic artifacts and refuses existing target paths.
  - [ ] CLI/API export equivalence from Feature D remains true.
  - [ ] Redaction/tenant/cap rules are inherited from export service.

  **QA Scenarios**:
  ```
  Scenario: Export wiki default creates no files
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_export_wiki.py::test_export_wiki_stdout_default_creates_no_files -v`.
    Expected: Test exits 0; stdout has manifest/report and temp output directory remains empty.
    Evidence: .sisyphus/evidence/task-66-export-wiki-stdout.txt

  Scenario: Export wiki refuses existing output path
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_export_wiki.py::test_export_wiki_refuses_existing_output_without_overwrite -v`.
    Expected: Test exits 0; command returns config/usage failure and overwrites nothing.
    Evidence: .sisyphus/evidence/task-66-export-wiki-output-safety.txt
  ```

  **Commit**: YES | Message: `feat(cli): add export wiki wrapper` | Files: CLI export wrapper, tests, docs snippets

- [x] 67. Document Governance CLI command contracts and operator workflows

  **What to do**: Document all Governance CLI commands, common flags, JSON schemas, human output, exit codes, tenant behavior, offline/DB requirements, no-mutation guarantees, redaction, examples, and explicit deferrals. Clarify `thr lint` is governance/data-contract lint and does not replace `ruff`. Clarify `thr export-wiki` is the controlled export exception that writes only with explicit `--output`; otherwise governance commands default to stdout/read-only. Add examples for agent use and CI use.
  **Must NOT do**: Do not document mutation commands (`gc`, repair, reindex, push, sync, auto-fix`) as available; do not imply governance commands fix issues.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: technical CLI contract docs and examples.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - Docs only.

  **Parallelization**: Can Parallel: YES | Wave 13 | Blocks: T68 | Blocked By: T62-T66

  **References**:
  - CLI docs location: `README.md`, `docs/api-reference.md`, `docs/DEPLOYMENT_PROFILES.md`, `dashboard/README.md` as applicable.
  - Feature source: `docs/research/open-source-rag-inspiration.md:510` - command list.
  - AGENTS commands: use `uv`, not pip.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` passes after adding Governance CLI docs checks.
  - [ ] Docs include exact command list, flags, exit codes, JSON schema summary, examples, no-mutation scope, redaction guarantees, and deferrals.
  - [ ] Docs explicitly state default checks require no live external API keys.
  - [ ] Docs examples are executable or covered by tests.

  **QA Scenarios**:
  ```
  Scenario: Governance CLI docs include exit-code contract
    Tool: Bash
    Steps: Run `uv run pytest tests/test_docs_consistency.py::test_governance_cli_docs_include_exit_codes -v`.
    Expected: Test exits 0; docs list exact exit code table 0-4.
    Evidence: .sisyphus/evidence/task-67-governance-docs-exit-codes.txt

  Scenario: Governance CLI docs exclude mutation commands
    Tool: Bash
    Steps: Run docs consistency test asserting mutation commands are deferred/not available.
    Expected: Test exits 0; docs do not advertise `gc`, repair, reindex, push, sync, or auto-fix as v1 commands.
    Evidence: .sisyphus/evidence/task-67-governance-docs-deferrals.txt
  ```

  **Commit**: YES | Message: `docs(cli): document governance commands` | Files: docs, README updates, docs consistency tests

- [x] 68. Add Governance CLI regression, tenant isolation, and no-mutation suite

  **What to do**: Add comprehensive governance CLI tests covering parser contracts, human/JSON output, exit code thresholds, redaction, dependency unavailable, unexpected exception mapping, tenant isolation, no-mutation behavior, and happy/failure paths for all seven commands. DB-backed tests use fakes/mocks or controlled fixtures; before/after snapshots assert no mutating SQL verbs or row-count/status changes. Ensure no default command requires external OpenAI/Jina/API credentials or production `.env`.
  **Must NOT do**: Do not rely on manual CLI inspection; do not require production DB; do not hide mutation in helper services; do not skip no-mutation tests for DB-backed commands.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-command regression/security/test harness.
  - Skills: `[]`.
  - Omitted: `quick` - Broad test suite.

  **Parallelization**: Can Parallel: NO | Wave 13 | Blocks: final verification | Blocked By: T62-T67

  **References**:
  - Existing CLI tests: `tests/test_multi_tenancy.py:224` - parser test style.
  - Tenant isolation tests: `tests/test_tenant_isolation.py:278` - RLS/no cross-tenant expectations.
  - Governance tasks T62-T67 - all commands covered.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_governance_cli_contract.py tests/test_governance_cli_doctor_lint.py tests/test_governance_cli_graph_provenance.py tests/test_governance_cli_eval_claims.py tests/test_governance_cli_export_wiki.py tests/test_governance_cli_no_mutation.py -v` passes.
  - [ ] `uv run ruff check src/ tests/` passes for touched files.
  - [ ] All commands have pass/finding/config/dependency/unexpected exception exit-code tests.
  - [ ] Tenant fixtures `tenant_alpha` and `tenant_beta` prove DB-backed commands do not leak cross-tenant findings.
  - [ ] No-mutation tests prove row counts/statuses unchanged and no mutating SQL verbs are issued by governance commands.

  **QA Scenarios**:
  ```
  Scenario: Governance CLI full regression suite
    Tool: Bash
    Steps: Run all governance CLI pytest suites listed in acceptance criteria.
    Expected: Tests exit 0; parser, output, exit codes, redaction, tenant isolation, no-mutation, and command-specific behavior all pass.
    Evidence: .sisyphus/evidence/task-68-governance-cli-regression.txt

  Scenario: Governance DB-backed commands issue no mutations
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_no_mutation.py -v`.
    Expected: Tests exit 0; no INSERT/UPDATE/DELETE/DDL/audit/job writes occur and fixture row counts/statuses are unchanged.
    Evidence: .sisyphus/evidence/task-68-governance-no-mutation.txt
  ```

  **Commit**: YES | Message: `test(cli): add governance command regression coverage` | Files: governance tests, fixtures, no-mutation harness

### Feature H v1 Chain Semantics
- **Authoritative storage**: `rag_claim_chains` is the authoritative chain table for Feature H unless Task 41 already created a `rag_claim_links` table with all required directed typed-link/audit constraints; if so, rename/extend that table only if the final schema still exposes a chain-specific repository and contract. Feature C scalar fields such as `supersedes_claim_id` and `contradicts_claim_id` are derived compatibility/read-model fields only after Task 69 and must not be active write-path sources of truth.
- **Separate statuses**: Claim review status and claim lifecycle status are separate. `review_status` records workflow decision state from Review Queue. `lifecycle_status` is derived from chain/audit state and uses exactly `active`, `disputed`, `superseded`, `invalidated`, and `deleted`. Feature H must not overload candidate fact status or review status.
- **Directionality**: `supersedes` is directed from newer/current claim to older target claim and sets the target lifecycle to `superseded`. `contradicts` is symmetric in meaning but stored as one directed row; it marks both linked claims as `disputed` unless either already has higher-precedence lifecycle status. `invalidates` is directed from an invalidating claim to the invalidated target claim when an invalidating claim exists; administrative invalidation without a source claim writes audit/status only and does not create a self-link.
- **Status precedence**: Effective lifecycle status is deterministic: `deleted` > `invalidated` > `superseded` > `disputed` > `active`. `deleted` is a tombstone/retention state owned by existing delete/retention flows, not set by Feature H tasks. `contradicts` never implies a claim is false or non-authoritative; only `superseded` and `invalidated` reduce authority in export/governance by default.
- **Invalid links**: Reject self-links, cross-tenant links, missing target claims, soft-deleted source claims, active supersession cycles, more than one active `supersedes` link to the same older target, and duplicate active `contradicts` links for the same unordered claim pair. Missing source claim is allowed only for administrative invalidation audit/status without a chain row.
- **Idempotency**: `source_event_id` replay with the same canonical payload is a no-op; replay with different source/target/type/status payload fails with a conflict error and rolls back.
- **Traversal caps**: API/dashboard/export chain traversal defaults to depth 2, max depth 3, max 50 chain links per response/export page, deterministic ordering by lifecycle precedence, `created_at DESC`, then stable chain/link ID. Larger graph exploration requires explicit pagination/cursor; no unbounded DAG traversal.
- **Tenant enforcement**: DB-level tenant-safe composite constraints/FKs and RLS must enforce same-tenant source/target linkage in addition to service-layer checks.

- [x] 69. Add contradiction/supersession chain contract, schema, and state semantics

  **What to do**: Extend Feature C claim provenance with the explicit Feature H v1 Chain Semantics above. Define accepted link types exactly as `supersedes`, `contradicts`, and `invalidates`; define lifecycle statuses exactly as `active`, `disputed`, `superseded`, `invalidated`, and `deleted`; define chain source types exactly as `review_action`, `promotion_conflict`, `manual_import_metadata`, and `invalidation_event`. Implement authoritative durable storage as `rag_claim_chains` unless Task 41's `rag_claim_links` already satisfies every directed typed-link/audit requirement; if reusing `rag_claim_links`, document it as the authoritative chain table and expose a chain-specific repository. Required fields for chain rows: `tenant_id`, `chain_id`, `source_claim_id`, `target_claim_id`, `link_type`, `status_effect`, `source_type`, `source_event_id`, `reviewer_subject_id` nullable, `confidence` nullable with 0-1 range, `metadata`, `created_at`, `updated_at`, and deterministic `canonical_payload_hash`. Administrative invalidation without a source claim writes audit/status only and does not create a chain row. Add DB enum/check constraints, composite tenant FKs/RLS, self-link rejection, supersession-cycle rejection, duplicate unordered-contradiction prevention, active-superseder uniqueness, traversal indexes, and status filtering. Update contracts/types so chain links serialize through canonical `/v1` schemas and deterministic export JSON. Treat Feature C scalar `supersedes_claim_id`/`contradicts_claim_id` fields as derived compatibility fields only.
  **Must NOT do**: Do not implement semantic contradiction inference, claim clustering, ontology reasoning, confidence calibration, ranking changes, answer-generation changes, cross-tenant links, destructive deletion of superseded claims, or global truth verdicts. Do not store required chain fields only in untyped metadata.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: schema/contract/state-machine semantics across claims, review, export, and governance.
  - Skills: `[]`.
  - Omitted: `visual-engineering` - No UI implementation in this task.

  **Parallelization**: Can Parallel: NO | Wave 14 | Blocks: T70-T72 | Blocked By: T4, T38-T43

  **References**:
  - Claim provenance tasks: T41-T43 - `Claim`, `rag_claims`, and claim links are the foundation to extend.
  - Existing memory conflict primitive: `src/triple_hybrid_rag/memory.py:39` and `src/triple_hybrid_rag/memory.py:181` - record-level conflict marking and metadata pattern.
  - Existing graph promotion states: `src/triple_hybrid_rag/graph/fact_promotion.py:17` - candidate fact status vocabulary.
  - Existing schema tables: `database/schema.sql:241` and `database/schema.sql:561` - temporal memory and candidate facts.
  - Inspiration source: `docs/research/open-source-rag-inspiration.md:526` - contradiction/supersession chain motivation.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_chains_contract.py -v` passes.
  - [ ] `uv run pytest tests/test_database_migrations.py::test_claim_chain_schema_exists -v` passes or equivalent migration/schema test passes.
  - [ ] Schema rejects cross-tenant links, self-links, active supersession cycles, duplicate active unordered contradiction links, duplicate active tenant/source/target/type/source-event links, invalid enums, and out-of-range confidence.
  - [ ] Contract serialization round-trips `supersedes`, `contradicts`, and `invalidates` links with deterministic JSON field order.
  - [ ] Effective lifecycle status derivation follows precedence `deleted > invalidated > superseded > disputed > active`.
  - [ ] Replaying the same `source_event_id` with a different canonical payload fails safely and leaves chain rows unchanged.
  - [ ] Feature C scalar supersedes/contradicts fields are either absent from write paths or derived from authoritative chain rows in tests.
  - [ ] Existing claim/evidence/citation tests from T41-T43 still pass.

  **QA Scenarios**:
  ```
  Scenario: Claim chain contract round-trips all v1 link types
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chains_contract.py::test_claim_chain_link_types_round_trip -v`.
    Expected: Test exits 0; `supersedes`, `contradicts`, and `invalidates` serialize/deserialize with tenant/source/target/status/source metadata intact.
    Evidence: .sisyphus/evidence/task-69-claim-chain-contract.txt

  Scenario: Cross-tenant chain link is rejected
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chains_contract.py::test_claim_chain_rejects_cross_tenant_link -v`.
    Expected: Test exits 0; repository/schema rejects linking claims from different tenants and leaves both claims unchanged.
    Evidence: .sisyphus/evidence/task-69-claim-chain-cross-tenant.txt

  Scenario: Supersession cycle and idempotency mismatch are rejected
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chains_contract.py::test_claim_chain_rejects_self_link tests/test_claim_chains_contract.py::test_claim_chain_rejects_supersession_cycle tests/test_claim_chains_contract.py::test_chain_status_precedence_is_deterministic tests/test_claim_chains_contract.py::test_idempotency_replay_with_different_payload_fails -v`.
    Expected: Tests exit 0; self-link, cyclic supersession, bad status precedence, and mismatched replay all fail without mutating existing chain rows.
    Evidence: .sisyphus/evidence/task-69-chain-edge-cases.txt
  ```

  **Commit**: YES | Message: `feat(provenance): add claim chain contract` | Files: claim contracts, schema/migrations, repository tests

- [x] 70. Integrate chain updates with review, promotion, invalidation, and audit flows

  **What to do**: Wire the Task 69 chain contract into Review Queue and graph promotion flows. Review actions may create explicit `supersedes`, `contradicts`, or `invalidates` links only when the request supplies source/target claim IDs, link type, reason, and authorized reviewer identity from auth/session context. Promotion conflict handling must convert deterministic candidate-fact conflicts into one unordered-pair `contradicts` link only when both candidate facts map to claims and the conflict is already detected by existing policy. Supersede actions mark the older target claim lifecycle as `superseded` and create a `supersedes` link from newer/current source claim to older target claim. Invalidation with an invalidating source claim marks the target claim lifecycle as `invalidated` and creates `invalidates` link tied to the invalidation event; invalidation without a source claim updates lifecycle/audit only. All updates must be atomic, append audit events in the same transaction, preserve previous claims, and be idempotent by source event ID plus canonical payload hash.
  **Must NOT do**: Do not auto-infer contradictions from text similarity or embeddings. Do not let client-supplied `reviewed_by` override authenticated reviewer identity. Do not promote, delete, hide, or rewrite claim text as a side effect of linking. Do not allow batch moderation in v1.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: atomic workflow/state transition integration across review and graph promotion.
  - Skills: `[]`.
  - Omitted: `quick` - Cross-feature transactional behavior.

  **Parallelization**: Can Parallel: NO | Wave 14 | Blocks: T71-T72 | Blocked By: T38-T43, T69

  **References**:
  - Review Queue tasks: T38-T40 - state transitions, reviewer policy, and audit events.
  - Graph promotion conflict path: `src/triple_hybrid_rag/graph/fact_promotion.py:323` - existing conflict detection point.
  - Graph invalidation path: `src/triple_hybrid_rag/graph/fact_promotion.py:362` - existing promoted fact invalidation point.
  - Memory conflict behavior: `tests/contracts/test_memory_store_contract.py:98` - conflict visibility test pattern.
  - Graph promotion tests: `tests/test_graph_fact_promotion.py:129` - conflict/invalidation regression pattern.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_chain_workflows.py -v` passes.
  - [ ] Review supersede action atomically creates one `supersedes` link, updates old claim status, writes audit event, and is idempotent when replayed with the same source event ID.
  - [ ] Review-created `contradicts` and `invalidates` actions follow the same auth, atomicity, audit, idempotency, and rollback rules as `supersedes`.
  - [ ] Conflict-detected promotion path creates a `contradicts` link only when both claims exist and tenant matches; otherwise it records a non-fatal audit warning.
  - [ ] Invalidation flow creates `invalidates` links for linked claims without deleting claims/candidate facts.
  - [ ] Audit insert failure rolls back claim status and chain row changes.
  - [ ] Concurrent duplicate chain actions converge to one chain row or one deterministic conflict error, never duplicate active links.
  - [ ] Missing source/target claims and idempotent replay with mismatched payload fail safely and leave claim/link/audit rows unchanged.
  - [ ] Unauthorized reviewer/session attempts fail and leave claim/link/audit rows unchanged.

  **QA Scenarios**:
  ```
  Scenario: Review supersede action is atomic and idempotent
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chain_workflows.py::test_review_supersede_creates_one_audited_link -v`.
    Expected: Test exits 0; replaying the same action leaves one link, one status update, and deterministic audit metadata.
    Evidence: .sisyphus/evidence/task-70-review-supersede.txt

  Scenario: Promotion conflict creates explicit contradiction link only for same-tenant claims
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chain_workflows.py::test_promotion_conflict_creates_same_tenant_contradiction_link -v`.
    Expected: Test exits 0; same-tenant linked claims get a `contradicts` link, cross-tenant or missing-claim cases do not mutate chains.
    Evidence: .sisyphus/evidence/task-70-promotion-contradiction.txt

  Scenario: Chain workflow rollback protects audit consistency
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chain_workflows.py::test_chain_action_rolls_back_when_audit_insert_fails tests/test_claim_chain_workflows.py::test_concurrent_duplicate_chain_action_creates_one_row -v`.
    Expected: Tests exit 0; audit failure leaves no partial status/link update and concurrent duplicates do not create duplicate active links.
    Evidence: .sisyphus/evidence/task-70-chain-atomicity.txt
  ```

  **Commit**: YES | Message: `feat(review): integrate claim chain workflows` | Files: review service, graph promotion integration, audit tests

- [x] 71. Expose read-only contradiction/supersession chains through `/v1` APIs and dashboard surfaces

  **What to do**: Add read-only chain fields and endpoints to canonical `/v1` surfaces. Claim detail, review candidate detail, graph neighborhood, RAG Studio claim inspector, Source Browser claim inspector, and graph overlay responses must include chain summaries with `incoming`, `outgoing`, `lifecycle_status`, `current_claim_id`, `superseded_by`, `disputed_by`, `invalidated_by`, `depth`, `has_more`, `next_cursor`, and audit/source metadata. Response examples must cover no-link, single-link, multi-link, and capped traversal cases. Dashboard UI must reuse Feature E inspectors/graph overlays: show badges for active/disputed/superseded/invalidated, link to related claims, distinguish explicit reviewed links from system-detected promotion conflicts, and render all claim/source text escaped. Provide empty arrays/nulls when chains are absent; deterministic ordering follows the Chain Semantics caps; no raw JSON may be the primary display.
  **Must NOT do**: Do not add graph editing, inline moderation, batch actions, destructive controls, Markdown/HTML unsafe rendering, or client-only authoritative chain state. Do not expose cross-tenant claim IDs or hidden evidence spans.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: backend API payloads plus dashboard inspector/overlay presentation.
  - Skills: `[]`.
  - Omitted: `writing` - Docs deferred to T72.

  **Parallelization**: Can Parallel: NO | Wave 14 | Blocks: T72 | Blocked By: T19, T22, T24, T48-T53, T69-T70

  **References**:
  - Canonical API task: T19 - `/v1` contract completion.
  - Claim API/display tasks: T42-T43 - claim link surfaces.
  - Dashboard inspector tasks: T49-T51 - Source Browser, Claim/Evidence inspector, graph status/supersession overlays.
  - Current RAG Studio surface: `dashboard/frontend/src/components/RagStudio.tsx:108` - workbench target.
  - Current graph UI export/overlay context: `dashboard/frontend/src/components/GraphViewer.tsx` - graph surface target.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_chain_api.py -v` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes after generated/updated types.
  - [ ] Playwright real-backend chain inspector test passes without route mocks.
  - [ ] Claim/review/graph API responses include exact expected JSON fixtures for no-link, single-link, multi-link, and capped traversal cases.
  - [ ] `incoming` and `outgoing` chains are ordered deterministically by lifecycle precedence, `created_at DESC`, then stable chain ID.
  - [ ] API enforces default depth 2, max depth 3, max 50 links, cursor pagination, cross-tenant 404/redaction behavior, and no hidden evidence span leakage through summaries.
  - [ ] Dashboard shows active/disputed/superseded/invalidated badges and related links with escaped text and no primary raw JSON panel.

  **QA Scenarios**:
  ```
  Scenario: Claim detail API returns chain summary
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chain_api.py::test_claim_detail_returns_empty_chain_summary tests/test_claim_chain_api.py::test_claim_detail_returns_single_chain_summary tests/test_claim_chain_api.py::test_claim_detail_returns_multi_chain_summary_in_deterministic_order tests/test_claim_chain_api.py::test_claim_detail_caps_chain_traversal_with_cursor -v`.
    Expected: Tests exit 0; responses match exact JSON fixtures for no-link, single-link, multi-link, and capped traversal cases with no cross-tenant links.
    Evidence: .sisyphus/evidence/task-71-chain-api.txt

  Scenario: Dashboard displays superseded and disputed claim badges
    Tool: Playwright
    Steps: Seed fixture claims `claim-current`, `claim-old`, and `claim-disputed` with one `supersedes` and one `contradicts` link; open `[data-testid="claim-evidence-inspector"]`; click `[data-testid="claim-row-claim-old"]`; capture screenshot.
    Expected: `[data-testid="claim-status-superseded"]`, `[data-testid="claim-status-disputed"]`, and related claim links are visible; raw JSON is not the primary view; injected HTML in claim text is escaped.
    Evidence: .sisyphus/evidence/task-71-chain-dashboard.png
  ```

  **Commit**: YES | Message: `feat(api): expose claim chain status` | Files: `/v1` APIs, generated types, dashboard inspectors, tests

- [x] 72. Add chain-aware export, governance, docs, and full regression coverage

  **What to do**: Update deterministic wiki/export, Governance CLI, API docs, and regression suites for chain semantics. Wiki/export claim pages must include chain status and related claim links, mark superseded/invalidated claims as non-authoritative, mark claims linked by `contradicts` as `disputed/review-required` unless separately invalidated, and keep all chain-linked claims visible/auditable rather than hiding them. `thr stale-claims` must include chain-aware findings with stable IDs in both human and JSON output and no mutation. Docs must define link types, lifecycle statuses, review statuses, source types, tenant scope, status precedence, traversal caps, explicit exclusions, API fields, dashboard behavior, export rendering, and CLI examples. Add regression tests covering migration/schema, repository, workflows, APIs, dashboard, export determinism, governance no-mutation, tenant isolation, and existing citation/evidence compatibility.
  **Must NOT do**: Do not make export nondeterministic, hide superseded claims without metadata, mutate statuses from `thr stale-claims`, add repair/auto-fix commands, run live LLM/API evals, or present disputed/contradicted claims as globally false.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-feature regression/docs/export/governance integration.
  - Skills: `[]`.
  - Omitted: `quick` - Broad verification surface.

  **Parallelization**: Can Parallel: NO | Wave 14 | Blocks: final verification | Blocked By: T44-T47, T62-T68, T69-T71

  **References**:
  - Export tasks: T44-T47 - deterministic export service/API/docs.
  - Governance CLI tasks: T62-T68 - `thr stale-claims`, JSON output, no-mutation tests.
  - Docs consistency tests: `tests/test_docs_consistency.py` - documentation guard pattern.
  - Citation stale-span behavior: `src/triple_hybrid_rag/citations.py:338` and `tests/test_citation_verifier.py:155` - stale evidence analogue that must remain distinct from claim-chain staleness.
  - Feature source: `docs/research/open-source-rag-inspiration.md:526` - H scope.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_claim_chains_contract.py tests/test_claim_chain_workflows.py tests/test_claim_chain_api.py tests/test_claim_chain_export_governance.py -v` passes.
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` passes after adding chain docs checks.
  - [ ] `uv run pytest tests/test_governance_cli_eval_claims.py::test_stale_claims_reports_chain_status_without_mutation -v` passes.
  - [ ] Exporting the same fixture twice yields identical chain metadata/content hashes with timestamps and ordering controlled.
  - [ ] Docs explicitly distinguish `disputed`, `invalidated`, `superseded`, `stale_span`, `review_status`, candidate fact status, and claim `lifecycle_status`.
  - [ ] CLI human and JSON examples contain stable finding IDs, link type, lifecycle status, source event ID, and recommended non-mutating next action.
  - [ ] Existing evidence/citation verifier behavior still distinguishes `stale_span` from claim supersession/dispute/invalidation.
  - [ ] Tenant isolation/no-mutation tests prove chain export/governance/API cannot leak or mutate cross-tenant rows.

  **QA Scenarios**:
  ```
  Scenario: Deterministic export marks superseded claims non-authoritative and disputed claims disputed
    Tool: Bash
    Steps: Run `uv run pytest tests/test_claim_chain_export_governance.py::test_export_marks_superseded_non_authoritative_and_disputed_not_false_deterministically -v`.
    Expected: Test exits 0; repeated exports have identical files/hashes, superseded claims are non-authoritative, disputed claims are marked disputed/review-required, and no claims are hidden.
    Evidence: .sisyphus/evidence/task-72-chain-export.txt

  Scenario: Stale claims CLI reports chain status without mutation
    Tool: Bash
    Steps: Run `uv run pytest tests/test_governance_cli_eval_claims.py::test_stale_claims_reports_chain_status_without_mutation -v`.
    Expected: Test exits 0; JSON output contains stable chain-aware findings and before/after DB snapshots match.
    Evidence: .sisyphus/evidence/task-72-chain-governance.txt
  ```

  **Commit**: YES | Message: `test(provenance): cover claim chain governance` | Files: export/governance/docs/tests for claim chains

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [x] F1. Plan Compliance Audit — oracle
- [x] F2. Code Quality Review — unspecified-high
- [x] F3. Real Manual QA — unspecified-high (+ playwright)
- [x] F4. Scope Fidelity Check — deep

## Commit Strategy
- Prefer one commit per task or tightly coupled small group.
- Do not commit ingested `storage/documents/*`, `venv/*`, screenshots, pycache, or local evidence unless explicitly requested; evidence belongs under `.sisyphus/evidence/` if committed by project convention.
- Commit messages use concise conventional style: `fix(providers): ...`, `feat(api): ...`, `test(web): ...`, `docs(api): ...`.
- Obsidian commits use concise conventional style: `feat(obsidian): ...`, `feat(api): ...`, `feat(frontend): ...`, `test(obsidian): ...`.
- MCP commits use concise conventional style: `feat(mcp): ...`, `test(mcp): ...`, `docs(mcp): ...`.
- Review Queue commits use concise conventional style: `feat(review): ...`, `feat(frontend): ...`, `test(review): ...`, `docs(review): ...`.
- Claim provenance commits use concise conventional style: `feat(provenance): ...`, `test(provenance): ...`, `docs(provenance): ...`.
- Wiki export commits use concise conventional style: `feat(export): ...`, `test(export): ...`, `docs(export): ...`.
- Dashboard UX commits use concise conventional style: `feat(frontend): ...`, `test(frontend): ...`, `docs(frontend): ...`.
- Code-aware ingestion commits use concise conventional style: `feat(code): ...`, `feat(export): ...`, `test(code): ...`, `docs(code): ...`.
- Governance CLI commits use concise conventional style: `feat(cli): ...`, `test(cli): ...`, `docs(cli): ...`.
- Contradiction/Supersession commits use concise conventional style: `feat(provenance): ...`, `feat(review): ...`, `feat(api): ...`, `test(provenance): ...`, `docs(provenance): ...`.
- Never push unless user explicitly requests.

## Success Criteria
- Runtime `/v1/providers` and `/v1/providers/config` never expose fake providers as production-ready/selectable.
- All optional providers requested by user have real config/client/readiness/operation tests and env-gated live tests.
- Web-visible state is durable across backend restarts.
- Query answers are generated or explicitly retrieval-only, never snippets mislabeled as answers.
- Verification status reflects actual verification execution.
- Frontend panels render structured provider/query/evidence/graph/trace/feedback data from canonical `/v1/*` contracts.
- Obsidian read-only sync supports allowed local path and uploaded snapshot inputs, preserves note metadata/chunks/links/backlinks, materializes typed graph edges, rejects unsafe inputs, and is idempotent on repeat sync.
- Obsidian dashboard surfaces show sync status/counts, note metadata, outlinks/backlinks/unresolved links, and graph filters without exposing absolute backend paths or adding vault write controls.
- MCP is disabled by default, exposes exactly the approved eight read-only tools when enabled, enforces tenant/policy/redaction/output caps, and has client-smoke plus regression coverage proving no mutation/admin tools are available.
- Review Queue exposes candidate fact/relation list/detail/approve/reject/promote/supersede workflows with atomic transitions, audit events, tenant/reviewer policy, XSS-safe dashboard rendering, and real-backend QA.
- Claim-Level Provenance adds stable claim identity/storage/linkage for candidate facts, citations, evidence spans, and Review Queue display without breaking existing evidence/citation verifier behavior.
- Deterministic Wiki/Index Export produces reproducible tenant-scoped Markdown/JSON/zip bundles through CLI and `/v1` API, with stable hashes, redaction, graph caps, and no corpus/graph/review mutation.
- Dashboard UX workbench surfaces provide structured review/source/claim/evidence/RAG Studio/graph/export workflows over canonical `/v1` APIs with accessibility, redaction, XSS safety, and real-backend QA.
- Code-Aware Ingestion is disabled by default, safe-scans code repos, extracts Python/TS/JS AST chunks/symbol graphs, preserves line-span provenance, supports blast-radius reports, and extends deterministic codebase wiki export without executing source code.
- Governance CLI provides read-only doctor/lint/graph/provenance/eval/export/stale-claim checks with stable human/JSON output, deterministic exit codes, tenant isolation, redaction, and no-mutation regression coverage.
- Contradiction/Supersession Chains provide tenant-local explicit `supersedes`, `contradicts`, and `invalidates` claim links with atomic review/promotion/invalidation integration, read-only `/v1`/dashboard/export/governance surfacing, and no inference/ranking/deletion side effects.
- Real-backend Playwright smoke passes without route mocks.
- Full test/lint/build gates pass or env-gated external provider tests skip with explicit absent-env reasons.
