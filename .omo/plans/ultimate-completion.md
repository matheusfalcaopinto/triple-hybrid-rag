# Ultimate Completion Plan — All 178 Features

## TL;DR

> **Summary**: Implement all 178 features from 7 research sources in 11 execution waves with maximum parallelization. Every feature is additive — zero deletions, zero removals, zero breaking changes. Uses Layer Funnel sandboxing, PageRegistry dynamic pages, and GraphRenderer strategy for safe coexistence.
>
> **Deliverables**:
> - 8 BROKEN items fixed (Pre-Phase)
> - 17 PARTIAL features completed (Wave 2)
> - 15 SCAFFOLD features wired (Wave 2)
> - 14 GATED features ungated (Wave 3)
> - 70 ABSENT features implemented (Waves 4-8)
> - 18 research frontier techniques (Wave 9, feature-flagged)
> - 6 Karpathy wiki patterns (Wave 10)
>
> **Estimated Effort**: XL (across 11 waves)
> **Parallel Execution**: YES — max 12 tasks per wave
> **Critical Path**: Pre-Phase → Wave 1 (Foundation) → Wave 2 (Completion) → Wave 3 (Ungating) → Waves 4-8 (New features by cluster) → Wave 9 → Wave 10 → Final Verification
> **Safety Gate**: ruff + mypy + pytest + curl health after EVERY wave. Any failure halts the plan.

---

## Context

### Original Request
Build a single plan to implement all 178 features identified from 7 research sources: 12 implementation plans, the RESEARCH_ADOPTION_MATRIX (168 features), open-source RAG inspiration (23 repos), GPT/Perplexity/Gemini research documents (frontier techniques), and karpathy-knowledge (wiki patterns). Everything must be additive — never delete, remove, or break any currently working feature.

### Baseline Snapshot (captured before any work)

```bash
# Pre-flight validation — run BEFORE any changes
uv run pytest --tb=short -q 2>&1 | tail -5
# → Capture exact passing count
curl -s http://localhost:8009/api/health | jq .
# → Capture health response shape
uv run thr retrieve "test query" --tenant default 2>&1
# → Capture CLI output
cd dashboard/frontend && npm run build 2>&1 | tail -3
# → Capture build status
```

Save to: `.omo/evidence/baseline/pre-flight.txt`

### What Already Works (54 DONE features, MUST preserve)

**Retrieval**: Lexical FTS, semantic HNSW, graph CTE, RRF fusion, context packing, hierarchical retrieval, batch retrieval, caching, observability, multi-channel retrieval, query planning. **Ingestion**: Parent/child chunking, document receipts, Gundam OCR, embedding cache, Matryoshka truncation, pipelined ingestion, tenacity retries, Obsidian vault sync, multimodal loading, file progress tracking. **Graph**: SQL graph store, SQL fallback, entity extraction (NER+RE), ontology suggestions module, claim chains, entity detail API, mention tracking, dynamic type config. **Providers**: Local VRAG, Jina embed/rerank, OpenAI-compatible LLM, Fernet encryption, LLM profiles CRUD. **Dashboard**: RAG Studio, Governance CLI (7 commands), TLS, code wiki export, capability registry, config migration, OpenAPI docs, CLI, SSE streaming, analytics (9 engines), pipeline/wizard. **Security/Ops**: Evaluation framework, eval gates, E2E tests, tenant isolation, SSRF protection, secret redaction, OTel traces.

### Metis Review (gaps addressed)

- **Pre-Phase mandated**: Fix 8 BROKEN items before any feature work — these are bugs, not features.
- **Dependency DAG required**: Generated from FEATURE_LEDGER `depends_on` fields. Layer 0 = zero deps, Layer N = deps on Layer N-1 only.
- **File grouping**: Tasks touching the same file (config.py, main.py, schema.sql) are grouped within each wave to prevent merge conflicts.
- **Verify Between Layers gate**: `ruff → mypy → pytest → curl health` after every wave. Failure halts the plan.
- **Page type challenge resolved**: Accept that the `Page` union type must grow additively (new literals are additive). The `dynamicPages` map coexists for experimental pages; stable pages graduate into the `Page` type.
- **Feedback duplicate**: Merge both handlers into one; both `@app.post` decorators preserved, one function body.
- **Schema ordering**: New tables with FK refs on other new tables are explicitly ordered. Migration block marker in schema.sql.
- **Config field identification**: Exact 14 missing fields enumerated below from the semantic-chunking-dynamic-ontology plan.
- **14 config defaults**: All default to safest state (`False` for enables, `0.0` for thresholds, `"boundary_planner"` for strategy).
- **Baseline snapshot**: Captured before any work, compared after every wave.
- **Rollback test per feature**: Each additive feature includes a rollback scenario.
- **Cross-tenant isolation**: Every new route tested with `X-Tenant-ID: tenant-a` vs `tenant-b`.
- **Degraded mode**: Every new route returns structured degraded response when API keys are absent, never 500.

---

## Work Objectives

### Core Objective
Achieve 100% feature completion: every researched, planned, and scaffolded feature fully implemented, tested, and enabled — without deleting or breaking any existing functionality.

### Concrete Deliverables
1. Pre-Phase: 8 BROKEN items fixed (bugs, not features)
2. Wave 1: Foundation layer — all config fields, schema tables with no FK deps, capability registry entries, Page type extensions
3. Wave 2: Completion — all PARTIAL gaps filled + all SCAFFOLD features wired
4. Wave 3: Ungating — all GATED features promoted to production_ready after eval gate verification
5. Waves 4-8: New implementation — 70 ABSENT features by category cluster
6. Wave 9: Research frontier — 18 techniques behind feature flags (default OFF)
7. Wave 10: Karpathy patterns — 6 architectural improvements
8. Final Wave: F1-F4 verification with baseline comparison

### Definition of Done
- [ ] All 178 features have capability registry entries
- [ ] All 178 features have config flags (default safe state)
- [ ] All new /v1/* routes return degraded responses (not 500) without API keys
- [ ] All new schema tables created with CREATE TABLE IF NOT EXISTS
- [ ] All new dashboard pages additively registered
- [ ] `uv run pytest --tb=short -q` passing count >= baseline count
- [ ] `curl http://localhost:8009/api/health` response shape unchanged from baseline
- [ ] `cd dashboard/frontend && npm run build` exits 0
- [ ] Every feature has at least one rollback test
- [ ] Every new route has cross-tenant isolation test

### Must Have
- Additive-only: new tables, new routes, new pages, new config fields — never modify existing rows, never remove existing routes
- Capability registry entry for every feature
- Config flag for every feature (default safe/disabled)
- Verify Between Layers gate after every wave
- Baseline comparison after every wave
- Degraded mode for all new routes
- Cross-tenant isolation for all new routes
- Rollback test per feature

### Must NOT Have (Guardrails)
- MUST NOT delete, remove, rename, or reorder any existing route, table, config field, page, component, or test
- MUST NOT change default values of existing config fields
- MUST NOT change response shapes of existing /v1/* or /api/* routes
- MUST NOT remove any existing dashboard page from App.tsx, Sidebar.tsx, or Page type
- MUST NOT default any new feature to enabled=True
- MUST NOT create features that depend on PuppyGraph without SQL fallback
- MUST NOT return HTTP 500 for missing API keys — always structured degraded response
- MUST NOT require human manual verification for any acceptance criteria
- MUST NOT store secrets in evidence logs, screenshots, or traces
- MUST NOT break TypeScript compilation on the dashboard frontend

### Spec Framework Integration

> *No SDD framework detected in this repository.*

---

## Verification Strategy (MANDATORY)

> **ZERO HUMAN INTERVENTION** — all verification is agent-executed.

### Test Decision
- **Infrastructure exists**: YES (pytest + pytest-asyncio, vitest, Playwright)
- **Automated tests**: Tests-after for new features (existing tests preserved as-is)
- **Framework**: pytest + pytest-asyncio 1.3.0, vitest for frontend, Playwright for E2E

### Verify Between Layers Gate (MANDATORY after EVERY wave)

```bash
# Run after EVERY wave. Any failure halts the plan.
uv run ruff check src/ tests/ dashboard/backend/ 2>&1 | tail -3
uv run ruff format --check src/ tests/ dashboard/backend/ 2>&1 | tail -3
uv run mypy src/ 2>&1 | tail -3
uv run pytest --tb=short -q 2>&1 | tail -5
curl -s http://localhost:8009/api/health | jq -e '.status == "ok"'
cd dashboard/frontend && npm run build 2>&1 | tail -3
```

### QA Policy
Every task MUST include agent-executed QA scenarios. Evidence saved to `.omo/evidence/task-{N}-{slug}.{ext}`.
- **Backend/API**: Bash (curl) — send requests, assert status + response fields
- **Frontend/UI**: Playwright — navigate, interact, assert DOM, screenshot
- **Library/Module**: Bash (bun/node REPL) — import, call functions, compare output

---

## Execution Strategy

### Layer Funnel Architecture

Every new feature enters through a sandboxed layer, passes eval gates, and only graduates to production when verified:

```
┌─────────────────────────────────────────────────────────┐
│  PRODUCTION SURFACE (54 DONE features — untouchable)    │
├─────────────────────────────────────────────────────────┤
│              ↑ Gate: ruff + mypy + pytest + curl health  │
│  Wave 10: Karpathy patterns (6)                         │
│  Wave 9: Research frontier (18, all default-OFF)        │
│  Wave 8: Dev experience + UI (13)                       │
│  Wave 7: Agent orchestration + memory (19)              │
│  Wave 6: Web intelligence + model infra (15)            │
│  Wave 5: Graph governance (12)                          │
│  Wave 4: Quant analytics + export (20)                  │
│  Wave 3: Ungating (14)                                  │
│  Wave 2: PARTIAL + SCAFFOLD completion (32)             │
│  Wave 1: Foundation (config + schema + registry)        │
│  Pre-Phase: BROKEN triage (8)                           │
├─────────────────────────────────────────────────────────┤
│  BASELINE: 54 DONE + all existing 105 routes             │
└─────────────────────────────────────────────────────────┘
```

### Dependency Matrix (abbreviated — full matrix in task details)

```
Pre-Phase → Wave 1 → Wave 2 → Wave 3 → Wave 4 → Wave 5 → Wave 6 → Wave 7 → Wave 8 → Wave 9 → Wave 10 → Final
```

Each wave internally maximizes parallelism (target: 6-12 parallel tasks). Tasks within a wave are selected for zero mutual dependencies.

### Agent Dispatch Summary

| Wave | Tasks | Categories |
|------|-------|------------|
| Pre-Phase | 8 | quick (x6), unspecified-high (x2) |
| Wave 1 | 6 | quick (x4), unspecified-high (x2) |
| Wave 2 | 12 | unspecified-high (x8), deep (x4) |
| Wave 3 | 6 | unspecified-high (x4), deep (x2) |
| Wave 4 | 8 | deep (x4), unspecified-high (x4) |
| Wave 5 | 6 | deep (x4), unspecified-high (x2) |
| Wave 6 | 8 | unspecified-high (x6), deep (x2) |
| Wave 7 | 8 | deep (x4), unspecified-high (x4) |
| Wave 8 | 6 | visual-engineering (x3), unspecified-high (x3) |
| Wave 9 | 4 | deep (x2), ultrabrain (x2) |
| Wave 10 | 4 | writing (x2), unspecified-high (x2) |
| Final | 4 | oracle, unspecified-high (x2), deep |

---

## TODOs

> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.
> FORMAT: Task labels use bare numbers. Final Wave uses F-prefix.

### Pre-Phase — BROKEN Triage (8 tasks, fix bugs before any features)

> These are BUGS, not features. Must be fixed first. All can run in parallel (8 tasks touch different files).

- [x] 1. Add 14 missing config fields to RAGConfig

  **What to do**: Add these exact fields to `src/triple_hybrid_rag/config.py` and update `.env.example`. Also add matching entries to `get_config_metadata()` in `dashboard/backend/main.py`.

  Semantic chunking fields: `rag_semantic_chunking_enabled` (bool, False), `rag_semantic_chunking_strategy` (str, "boundary_planner"), `rag_semantic_chunking_min_tokens` (int, 80), `rag_semantic_chunking_max_tokens` (int, 1200), `rag_semantic_chunking_sentence_boundary_required` (bool, True), `rag_semantic_chunking_preserve_code_blocks` (bool, True), `rag_semantic_chunking_preserve_tables` (bool, True), `rag_semantic_chunking_embedding_boundary_enabled` (bool, False), `rag_semantic_chunking_boundary_threshold` (float, 0.70).

  Ontology fields: `rag_ontology_review_enabled` (bool, True), `rag_ontology_allowed_entity_types` (List[str], default entity types), `rag_ontology_allowed_relation_types` (List[str], default relation types), `rag_ontology_suggestion_confidence_threshold` (float, 0.70), `rag_ontology_unknown_label_policy` (str, "suggestion").

  **Must NOT do**: Change any existing field default. Add fields anywhere except append position.

  **Recommended Agent Profile**: Category: `quick` — Reason: Bounded config field addition. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: Waves 1-10 | Blocked By: none

  **References**: `src/triple_hybrid_rag/config.py` (append after existing fields), `dashboard/backend/main.py` (get_config_metadata), `.env.example`, `tests/test_dashboard_config.py` (expected types at lines 102-135).

  **Acceptance Criteria**:
  - [ ] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c=RAGConfig(); assert hasattr(c, 'rag_semantic_chunking_enabled'); assert c.rag_semantic_chunking_enabled == False; print('OK')"` exits 0
  - [ ] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c=RAGConfig(); assert hasattr(c, 'rag_ontology_review_enabled'); print('OK')"` exits 0
  - [ ] `uv run ruff check src/triple_hybrid_rag/config.py` passes
  - [ ] `/api/config` metadata includes new fields in Chunking and Graph categories

  **QA Scenarios**:
  ```
  Scenario: All 14 fields instantiate with safe defaults
    Tool: Bash
    Steps: Run Python snippet instantiating RAGConfig and checking each field exists with expected default
    Expected: All 14 present; semantic chunking disabled; ontology review enabled; no AttributeError
    Evidence: .omo/evidence/task-1-config-fields.txt

  Scenario: Semantic boundary planner no longer crashes
    Tool: Bash
    Steps: Run uv run python -c "from triple_hybrid_rag.core.semantic_boundary_planner import SemanticBoundaryPlanner; print('import OK')"
    Expected: Imports without AttributeError on config field access
    Evidence: .omo/evidence/task-1-planner-import.txt
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 2. Add `rag_ontology_suggestions` table to database/schema.sql

  **What to do**: Append `CREATE TABLE IF NOT EXISTS rag_ontology_suggestions` to `database/schema.sql`. Columns: `id UUID PRIMARY KEY`, `tenant_id TEXT NOT NULL`, `label TEXT NOT NULL`, `label_kind TEXT NOT NULL CHECK (IN ('entity','relation'))`, `normalized_label TEXT NOT NULL`, `definition TEXT`, `examples JSONB DEFAULT '[]'`, `confidence DOUBLE PRECISION DEFAULT 0.0`, `status TEXT NOT NULL CHECK (IN ('pending','approved','rejected'))`, `source TEXT NOT NULL CHECK (IN ('llm','heuristic','manual'))`, `source_chunk_id TEXT`, `ontology_version TEXT DEFAULT 'v1'`, `metadata JSONB DEFAULT '{}'`, `created_at TIMESTAMPTZ DEFAULT NOW()`, `updated_at TIMESTAMPTZ DEFAULT NOW()`. Unique index on `(tenant_id, label_kind, normalized_label)`.

  **Must NOT do**: Modify any existing table. Add FK references to tables that haven't been created yet.

  **Recommended Agent Profile**: Category: `quick` — Reason: Single table DDL. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: Wave 1 (ontology endpoint) | Blocked By: none

  **References**: `database/schema.sql` (append at end), `src/triple_hybrid_rag/graph/ontology_suggestions.py` (module that will use this table).

  **Acceptance Criteria**:
  - [ ] Table exists in schema.sql with CREATE TABLE IF NOT EXISTS
  - [ ] All columns match the spec above
  - [ ] Unique index on (tenant_id, label_kind, normalized_label) present

  **QA Scenarios**:
  ```
  Scenario: Table applies cleanly
    Tool: Bash (if Postgres available)
    Steps: Run schema.sql against test database
    Expected: Table created, no errors
    Evidence: .omo/evidence/task-2-schema-table.txt
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 3. Create `/v1/ontology/suggestions` backend routes

  **What to do**: Add 5 route handlers to `dashboard/backend/main.py` wrapping `src/triple_hybrid_rag/graph/ontology_suggestions.py`:
  - `GET /v1/ontology/suggestions` — list by tenant, filterable by status (pending/approved/rejected)
  - `POST /v1/ontology/suggestions/{suggestion_id}/approve` — approve a pending suggestion
  - `POST /v1/ontology/suggestions/{suggestion_id}/reject` — reject with reason
  - `GET /v1/ontology/labels` — return current allowed entity + relation types
  - `POST /v1/ontology/suggestions/induce` — manual induction from sampled chunks (provider-gated)

  All routes use `TENANT_ID_DEPENDENCY`. All return structured degraded responses when DB is unavailable. Follow existing route patterns from `/v1/ingestion/review/`.

  **Must NOT do**: Do not auto-promote suggestions. Do not expose tenant-b data to tenant-a.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Multiple routes with DB integration and security. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: none | Blocked By: Task 2 (schema table)

  **References**: `dashboard/backend/main.py` (existing route patterns at `/v1/ingestion/review/`), `src/triple_hybrid_rag/graph/ontology_suggestions.py`, `database/schema.sql` (new table from Task 2).

  **Acceptance Criteria**:
  - [ ] `curl -H "X-Tenant-ID: test" http://localhost:8009/v1/ontology/suggestions` returns 200 with structured response
  - [ ] `curl -H "X-Tenant-ID: test" http://localhost:8009/v1/ontology/labels` returns allowed entity/relation types
  - [ ] Missing DB returns structured degraded response, not 500
  - [ ] Cross-tenant: tenant-a cannot see tenant-b suggestions

  **QA Scenarios**:
  ```
  Scenario: List suggestions for tenant
    Tool: Bash
    Steps: curl /v1/ontology/suggestions with X-Tenant-ID header
    Expected: 200 JSON with suggestions array
    Evidence: .omo/evidence/task-3-ontology-list.json

  Scenario: Degraded mode without DB
    Tool: Bash
    Steps: Stop Postgres, curl endpoint
    Expected: 200 with degraded status, not 500
    Evidence: .omo/evidence/task-3-ontology-degraded.json
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 4. Create D3GraphViewer.tsx with GraphRenderer strategy pattern

  **What to do**: Create `dashboard/frontend/src/components/D3GraphViewer.tsx` implementing D3.js SVG force simulation. Define `GraphRenderer` interface with two implementations: `ForceGraph2DRenderer` (wraps existing react-force-graph-2d) and `D3GraphRenderer` (new D3 renderer). Both consume the same `GraphConfig` from `types/graph.ts` and `useGraphConfig` hook. Add `graph.renderer` config key to `GraphConfig` defaulting to `"force-graph-2d"`. Update `GraphViewer.tsx` to become a thin shell selecting the active renderer. Install `d3` and `@types/d3`.

  **Must NOT do**: Do NOT delete old GraphViewer.tsx. Do NOT break GraphConfigDrawer or useGraphConfig. Do NOT change the GraphConfig interface except adding renderer field.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: D3 integration with React and strategy pattern. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: none directly | Blocked By: none

  **References**: `dashboard/frontend/src/types/graph.ts` (GraphConfig interface), `dashboard/frontend/src/hooks/useGraphConfig.ts`, `dashboard/frontend/src/components/GraphViewer.tsx` (existing to wrap), `dashboard/frontend/src/components/GraphConfigDrawer.tsx` (must still work), `/mnt/nvme1tb/repos/MiroFish/frontend/src/components/GraphPanel.vue` (D3 pattern inspiration only).

  **Acceptance Criteria**:
  - [ ] `d3` and `@types/d3` appear in package.json
  - [ ] D3GraphViewer renders nodes/edges as SVG
  - [ ] graph.renderer toggle switches between renderers
  - [ ] GraphConfigDrawer still works with both renderers
  - [ ] `cd dashboard/frontend && npm run build` exits 0
  - [ ] npm run lint passes on D3GraphViewer.tsx

  **QA Scenarios**:
  ```
  Scenario: D3 renderer shows graph
    Tool: Playwright
    Steps: Set graph.renderer to "d3", load graph page with data
    Expected: SVG elements visible, nodes clickable, zoom/pan works
    Evidence: .omo/evidence/task-4-d3-render.png

  Scenario: Switch back to force-graph-2d
    Tool: Playwright
    Steps: Toggle renderer back to "force-graph-2d"
    Expected: Original rendering restored, all existing features work
    Evidence: .omo/evidence/task-4-forcegraph-render.png
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 5. Fix duplicate `/v1/feedback` handler

  **What to do**: Merge the two `@app.post("/v1/feedback")` handlers (lines 5088 and 5817) in `dashboard/backend/main.py`. Keep BOTH `@app.post` decorators pointing to one function body. The merged handler writes to `rag_dashboard_feedback` AND `rag_audit_events` in one transaction. Preserve all fields: `target_kind`, `target_id`, `trace_id`, `rating`, `tags`, `comment` from first handler plus `subject`, `actor`, redaction logic from second handler.

  **Must NOT do**: Do NOT remove either `@app.post` decorator — both path registrations must survive. Do NOT break existing feedback tests.

  **Recommended Agent Profile**: Category: `quick` — Reason: Merge two functions into one. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: none | Blocked By: none

  **References**: `dashboard/backend/main.py:5088-5118` (first handler), `dashboard/backend/main.py:5817-5875` (second handler), `dashboard/backend/tests/test_dashboard_rag_studio_api.py` (existing tests).

  **Acceptance Criteria**:
  - [ ] Only one `def` function body for `/v1/feedback` POST
  - [ ] Both `@app.post("/v1/feedback")` decorators present
  - [ ] `uv run pytest dashboard/backend/tests/test_dashboard_rag_studio_api.py -v` passes
  - [ ] `curl -X POST ... /v1/feedback` returns 201 with feedback_id

  **QA Scenarios**:
  ```
  Scenario: Feedback writes to both tables
    Tool: Bash
    Steps: POST valid feedback, verify rag_dashboard_feedback and rag_audit_events both have the record
    Expected: Both tables updated in one transaction
    Evidence: .omo/evidence/task-5-feedback-merged.txt
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 6. Populate `/v1/graphs` overlay indicators from DB

  **What to do**: Replace `_empty_overlay()` in `dashboard/backend/main.py` with a function that computes overlay indicators from the actual `rag_entities` and `rag_relations` data. For each node: populate `reviewStatus`, `claimStatus`, `sourceType`, `relationType`, `temporalValidity`, `authoritative`, `obsidianState`, `claimIds`, `conflictIds`, and `indicators` array. For each edge: populate `relationType` and `indicators`. Implement cursor-based pagination: accept `cursor` and `limit` query params, return `next_cursor` when more data exists, set `has_more` correctly.

  **Must NOT do**: Do NOT change the response shape — the overlay structure already exists and tests expect it. Only populate the fields.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: DB query logic with overlay computation and pagination. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: none | Blocked By: none

  **References**: `dashboard/backend/main.py` (_empty_overlay at line 4549-4569, /v1/graphs route at line 4572-4706), `src/triple_hybrid_rag/graph/backends.py` (graph data access).

  **Acceptance Criteria**:
  - [ ] Nodes return non-empty overlay.indicators when data exists
  - [ ] `curl /v1/graphs?limit=500` returns pagination with has_more correctly set
  - [ ] `curl /v1/graphs?limit=500&cursor=NEXT` returns next page
  - [ ] Empty graph returns nodes=[], pagination.has_more=false

  **QA Scenarios**:
  ```
  Scenario: Overlay indicators populated
    Tool: Bash
    Steps: Seed entities with review status, query /v1/graphs
    Expected: Overlay fields show reviewStatus, claimIds, indicators
    Evidence: .omo/evidence/task-6-overlay-populated.json

  Scenario: Pagination works
    Tool: Bash
    Steps: Seed >500 entities, query /v1/graphs?limit=500, then query with next_cursor
    Expected: Second page has different nodes, next_cursor updates
    Evidence: .omo/evidence/task-6-pagination.json
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 7. Add HTMX frontend dashboard page

  **What to do**: Wire the existing backend HTMX routes (`dashboard/htmx/`) to a frontend page. Add `'htmx'` to the `Page` type union in `types/index.ts`. Add the `htmx` case to the switch in `App.tsx`. Add nav entry to `Sidebar.tsx`. Create `HTMXDashboard.tsx` component that points to the backend HTMX endpoints. Register it also in the `dynamicPages` map for the PageRegistry pattern.

  **Must NOT do**: Do NOT remove any existing page. Do NOT break the HTMX backend routes.

  **Recommended Agent Profile**: Category: `quick` — Reason: Add page entry following existing patterns. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: none | Blocked By: none

  **References**: `dashboard/frontend/src/types/index.ts:168-185` (Page type), `dashboard/frontend/src/App.tsx` (switch statement), `dashboard/frontend/src/components/Sidebar.tsx` (nav items), `dashboard/htmx/routes.py` (backend HTMX routes).

  **Acceptance Criteria**:
  - [ ] HTMX page visible in sidebar
  - [ ] Clicking HTMX nav loads the HTMX dashboard page
  - [ ] TypeScript compiles with new Page union member
  - [ ] `cd dashboard/frontend && npm run build` exits 0

  **QA Scenarios**:
  ```
  Scenario: HTMX page renders
    Tool: Playwright
    Steps: Navigate to dashboard, click HTMX in sidebar
    Expected: HTMX page loads, search input visible
    Evidence: .omo/evidence/task-7-htmx-page.png
  ```

  **Commit**: NO | grouped with Pre-Phase

- [x] 8. Add advanced diagnostics section to ProvidersPage

  **What to do**: Add a collapsible "Advanced Diagnostics" section to `dashboard/frontend/src/components/ProvidersPage.tsx` below the existing provider cards. The section shows: all 7 readiness conditions per provider (Configured, PolicyAllowed, EndpointSafe, Reachable, Authenticated, ModelCompatible, Ready), last readiness check timestamp, quick re-check button for each provider. Use existing readiness check infrastructure from the backend. Section defaults to collapsed (behind disclosure toggle).

  **Must NOT do**: Do NOT change the primary provider card layout. Do NOT add new backend routes — reuse existing `/v1/providers/config` and `/v1/llm-profiles/{id}/readiness`.

  **Recommended Agent Profile**: Category: `visual-engineering` — Reason: UI component addition following existing design. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Pre-Phase | Blocks: none | Blocked By: none

  **References**: `dashboard/frontend/src/components/ProvidersPage.tsx` (existing component), `dashboard/backend/main.py` (readiness check infrastructure at line 1028+), `dashboard/frontend/src/hooks/useApi.ts` (existing API hooks).

  **Acceptance Criteria**:
  - [ ] "Advanced Diagnostics" section visible but collapsed by default
  - [ ] Expanding shows readiness conditions per provider
  - [ ] Re-check button triggers readiness probe
  - [ ] Section works without external API keys (shows degraded states)
  - [ ] `cd dashboard/frontend && npm run build` exits 0

  **QA Scenarios**:
  ```
  Scenario: Diagnostics shows readiness conditions
    Tool: Playwright
    Steps: Navigate to Providers, expand Advanced Diagnostics
    Expected: Each provider shows readiness conditions with status badges
    Evidence: .omo/evidence/task-8-diagnostics.png
  ```

  **Commit**: NO | grouped with Pre-Phase

### Wave 1 — Foundation Layer (6 tasks, max parallel, zero mutual dependencies)

> Config fields, schema tables with no FK deps to other new tables, capability registry entries, and shared types. All can run in parallel.

- [x] 9. Add PageRegistry dynamic page infrastructure

  **What to do**: Create `dashboard/frontend/src/app/dynamicPages.ts` with a `DynamicPage` interface and `dynamicPages: Map<string, DynamicPage>` export. Extend `Sidebar.tsx` to render dynamic pages after the static navigation items. Add a `renderDynamicPage()` function to `App.tsx` that falls through from the existing switch statement: if the page ID is not in the static switch, check `dynamicPages`. Register the HTMX page and ontology review page as dynamic pages.

  **Must NOT do**: Do NOT modify the existing switch statement's 16 cases. Do NOT change the Page type except for additive string literal additions.

  **Recommended Agent Profile**: Category: `quick` — Reason: Additive infrastructure pattern. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Waves 2-10 (all new pages) | Blocked By: none

  **References**: `dashboard/frontend/src/types/index.ts` (Page type), `dashboard/frontend/src/App.tsx` (switch), `dashboard/frontend/src/components/Sidebar.tsx` (nav items).

  **Acceptance Criteria**:
  - [ ] dynamicPages map accepts new registrations without modifying existing files
  - [ ] Sidebar shows dynamic pages after static pages
  - [ ] Existing 16 pages render unchanged
  - [ ] `cd dashboard/frontend && npm run build` exits 0

  **QA Scenarios**:
  ```
  Scenario: Register and render a dynamic page
    Tool: Playwright
    Steps: Register test page in dynamicPages map, navigate to it
    Expected: Page renders, sidebar shows entry, existing pages unaffected
    Evidence: .omo/evidence/task-9-dynamic-page.png
  ```

  **Commit**: NO | grouped with Wave 1

- [x] 10. Create Layer Funnel infrastructure

  **What to do**: Create `src/triple_hybrid_rag/compat/layer_funnel.py` with a `LayerFunnel` class. Properties: sandbox DB pool on private schema (`sandbox_{layer_name}`), `evaluate()` method that runs eval gates, `promote()` that moves features through lifecycle states, `compat_report()` returning structured status. Add `rag_compat_layer_enabled: Dict[str, bool]` config field. Add `thr compat ingress --layer X [--dry-run]` CLI command.

  **Must NOT do**: Do NOT wire any features through the funnel yet — that's for later waves. Only build the infrastructure.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: DB schema management and gating logic. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Waves 2-10 (funnel usage) | Blocked By: none

  **References**: `src/triple_hybrid_rag/capabilities.py` (lifecycle states), `src/triple_hybrid_rag/config.py` (config field pattern), `src/triple_hybrid_rag/cli.py` (CLI command pattern), `src/triple_hybrid_rag/rollback.py` (rollback integration).

  **Acceptance Criteria**:
  - [ ] `uv run python -c "from triple_hybrid_rag.compat.layer_funnel import LayerFunnel; print('OK')"` exits 0
  - [ ] `uv run thr compat ingress --help` prints usage
  - [ ] `uv run thr compat ingress --layer test --dry-run` exits 0 (no-op on empty layer)
  - [ ] `LayerFunnel.compat_report()` returns valid JSON structure

  **QA Scenarios**:
  ```
  Scenario: LayerFunnel evaluates empty layer
    Tool: Bash
    Steps: Create LayerFunnel for test layer, call evaluate(), call compat_report()
    Expected: Report shows 0 features, 0 passed, 0 failed, 0 skipped
    Evidence: .omo/evidence/task-10-funnel-empty.json
  ```

  **Commit**: NO | grouped with Wave 1

- [x] 11. Register all 54 DONE features in capability registry with correct lifecycle

  **What to do**: Audit `src/triple_hybrid_rag/capabilities.py` and ensure every DONE feature has a `CapabilityDefinition` entry with `lifecycle_state=CapabilityLifecycle.PRODUCTION_READY` and correct `layer` field. Add missing entries for any DONE features not yet registered. Add `config_flag` references to all entries.

  **Must NOT do**: Do NOT change lifecycle states of any existing entry from production_ready to anything else. Do NOT remove any entry.

  **Recommended Agent Profile**: Category: `quick` — Reason: Audit and fill gaps in existing registry. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Waves 2-10 | Blocked By: none

  **References**: `src/triple_hybrid_rag/capabilities.py` (existing registry), `docs/FEATURE_LEDGER.md` (canonical feature list), 54 DONE features list from audit.

  **Acceptance Criteria**:
  - [ ] All 54 DONE features have capability registry entries
  - [ ] All entries have lifecycle_state=PRODUCTION_READY
  - [ ] `uv run pytest tests/test_capability_registry.py -v` passes
  - [ ] `uv run python -c "from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY; print(f'{len(CAPABILITY_REGISTRY)} entries')"` shows >= 54

  **QA Scenarios**:
  ```
  Scenario: Capability registry covers all DONE features
    Tool: Bash
    Steps: Run capability registry validation test
    Expected: 54+ entries with production_ready lifecycle
    Evidence: .omo/evidence/task-11-registry-audit.txt
  ```

  **Commit**: NO | grouped with Wave 1

- [x] 12. Add schema tables for Wave 2 features (no mutual FK deps)

  **What to do**: Add `CREATE TABLE IF NOT EXISTS` for tables needed by PARTIAL and SCAFFOLD features that have NO foreign key references to each other. Tables: `rag_evidence_chains` (for per-triple provenance), `rag_minhash_lsh` (for 3-tier dedup tier 2), `rag_redis_cache_keys` (for L2 cache tracking), `rag_ocr_backend_configs` (for OCR backend switching), `rag_batch_embed_jobs` (for batch embedding tracking), `rag_blind_votes` (for blind voting protocol), `rag_model_readiness_snapshots` (for model readiness pre-flight), `rag_runtime_audit_trail` (for config override audit trail), `rag_sessions` (for session state management), `rag_rate_limit_buckets` (for per-IP rate limiting). Append all to `database/schema.sql` with a migration block marker.

  **Must NOT do**: Do NOT add FK references to tables created in this same batch. Do NOT alter any existing table.

  **Recommended Agent Profile**: Category: `quick` — Reason: Multiple DDL statements with clear specs. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Wave 2 | Blocked By: none

  **References**: `database/schema.sql` (existing patterns), `docs/DATABASE_MIGRATIONS.md` (migration conventions).

  **Acceptance Criteria**:
  - [ ] All 10 table groups present in schema.sql
  - [ ] All use CREATE TABLE IF NOT EXISTS
  - [ ] All have tenant_id TEXT NOT NULL
  - [ ] Migration block marker comment present

  **QA Scenarios**:
  ```
  Scenario: All tables apply cleanly
    Tool: Bash
    Steps: Run schema.sql against test Postgres
    Expected: All tables created, no errors, idempotent on re-run
    Evidence: .omo/evidence/task-12-schema-tables.txt
  ```

  **Commit**: NO | grouped with Wave 1

- [x] 13. Add capability registry entries + config flags for all 124 non-DONE features

  **What to do**: Add `CapabilityDefinition` entries to `capabilities.py` for all 124 non-DONE features (17 PARTIAL + 15 SCAFFOLD + 14 GATED + 70 ABSENT + 8 BROKEN). Each entry gets: `capability_id`, `layer` (A through G or "pre-phase"), `lifecycle_state` matching current reality, `config_flag` referencing an `RAGConfig` field (even if not yet added for ABSENT features), `eval_gate` reference. Add corresponding config flag fields to `RAGConfig` for features that don't have them yet. Default: `False` for all new features. Use `rag_feature_X_enabled` naming pattern.

  **Must NOT do**: Do NOT set lifecycle_state to PRODUCTION_READY for any non-DONE feature. Do NOT default any new config flag to True.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: 124+ entries with cross-referencing to config and eval gates. Skills: `[]`.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: Waves 2-10 | Blocked By: Tasks 1, 11 (config fields + registry base)

  **References**: `src/triple_hybrid_rag/capabilities.py` (registry pattern), `src/triple_hybrid_rag/config.py` (config field pattern), `docs/FEATURE_LEDGER.md` (full feature list), 178-feature audit (this plan).

  **Acceptance Criteria**:
  - [ ] Every non-DONE feature has a capability registry entry
  - [ ] Every entry has lifecycle_state matching current reality
  - [ ] Every entry has a config_flag reference
  - [ ] `uv run pytest tests/test_capability_registry.py -v` passes

  **QA Scenarios**:
  ```
  Scenario: Registry covers all features
    Tool: Bash
    Steps: Count capability registry entries, verify >= 178 total
    Expected: 178 entries found across all lifecycle states
    Evidence: .omo/evidence/task-13-registry-complete.txt
  ```

  **Commit**: NO | grouped with Wave 1

- [x] 14. Add shared TypeScript types for all new features

  **What to do**: Extend `dashboard/frontend/src/types/index.ts` with TypeScript interfaces for all new features that will need frontend types: `OntologySuggestion`, `AnalyticsResult`, `EvidenceChain`, `BlindVote`, `ModelReadiness`, `RateLimitBucket`, `InvestigationQueueItem`, `QuantResult`, `WebIntelSource`, `AgentOrchestrationState`, `MemorySnapshot`, `WikiExportManifest`. Use existing type patterns. Add `DynamicPage` interface. All new types are additive — appended, never modifying existing interfaces.

  **Must NOT do**: Do NOT modify any existing interface. Do NOT remove any field from existing types. Do NOT change existing union type members.

  **Recommended Agent Profile**: Category: `quick` — Reason: TypeScript type definitions only. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Waves 4-10 (frontend pages) | Blocked By: none

  **References**: `dashboard/frontend/src/types/index.ts` (existing type patterns), 178-feature audit (feature list).

  **Acceptance Criteria**:
  - [ ] All new interfaces added at end of types/index.ts
  - [ ] `cd dashboard/frontend && npx tsc --noEmit` exits 0
  - [ ] Existing interfaces unchanged

  **QA Scenarios**:
  ```
  Scenario: TypeScript compiles with new types
    Tool: Bash
    Steps: Run npx tsc --noEmit in dashboard/frontend
    Expected: Zero type errors
    Evidence: .omo/evidence/task-14-types-compile.txt
  ```

  **Commit**: NO | grouped with Wave 1

### Wave 2 — Completion (12 tasks, max parallel)

> Complete all PARTIAL features and wire all SCAFFOLD features. Tasks grouped by zero mutual dependencies.

- [x] 15. Complete staged reranking contracts (P1) + implement pluggable RerankStage Protocol

  **What to do**: Refactor `src/triple_hybrid_rag/retrieval/multi_stage_rerank.py` to use a `RerankStage` Protocol instead of hardcoded stages. Each stage implements `rerank(candidates, config) -> List[Candidate]`. Existing 4 stages become implementations of this protocol. Add `register_rerank_stage()` function. Preserve all existing behavior. Add tests for pluggability.

  **Must NOT do**: Change existing reranking weights or default behavior. Do NOT make existing code paths use the protocol before they're tested.

  **Recommended Agent Profile**: Category: `deep` — Reason: Architectural refactor of core retrieval path. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

  **Acceptance Criteria**: Existing reranking tests pass. New test: plug in custom stage, verify it's called. ruff + mypy clean.

- [x] 16. Implement L2 Redis retrieval cache (P2)

  **What to do**: Replace the `pass` placeholder in `src/triple_hybrid_rag/retrieval/caching.py` with actual Redis backend using `redis.asyncio`. Implement: connect/disconnect, TTL-based expiry, key pattern `rag:cache:{tenant}:{query_hash}`, fallback to L1 in-memory when Redis unavailable. Gate behind `rag_retrieval_cache_redis_enabled` (default False). Add tests with fakeredis.

  **Must NOT do**: Change L1 in-memory cache behavior. Require Redis for tests.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Redis integration with fallback. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 17. Wire OCR backend switching (P3)

  **What to do**: Extend `src/triple_hybrid_rag/ingestion/ocr.py` to support multiple OCR backends behind a `OCRBackend` Protocol. Implement backends: `LocalVRagOCR` (current, default), `LightOnOCR`, `NemotronOCR`. Add config `rag_ocr_backend` enum. Gate non-default backends behind capability registry entries. Add tests with fake OCR responses.

  **Must NOT do**: Change default OCR behavior. Remove Local VRAG OCR.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Provider pattern with multiple backends. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 18. Wire batch embeddings to `/v1/embeddings/batch` (P4)

  **What to do**: Update `src/triple_hybrid_rag/core/embedder.py` to call the batch endpoint (`POST /v1/embeddings/batch`) when `rag_embed_batch_size > 1` instead of single-chunk calls. Preserve single-chunk fallback. Add tests verifying batch endpoint is called with correct payload.

  **Must NOT do**: Break existing single-chunk embedding flow.

  **Recommended Agent Profile**: Category: `quick` — Reason: Config-based endpoint switch. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 19. Implement 3-tier dedup tiers 2 and 3 (P5)

  **What to do**: Add MinHash LSH (tier 2) and pgvector cosine similarity (tier 3) to `src/triple_hybrid_rag/ingestion/dedup.py`. Tier 2 catches rewrites/syndication using MinHash with `rag_dedup_tier2_threshold` (default 0.82). Tier 3 catches different articles about same event using pgvector cosine similarity with `rag_dedup_tier3_threshold` (default 0.90). Both gated behind existing config flags. Add tests with deterministic fixtures.

  **Must NOT do**: Change tier 1 (SHA-256) behavior.

  **Recommended Agent Profile**: Category: `deep` — Reason: Algorithmic dedup implementation. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 20. Add per-triple provenance (P6)

  **What to do**: Extend `src/triple_hybrid_rag/provenance.py` to store per-graph-triple provenance: `source`, `confidence`, `extraction_method`, `extraction_timestamp`. Extend `rag_relations` table with provenance columns using ALTER TABLE ADD COLUMN IF NOT EXISTS. Update `rag_evidence_links` to link to specific triples. Add tests.

  **Must NOT do**: Break existing document/chunk-level provenance.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Schema extension + provenance logic. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 21. Implement blind voting protocol (P7)

  **What to do**: Create `src/triple_hybrid_rag/graph/blind_voting.py` with `BlindVotingProtocol` class. Features: source-weighted votes, supermajority threshold, time-weighted evidence, keep-both semantics for unresolved disputes. Store votes in `rag_blind_votes` table (from Wave 1). Integrate with `claim_chains.py`. Gate behind `rag_blind_voting_enabled` (default False). Add tests.

  **Must NOT do**: Auto-resolve disputes. Override existing claim chain behavior.

  **Recommended Agent Profile**: Category: `deep` — Reason: Voting protocol with graph integration. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 22. Harden budget enforcement agent (P8) + human-in-the-loop thresholds (P9)

  **What to do**: Create `src/triple_hybrid_rag/agents/budget_enforcer.py` with active BudgetEnforcer class that tracks token usage, enforces per-session budgets, and snapshots to audit log. that tracks token usage, enforces per-session budgets, and snapshots to audit log. Add double-threshold auto-routing for review queue: auto-approve >0.85 confidence, human review 0.30-0.85, auto-reject <0.30. Gate behind config flags. Add tests.

  **Must NOT do**: Remove existing static caps until active enforcement is verified.

  **Recommended Agent Profile**: Category: `deep` — Reason: Active budget tracking + review routing thresholds. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 23. Harden HTTP inference client (P10) + model readiness pre-flight (P11)

  **What to do**: Enhance `src/triple_hybrid_rag/core/http_client.py` with: aggressive loopback/private-IP guards, structured 503/429/timeout/retry handling, SSE streaming support, connection pooling. Add model readiness pre-flight: active endpoint probing for chat/embed/rerank/OCR providers. Store readiness snapshots in `rag_model_readiness_snapshots` table. Gate behind config flags. Add tests with vcrpy or mocked HTTP.

  **Must NOT do**: Break existing HTTP calls. Make readiness checks required at import time.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: HTTP client hardening + provider probing. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 24. Implement runtime config overlay audit trail (P12) + session state management (P13)

  **What to do**: Add full audit trail to `src/triple_hybrid_rag/config.py` runtime config overrides: who changed what, when, old value, new value, dedup keys. Store in `rag_runtime_audit_trail` table. Enhance session state to match Ouroboros `SessionStore` pattern: expiring sessions, DB-backed with in-memory fallback, session expiry/refresh. Store in `rag_sessions` table. Add tests.

  **Must NOT do**: Break existing config override behavior. Remove `.env` as fallback config source.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Audit trail + session management. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 25. Implement per-IP/per-session rate limiting (P15)

  **What to do**: Extend `src/triple_hybrid_rag/core/rate_limiter.py` with per-IP and per-session granularity using the `rag_rate_limit_buckets` table. Support: token bucket algorithm, configurable rate/period per route group, burst allowance. Gate behind `rag_rate_limiting_enabled`. Add tests with fast time simulation.

  **Must NOT do**: Break existing rate limiting if any. Add latency to non-rate-limited paths.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Per-IP rate limiting with DB storage. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

- [x] 26. Complete TOML config alternative (P17)

  **What to do**: Enhance `src/triple_hybrid_rag/config.py` to fully support `triple-hybrid-rag.toml` as config source (currently partial). Parse TOML, merge with env vars (env takes precedence), validate against RAGConfig schema. Add `thr config validate --source toml` CLI command. Add tests with fixture TOML files.

  **Must NOT do**: Change env var precedence. Break existing `.env` support.

  **Recommended Agent Profile**: Category: `quick` — Reason: TOML parsing and config merging. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: none | Blocked By: Wave 1

### Wave 3 — Ungating (6 tasks, max parallel)

> Promote all 14 GATED features to production_ready after passing eval gates. Each feature independently ungated.

- [x] 27. Ungate adaptive fusion (G1) + query routing (G2)

  **What to do**: Run eval gates for `adaptive_fusion` and `query_routing`. If passing: set lifecycle to PRODUCTION_READY, set config flags to True. If not passing: fix the gate failure, re-run. Wire `retrieval/adaptive_fusion.py` and `retrieval/query_router.py` into the main retrieval pipeline (currently gated). Add to capability registry as production_ready. Run retrieval quality benchmarks to verify no regression.

  **Must NOT do**: Enable without passing eval gates. Change default retrieval behavior for users who have gated flags already set.

  **Recommended Agent Profile**: Category: `deep` — Reason: Retrieval pipeline gating with quality benchmarks. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: none | Blocked By: Wave 2

- [x] 28. Ungate HyDE (G4) + query expansion (G3)

  **What to do**: Same pattern: run eval gates, verify quality, promote to PRODUCTION_READY, set defaults to True. Unify HyDE + query expansion into single structured LLM call (Ouroboros pattern) in `retrieval/hyde.py` + `retrieval/query_expansion.py`. Add capability registry entries.

  **Must NOT do**: Enable without passing eval gates.

  **Recommended Agent Profile**: Category: `deep` — Reason: HyDE + expansion unification with quality verification. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: none | Blocked By: Wave 2

- [x] 29. Ungate SPLADE (G5) + multi-stage reranking (G6)

  **What to do**: Run eval gates for SPLADE sparse retrieval and multi-stage reranking. If passing: promote to PRODUCTION_READY. Verify SPLADE integrates with the retrieval pipeline. Verify multi-stage reranking works with the new pluggable RerankStage Protocol from Task 15.

  **Must NOT do**: Enable without passing eval gates.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Two retrieval features with quality gating. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: none | Blocked By: Wave 2

- [x] 30. Ungate Self-RAG (G7) + Corrective RAG (G8) + Agentic RAG (G9)

  **What to do**: Run eval gates for all three RAG strategy features. If passing: promote to PRODUCTION_READY, add as pluggable strategies using the strategy pattern in `retrieval/strategies.py`. Wire into `retrieval/service.py` via strategy selection. Add LangGraph checkpointing for Agentic RAG (Task 32). Add capability registry entries.

  **Must NOT do**: Enable without passing eval gates. Change the default strategy from the existing setting.

  **Recommended Agent Profile**: Category: `deep` — Reason: Three RAG strategies with checkpointing integration. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: none | Blocked By: Wave 2, Task 32

- [x] 31. Ungate diversity optimization (G10) + context compression (G11) + batch retrieval (G12)

  **What to do**: Run eval gates for diversity optimization (MMR/DPP), context compression, and batch retrieval. If passing: promote to PRODUCTION_READY. Wire diversity into the pipeline builder. Wire compression into retrieval post-processing. Wire batch retrieval with the new batch embedding flow from Task 18.

  **Must NOT do**: Enable without passing eval gates.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Three pipeline features with quality gating. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: none | Blocked By: Wave 2

- [x] 32. Ungate semantic boundary planning (G13) + MCP read-only adapter (G14)

  **What to do**: For semantic boundary planning: verify config fields from Task 1 exist, run eval gates, if passing promote to PRODUCTION_READY. For MCP adapter: test all 8 tools (`thr_query`, `thr_get_chunk`, `thr_multi_get`, `thr_graph_neighbors`, `thr_schema_validate`, `thr_provenance_check`, `thr_eval_gate_status`, `thr_ingestion_status`) against real backend, verify read-only (no mutation tools exposed), set `rag_mcp_enabled` default to True.

  **Must NOT do**: Enable semantic chunking without verifying existing chunking still works. Enable MCP with mutation tools.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Two infrastructure features with safety verification. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: none | Blocked By: Wave 2

### Wave 4 — Quant Analytics + Export (8 tasks, max parallel)

> New implementation of quantitative analytics engines and export features. All independent.

- [x] 33. Implement Monte Carlo simulation (A1)

  **What to do**: Create `src/triple_hybrid_rag/compat/analytics/monte_carlo_enhanced.py` with 10K+ stochastic paths, probability distributions, confidence intervals. Add `/v1/analytics/monte-carlo/enhanced` route. Gate behind `rag_monte_carlo_enhanced_enabled` (default False). The existing `/v1/analytics/monte-carlo` route remains unchanged.

  **Must NOT do**: Modify or remove the existing monte_carlo.py module or its route.

  **Recommended Agent Profile**: Category: `deep` — Reason: Statistical simulation implementation. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 34. Implement Bayesian networks + do-calculus (A2)

  **What to do**: Enhance `src/triple_hybrid_rag/analytics/bayesian.py` with causal inference (do-calculus), counterfactuals, confounder identification. Add `/v1/analytics/causal/do-calculus` route. Gate behind `rag_bayesian_do_calculus_enabled`.

  **Must NOT do**: Remove existing bayesian.py functionality.

  **Recommended Agent Profile**: Category: `deep` — Reason: Causal inference implementation. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 35. Implement EVT tail risk (A4) + HMM regime detection (A5) + information theory (A6)

  **What to do**: Enhance existing analytics modules: `evt.py` with Generalized Pareto Distribution for black swans, `hmm.py` with 3-state model (Bull/Bear/Crisis), `information_theory.py` with Shannon entropy + KL divergence for agent disagreement. Add routes: `/v1/analytics/tail-risk/enhanced`, `/v1/analytics/regime/enhanced`, `/v1/analytics/info-metrics/enhanced`. Gate behind config flags.

  **Must NOT do**: Modify existing analytics routes or response shapes.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Multiple analytics enhancements following existing patterns. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 36. Implement Granger causality (A7) + copula models (A8) + game theory (A9) + network centrality (A3)

  **What to do**: Enhance: `time_series.py` with VAR + Granger causality temporal edge validation, `copula.py` with Clayton/Gumbel/Student-t time-varying tail dependence, `game_theory.py` with Nash equilibrium for strategic scenarios, `network_analytics.py` with betweenness/eigenvector/PageRank centrality + SIR contagion models. Add enhanced routes. Gate behind config flags.

  **Must NOT do**: Modify existing analytics routes.

  **Recommended Agent Profile**: Category: `deep` — Reason: Four advanced statistical implementations. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 37. Implement evidence chain confidence (A10) + Brier score calibration (A11)

  **What to do**: Create `src/triple_hybrid_rag/graph/evidence_chain_confidence.py` with per-hop decay computation, mathematical confidence from evidence chain. Create `src/triple_hybrid_rag/evaluation/brier_calibration.py` with per-agent Brier score computation, ±20% auto-correction guardrails, monthly evolution reports. Gate behind config flags.

  **Must NOT do**: Override existing evidence chain or evaluation logic.

  **Recommended Agent Profile**: Category: `deep` — Reason: Mathematical confidence and calibration. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 38. Implement general markdown vault export (A45)

  **What to do**: Create `src/triple_hybrid_rag/export/vault_export.py` with Obsidian-compatible frontmatter, wiki-links, preserved user edits. Export: document summaries, entity pages, relation pages, collection index, trace/eval reports, graph neighborhood snapshots. Gate behind `rag_vault_export_enabled`. Routes: `/v1/export/vault` and `thr export-vault`.

  **Must NOT do**: Remove existing code wiki export. Overwrite user vault.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Export system with multiple output formats. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 39. Implement vault linting (A46) + file-answer to vault (A47) + vault governance (A48)

  **What to do**: Enhance `src/triple_hybrid_rag/export/vault_lint.py` with broken link detection, stale content identification, structural issue checks. Add `src/triple_hybrid_rag/export/vault_governance.py` with AGENT_SCHEMA.md contract enforcement. Add `src/triple_hybrid_rag/ingestion/answer_to_corpus.py` for filing query answers back as vault notes. Gate behind config flags.

  **Must NOT do**: Remove existing vault functionality.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Vault management features. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

- [x] 40. Implement selective forgetting (A42) + index.md/log.md (A43) + file-back synthesis (A44)

  **What to do**: Create `src/triple_hybrid_rag/memory/selective_forgetting.py` with decay-based archiving protocol, algorithmic relevance decay, access pattern tracking. Enhance `src/triple_hybrid_rag/export/index_log.py` with `index.md` (one-line summaries, organized by category) and `log.md` (append-only audit trail, parseable with grep). Enable `rag_answer_corpus_enabled` with file-back synthesis (answers → wiki pages). Gate behind config flags.

  **Must NOT do**: Auto-delete any data — decay means flag, not delete.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Memory management patterns. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: none | Blocked By: Wave 3

### Wave 5 — Graph Governance (6 tasks, max parallel)

> Graph governance features from ProjectOracle and Ouroboros.

- [x] 41. Implement cascade re-evaluation (A12) + bi-temporal facts (A13)

  **What to do**: Create `src/triple_hybrid_rag/graph/cascade_reeval.py` with dependency graph traversal, confidence decay per hop. Extend `rag_claims`/`rag_relations` with bi-temporal columns: `t_valid` (real-world time) and `t_learned` (discovery time). Gate behind config flags.

  **Must NOT do**: Modify existing fact tables destructively. Use ADD COLUMN IF NOT EXISTS.

  **Recommended Agent Profile**: Category: `deep` — Reason: Graph dependency traversal + schema changes. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: none | Blocked By: Wave 4

- [x] 42. Implement temporal decay (A14) + event-sourced graph (A15) + write serialization (A22)

  **What to do**: Add temporal decay by information type: breaking news ~5h, market data ~24h, policy ~1w, structural ~1y. Implement event-sourced graph: append-only with FACT_ADDED→CONTESTED→OVERRIDDEN→EXPIRED→PINNED transitions. Add single-writer async queue for graph mutations. Gate behind config flags.

  **Must NOT do**: Convert existing graph writes to event-sourced — add as parallel path.

  **Recommended Agent Profile**: Category: `deep` — Reason: Event sourcing + temporal decay architecture. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: none | Blocked By: Wave 4

- [x] 43. Implement contradiction detection (A16) + investigation queue (A17)

  **What to do**: Add active contradiction detection during extraction, persisted follow-up topics with cooldown dedup, automatic lint integration. Gate behind config flags.

  **Must NOT do**: Auto-resolve contradictions. Override existing claim chain behavior.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Detection + queue infrastructure. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: none | Blocked By: Wave 4

- [x] 44. Implement TEXXR importance scoring (A18) + source credibility hierarchy (A19)

  **What to do**: Multi-signal scoring: Time recency + Entity relevance + Cross-source corroboration + Cross-layer impact + credibility. 7-tier source weights: government_data=1.0, wire_services=0.9, ..., unverified=0.1. Per-topic auto-adjustment. Gate behind config flags.

  **Must NOT do**: Change existing entity/relation scoring.

  **Recommended Agent Profile**: Category: `deep` — Reason: Multi-signal scoring algorithm. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: none | Blocked By: Wave 4

- [x] 45. Implement 5-layer hierarchical graph (A20) + Granger causality edge validation (A21)

  **What to do**: 5-layer architecture: Macro-Economic / Corporate-Market / Geopolitical / Elite Individual / Information-Media. Typed cross-layer edges (causes, enables, contradicts, correlates_with, funded_by). Continuous Granger causality validation: p>0.1→prune edge. Gate behind config flags.

  **Must NOT do**: Replace existing flat graph — add as optional layer view.

  **Recommended Agent Profile**: Category: `deep` — Reason: Hierarchical graph architecture. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: none | Blocked By: Wave 4

- [x] 46. Implement NetworkX traversals (A23)

  **What to do**: Add NetworkX-based graph traversal as alternative to SQL CTE. Cycle-safe simple-path parity. Config `rag_graph_traversal_backend` (default `sql`). Gate NetworkX behind optional dependency. Add tests comparing SQL vs NetworkX output parity.

  **Must NOT do**: Make NetworkX required. Remove SQL CTE traversal.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Alternative graph backend. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: none | Blocked By: Wave 4

### Wave 6 — Web Intelligence + Model Infrastructure (8 tasks, max parallel)

> Web search, external data ingestion, and model provider features.

- [x] 47. Implement web result fetching with Playwright (A34)

  **What to do**: Create `src/triple_hybrid_rag/web/fetcher.py` with Playwright for JS-rendered pages, readability-lxml for content extraction. Add `/v1/web/fetch` route. Gate behind `rag_web_fetch_enabled` (existing flag). Add SSRF protections.

  **Must NOT do**: Fetch without URL validation. Store unfiltered HTML.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Browser automation for web fetching. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 48. Implement GDELT (A35) + RSS feed (A36) + Bluesky Jetstream (A37) + prediction markets (A38) + institutional monitor (A39) + feed coordinator (A40)

  **What to do**: Six new ingestion sources, each as a provider implementing `FeedSource` protocol. GDELT: 15-min polling, CAMEO-coded events. RSS: fastfeedparser + trafilatura. Bluesky: WebSocket firehose, no auth. Prediction markets: Polymarket/Kalshi API. Institutional monitor: changedetection.io Docker+Playwright. Coordinator: unified scheduling. Gate each behind individual config flags. All default OFF.

  **Must NOT do**: Enable any feed source by default. Poll without rate limiting.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Multiple feed source implementations. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 49. Implement table-aware ingestion (A41)

  **What to do**: Enhance `src/triple_hybrid_rag/ingestion/table_aware.py` with table context summaries, structural preservation. Gate behind `rag_table_aware_ingestion_enabled`.

  **Must NOT do**: Break existing document ingestion.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Table extraction and context. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 50. Implement streaming chat SSE (A53)

  **What to do**: Create real-time SSE chat endpoint using existing `/v1/query/stream` infrastructure. Add chat-specific metadata (agent selection, conversation ID). Route: `/v1/chat/stream` (already partially exists). Verify against existing RagStudio SSE client.

  **Must NOT do**: Break existing query SSE stream.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: SSE streaming extension. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 51. Implement model variant swapping (A51)

  **What to do**: Add dashboard-managed model variant lifecycle: preflight→download→swap→rollback with drain periods. Gate behind `rag_model_variant_swapping_enabled`. Add `/v1/admin/models/swap` route.

  **Must NOT do**: Enable without admin role verification. Allow swap during active requests.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Model lifecycle management. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 52. Implement 2-tier LLM cost routing (A52)

  **What to do**: Create `src/triple_hybrid_rag/core/cost_router.py` routing cheap model (gpt-4o-mini) for NER/classification and expensive (gpt-4o) for reasoning. Batch API for 50% cost reduction. Gate behind `rag_cost_routing_enabled`.

  **Must NOT do**: Change existing LLM provider selection when disabled.

  **Recommended Agent Profile**: Category: `deep` — Reason: Cost optimization routing logic. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 53. Implement grammar-constrained LLM output (A55) + ProjectOracle integration (A56) + Docker runtime manager (A57)

  **What to do**: Add `StructuredOutputMixin` for JSON schema enforcement + retry prompts. Add `src/triple_hybrid_rag/integration/project_oracle.py` symbiotic reuse adapter. Add `src/triple_hybrid_rag/infrastructure/docker_runtime.py` with health/drain/resume container lifecycle. Gate all behind config flags.

  **Must NOT do**: Require Docker for basic operation. Auto-enable ProjectOracle integration.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Three infrastructure features. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

- [x] 54. Implement admin model setup dashboard (A54)

  **What to do**: Add `/v1/admin/model-setup` route with runtime overlay, validation, save/reset, audit trail, dedup jobs. Enhance AdminModelSetup.tsx frontend. Gate behind admin role.

  **Must NOT do**: Remove existing `/v1/admin/models` routes.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Admin dashboard enhancement. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: none | Blocked By: Wave 5

### Wave 7 — Agent Orchestration + Memory (8 tasks, max parallel)

> Agent systems and memory features from multiple sources.

- [x] 55. Implement structured tool registry (A25) + LangGraph checkpointing (A24)

  **What to do**: Create `src/triple_hybrid_rag/agents/tool_registry.py` with 36 tools in 5 categories, per-agent assignment matrix. Add LangGraph checkpointing for agent state persistence. Gate behind config flags.

  **Must NOT do**: Break existing tool_registry.py if it exists. Require LangGraph as hard dependency.

  **Recommended Agent Profile**: Category: `deep` — Reason: Agent tool architecture with checkpointing. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: Task 30 (Agentic RAG integration) | Blocked By: Wave 6

- [x] 56. Implement adversarial synthesis protocol (A26) + agent bias system (A27) + contrarian agent (A28)

  **What to do**: PRESENT→CHALLENGE→BRIDGE→SYNTHESIZE protocol. 2-layer hierarchical agent weights + auto-computed Brier scores. Mandatory devil's advocate agent, fixed weight 1.0. Gate behind config flags.

  **Must NOT do**: Auto-apply biases without human visibility.

  **Recommended Agent Profile**: Category: `deep` — Reason: Adversarial agent protocol design. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

- [x] 57. Implement multi-agent workforce (A29) + autonomous orchestration loop (A30)

  **What to do**: Parallel specialized agents (developer, search, document, multimodal). Orchestration loop: consume queue→plan→fetch→extract→write→detect gaps→queue follow-ups. Gate behind config flags.

  **Must NOT do**: Run orchestration loop without explicit enable.

  **Recommended Agent Profile**: Category: `deep` — Reason: Multi-agent coordination architecture. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

- [x] 58. Implement dual-platform execution (A31) + agent skill (A32) + structured output enforcement (A33)

  **What to do**: Parallel Twitter + Reddit execution. Hermes-compatible agent skill file (603 lines). Grammar-constrained JSON schema enforcement. Gate behind config flags.

  **Must NOT do**: Enable social platform integration without explicit keys.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Platform execution + agent skills. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

- [x] 59. Implement Zep Cloud integration (S15)

  **What to do**: Wire `src/triple_hybrid_rag/memory/zep_adapter.py` scaffold to real Zep Cloud API. Gate behind `rag_zep_enabled` (existing flag). Add parity characterization suite.

  **Must NOT do**: Require Zep API key for basic operation.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: External API integration. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

- [x] 60. Implement OCR quality validation (A49) + PDF rendering threshold refinement (A50)

  **What to do**: Add confidence scoring, table alignment checks, retry/fallback for OCR. Fine-grained per-page OCR triggering: char count <20 or non-alpha ratio >0.8. Gate behind config flags.

  **Must NOT do**: Change default OCR behavior.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: OCR quality improvements. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

- [x] 61. Implement dynamic centrality recomputation (A70)

  **What to do**: Trigger graph centrality recomputation after every major event (ingestion, fact promotion, claim status change). Gate behind config flag. Use Task 46 NetworkX integration.

  **Must NOT do**: Recomputation on every minor change — use event thresholds.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Event-triggered recomputation. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

- [x] 62. Implement all remaining scaffold wiring — BM25 (S1), code-aware ingestion (S2), PuppyGraph (S3), Neo4j (S4), Graphiti (S5), Mem0 (S6), memory compression (S7), SearXNG (S8), Brave (S9), Exa (S10), Langfuse (S11), Temporal (S12), web search (S13), Ollama (S14)

  **What to do**: Wire all 14 remaining SCAFFOLD features to real backends. Each: create/verify the adapter class → add config + capability registry → add readiness check → add test with fakes → mark lifecycle from SCAFFOLD_ONLY to IMPLEMENTED_GATED. These are all independent tasks internally but grouped to avoid excessive plan size.

  **Must NOT do**: Enable any scaffold feature by default. Require external API keys for tests.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Multiple backend wirings following same pattern. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 7 | Blocks: none | Blocked By: Wave 6

### Wave 8 — Developer Experience + UI (6 tasks, max parallel)

> Testing infrastructure, monitoring, and frontend pages.

- [x] 63. Implement VCR cassette testing (A65) + parity/migration testing (A66) + tool validation harness (A67)

  **What to do**: Add pytest-recording + vcrpy for deterministic HTTP/LLM tests. Add 1343-line Zep parity characterization suite. Add `tool_validator.py` validating tool schemas against OpenAI Responses API. Gate behind dev dependency groups.

  **Must NOT do**: Run VCR recording in CI without explicit opt-in.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Testing infrastructure. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 8 | Blocks: none | Blocked By: Wave 7

- [x] 64. Implement request ID middleware (A68) + Hermes agent skill (A69)

  **What to do**: Add RequestIdMiddleware: inject X-Request-ID, access logs, security headers, body size limits (10MB). Add `skills/triple-hybrid-rag/SKILL.md` Hermes-compatible skill file (603 lines). Gate request ID always-on. Skill file always available.

  **Must NOT do**: Log request bodies with secrets. Expose internal paths in headers.

  **Recommended Agent Profile**: Category: `quick` — Reason: Middleware + documentation. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 8 | Blocks: none | Blocked By: Wave 7

- [x] 65. Implement Prometheus metrics (A62) + GPU telemetry dashboard (A63)

  **What to do**: Add `/metrics` endpoint with duplicate_final_dropped counter, retrieval latency histograms, ingestion throughput gauges. Add GPU telemetry: real-time memory, utilization, request stats via SSE. Gate behind `rag_metrics_enabled` and `rag_gpu_telemetry_enabled` (existing flags, currently False).

  **Must NOT do**: Enable by default. Expose sensitive system metrics.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Monitoring infrastructure. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 8 | Blocks: none | Blocked By: Wave 7

- [x] 66. Implement multi-step wizard UI (A58) + history/replay UI (A59) + flow editor (A60) + bidirectional chat UI (A61) + HTMX dashboard full (A64)

  **What to do**: Five new dashboard pages using the PageRegistry pattern (Task 9). Wizard: upload→graph→configure→simulate→report steps. History: modal replay, route jumping. Flow editor: React Flow for pipeline builder. Chat: multi-agent chat with SSE. HTMX: full server-rendered dashboard partials. Each registered as dynamic page.

  **Must NOT do**: Remove any existing page. Change existing page behavior.

  **Recommended Agent Profile**: Category: `visual-engineering` — Reason: Multiple frontend pages with UX design. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 8 | Blocks: none | Blocked By: Wave 7

- [x] 67. Create ontology review dashboard page

  **What to do**: Add `OntologyReviewPanel` component using `/v1/ontology/suggestions` routes from Task 3. Features: list pending/approved/rejected suggestions, approve/reject individual suggestions, show allowed entity/relation types, manual induction trigger. Register as dynamic page.

  **Must NOT do**: Auto-approve. Bypass tenant isolation.

  **Recommended Agent Profile**: Category: `visual-engineering` — Reason: Dashboard page with ontology data. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 8 | Blocks: none | Blocked By: Wave 7, Task 3

- [x] 68. Create quant analytics + web intel dashboard pages

  **What to do**: Add `QuantAnalyticsPanel` dashboard page showing all enhanced analytics engines from Wave 4. Add `WebIntelPanel` showing feed sources, ingested items, and feed coordinator status from Wave 6. Each registered as dynamic page.

  **Must NOT do**: Remove existing AnalyticsPanel page. Duplicate existing analytics routes.

  **Recommended Agent Profile**: Category: `visual-engineering` — Reason: Analytics dashboard with data visualization. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 8 | Blocks: none | Blocked By: Wave 7

### Wave 9 — Research Frontier (4 tasks, feature-flagged, default OFF)

> 18 research techniques behind `rag_research_frontier_enabled` master flag. All default OFF.

- [x] 69. Implement ColPali-style visual retrieval (R1-R4)

  **What to do**: Bundle ColPali, Snappy, ColQwen3, PLAID backend as a single `VisualRetrievalProvider` implementing the retrieval provider contract. Treat document pages as images, patch-level late interaction, patch-to-region grounding. Gate behind `rag_visual_retrieval_enabled` (default False). Requires `rag_research_frontier_enabled=True`.

  **Must NOT do**: Replace text-based retrieval. Require GPU for basic operation.

  **Recommended Agent Profile**: Category: `ultrabrain` — Reason: Research-grade visual retrieval implementation. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 9 | Blocks: none | Blocked By: Wave 8

- [x] 70. Implement MI-RAG iterative + Speculative RAG + MegaRAG (R5-R8)

  **What to do**: Bundle MI-RAG (multimodal iterative retrieval loop), Speculative RAG (small LM drafts, large LM verifies), MegaRAG (multimodal KG per page), SPLATE (sparse late interaction). Each as pluggable strategy implementing existing retrieval strategy interface. Gate behind individual flags under master `rag_research_frontier_enabled`.

  **Must NOT do**: Change default retrieval strategy.

  **Recommended Agent Profile**: Category: `deep` — Reason: Research retrieval strategies. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 9 | Blocks: none | Blocked By: Wave 8

- [x] 71. Implement context denoising (R9-R11) + optical compression (R12-R14)

  **What to do**: Bundle Ms-PoE (multi-scale RoPE), SEAL (head-wise attention scaling), Conformal Context Filtering (statistical coverage guarantees). Bundle DeepSeek-OCR (optical compression, 7-20x token reduction), ST³ (visual token trimming), TVC (take-along visual conditioning). Each as optional LLM/deployment plugin. Gate behind individual flags.

  **Must NOT do**: Modify LLM weights directly. Require DeepSeek-OCR model for basic operation.

  **Recommended Agent Profile**: Category: `ultrabrain` — Reason: LLM-level modifications and compression. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 9 | Blocks: none | Blocked By: Wave 8

- [x] 72. Implement MMKG systems (R15-R18)

  **What to do**: Bundle VisGraphRAG (unified multimodal KG), mKG-RAG (question-aware MMKG retriever), MKGF (medical MMKG-RAG), Query-Driven Multimodal GraphRAG (dynamic per-query KG). Each as graph backend extension. Gate behind individual flags under master `rag_research_frontier_enabled`.

  **Must NOT do**: Replace existing SQL graph. Require external KG infrastructure.

  **Recommended Agent Profile**: Category: `deep` — Reason: Multimodal knowledge graph architecture. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 9 | Blocks: none | Blocked By: Wave 8

### Wave 10 — Karpathy Wiki Patterns (4 tasks)

> 6 architectural patterns from karpathy-knowledge research.

- [x] 73. Implement three-layer architecture (K1)

  **What to do**: Formalize `raw/` (immutable sources) → `wiki/` (LLM-generated, regeneratable) → `schema/` (governance rules) separation in the ingestion pipeline. Add `raw_layer` table tracking source immutability. Add `wiki_layer` for LLM-generated content with regeneration markers. Add `schema_layer` for governance rules. Gate behind `rag_three_layer_architecture_enabled`.

  **Must NOT do**: Force existing ingestion paths into this architecture.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Architecture restructuring. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 10 | Blocks: none | Blocked By: Wave 9

- [x] 74. Implement lint as first-class operation with orphan + concept-gap detection (K2)

  **What to do**: Enhance `thr lint` with: orphan page detection (nodes with no inbound links), concept-gap detection (frequently mentioned terms without dedicated pages), stale claim detection (superseded by newer sources), missing cross-reference detection. Output structured JSON. Gate always-on when `thr lint` is run.

  **Must NOT do**: Remove existing lint functionality. Auto-fix detected issues.

  **Recommended Agent Profile**: Category: `writing` — Reason: Lint rules and detection logic. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 10 | Blocks: none | Blocked By: Wave 9

- [x] 75. Implement file-back synthesis (K3) + rejection feedback loop (K6)

  **What to do**: Enable `rag_answer_corpus_enabled` by default. Add structured rejection feedback: human rejects agent-generated draft with HTML comment containing reasoning → agent recompiles incorporating feedback. Integrate with review queue. Add `thr recompile --feedback-id X` CLI.

  **Must NOT do**: Auto-file answers without user confirmation.

  **Recommended Agent Profile**: Category: `unspecified-high` — Reason: Feedback loop + content synthesis. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 10 | Blocks: none | Blocked By: Wave 9

- [x] 76. Implement QMD-style local hybrid search (K4) + behavioral schema file (K5)

  **What to do**: Add optional local embedded search using SQLite-vec for BM25 + vector + LLM reranking, all on-device. Create `AGENTS.md` v2 as behavioral schema (LLM agent behavior rules, not just operational commands). Gate search behind `rag_local_embedded_search_enabled`. Schema always available.

  **Must NOT do**: Replace Postgres search. Require local search for basic operation.

  **Recommended Agent Profile**: Category: `writing` — Reason: Documentation + optional local search. Skills: `[]`.

  **Parallelization**: Can Parallel: YES | Wave 10 | Blocks: none | Blocked By: Wave 9

- [x] 77. Run full end-to-end integration test suite

  **What to do**: Create `tests/test_end_to_end_completion.py` covering the full feature matrix: ingest document → extract entities → semantic chunk → promote facts → review → vote → query → get analytics → export vault. Verifies cross-feature integration. Run after all waves complete.

  **Must NOT do**: Require all 178 features enabled simultaneously — test one path at a time.

  **Recommended Agent Profile**: Category: `deep` — Reason: Cross-feature integration testing. Skills: `[]`.

  **Parallelization**: Can Parallel: NO | Wave 10 | Blocks: Final Wave | Blocked By: Waves 1-9

- [x] 78. Run Verify Between Layers gate on entire system + capture final baseline

  **What to do**: Run the full gate: `ruff check → ruff format --check → mypy → pytest → curl health → npm build`. Compare against baseline from Pre-Phase. Document any pre-existing failures that existed before this plan. Save all evidence to `.omo/evidence/final-gate/`.

  **Must NOT do**: Fix pre-existing failures outside this plan's scope — document them instead.

  **Recommended Agent Profile**: Category: `quick` — Reason: Gate execution and evidence capture. Skills: `[]`.

  **Parallelization**: Can Parallel: NO | Wave 10 | Blocks: Final Wave | Blocked By: Task 77

---

## Final Verification Wave (MANDATORY — after ALL implementation)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results and get explicit user "okay" before completing.

- [x] F1. **Plan Compliance Audit** — `oracle`
  For every Must Have: verify implementation exists. For every Must NOT Have: search codebase for forbidden patterns. Compare baseline snapshot with final state. Output: Must Have [N/N] | Must NOT Have [N/N] | VERDICT.

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run full verify-between-layers gate. Compare passing test count to baseline. Output: Lint [PASS/FAIL] | Build [PASS/FAIL] | Tests [N pass/baseline N] | VERDICT.

- [x] F3. **Real Manual QA** — `unspecified-high` (+ `playwright-cli`)
  Walk every dashboard page. Execute every QA scenario. Test cross-feature integration. Output: Scenarios [N/N pass] | Integration [N/N] | VERDICT.

- [x] F4. **Scope Fidelity Check** — `deep`
  Verify 178 features implemented. Verify no deletions. Check every Must NOT Have. Output: Tasks [N/N compliant] | Deletions [CLEAN] | VERDICT.

---

## Commit Strategy

- Commit after each wave passes the Verify Between Layers gate.
- Never commit secrets, `.env`, generated cert keys, or large binary files.
- Use descriptive commit messages: `feat(wave-N): description`.

---

## Success Criteria

### Verification Commands

```bash
# Full gate — run after every wave
uv run ruff check src/ tests/ dashboard/backend/
uv run mypy src/
uv run pytest --tb=short -q
curl -s http://localhost:8009/api/health | jq -e '.status == "ok"'
cd dashboard/frontend && npm run build
```

### Final Checklist
- [x] All 178 features have capability registry entries
- [x] All Verify Between Layers gates passed
- [x] Passing test count >= baseline count
- [x] Zero deletions from existing routes, tables, pages, config fields
- [x] All new routes return degraded (not 500) without API keys
- [x] F1-F4 all APPROVE and user gives explicit "okay"
