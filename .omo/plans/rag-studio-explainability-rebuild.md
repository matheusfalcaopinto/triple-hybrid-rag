# RAG Studio Explainability Rebuild

## TL;DR

> **Quick Summary**: Rebuild the RAG Studio dashboard page to surface the structured evidence, citations, graph paths, and trace data that the `/v1/query` backend already returns — replacing the missing explainability UI (raw JSON was deleted, never replaced) with proper structured components as designed in Plan #2 Tasks 21+50. Critical discovery: the backend was always ready; the frontend types just refused to read the data.
>
> **Deliverables**:
> - Feature Ledger #123 corrected from DONE (fraudulent) to PARTIAL
> - SSE fallback fixed to preserve explainability data (was silently stripped)
> - Frontend `RetrievalResponse` type augmented with 8 missing fields from `/v1/query` response
> - 5 new structured React components (EvidenceCard, CitationPanel, GraphPathSummary, TraceDetailPanel, RedactedText)
> - 1 shared utility (formatScore) — unified across QueryInterface + RagStudio
> - Citation click → evidence highlight interactivity
> - Trace drilldown wired to existing `/v1/traces/{trace_id}` endpoint
> - Edge case handling: concurrent fetches, dangling citations, large payloads, SSE race conditions
> - Tests-after: Vitest component tests + Playwright E2E + agent-executed QA
> - Zero new backend endpoints (reuse existing `/v1/query`, `/v1/traces/{id}`, `/api/provenance/claims/{id}/evidence`)
>
> **Estimated Effort**: Medium
> **Parallel Execution**: YES — 4 waves (0→1→2→3) + final verification
> **Critical Path**: Wave 0 (types+fallback fix) → Wave 1 (components) → Wave 2 (integration+edge cases) → Wave 3 (E2E+docs) → Final Verification

---

## Context

### Original Request
Reimplement the 9 RAG Studio explainability features that were designed in Plan #2 (`web-server-real-implementation.md`) Tasks 21+50 but never delivered. The current `RagStudio.tsx` renders raw JSON for evidence, graph paths, and trace detail — the `WEB_SERVER_IMPLEMENTATION_LEDGER` correctly classifies lines 145-255 as "placeholder frontend."

### Interview Summary
**Key Discussions**:
- Full-stack scope: backend endpoint upgrades + frontend component rebuild
- QueryInterface and RAG Studio kept as separate pages (no merge)
- Tests-after + Agent QA strategy
- Learn from past bugs: Plan #3 score propagation (missing vs zero scores), Plan #5 stubs (always wire end-to-end), recovery plan config/schema ordering

**Research Findings**:
- **Critical discovery**: The backend `/v1/query` response (line 4979-5031) ALREADY includes `evidence`, `citations`, `cited_labels`, `source_spans`, `graph_paths`, and `trace_id` — the frontend types and component just don't use them
- `_extract_graph_paths()` returns a structured list of dicts from retrieval metadata
- Citations are a list of dicts with `label`, `quoted_text`, `evidence_links`
- `GET /v1/traces/{trace_id}` already exists at line 6890 — ready for drilldown
- The legacy `/api/retrieve` endpoint's `_canonical_to_legacy_retrieve()` strips these fields (QueryInterface only — out of scope)
- Frontend `RetrievalResponse` type (types/index.ts:63-68, useApi.ts:97-110) lacks all these fields

### Metis Review
**Identified Gaps** (addressed):
- **CRITICAL: Feature Ledger #123 is incorrectly marked DONE** — The feature was never completed. Must be corrected to PARTIAL before work begins (added as Task 0).
- **CRITICAL: SSE fallback strips explainability data** — When SSE fails, the fallback calls `/api/retrieve` which uses `_canonical_to_legacy_retrieve()` and drops evidence/citations/graph_paths/trace_id. Fix: fall back to `/v1/query` POST instead (added as Task 5).
- **CRITICAL: Raw JSON was deleted, not replaced** — Current RagStudio.tsx shows ZERO evidence/graph/trace content. The placeholder was removed without replacement. Users see nothing.
- **FIXED: `rag_answer_streaming_enabled` already exists** at config.py — No new config field needed. Task 2 repurposed to verification + frontend wiring.
- **FOUND: ClaimEvidencePage.tsx has reusable patterns** — Existing evidence/citation rendering with structured tabs, confidence badges, quote blocks — rebuild can compose these primitives.
- **FOUND: Backend `/v1/query` returns 20+ fields** — Frontend `RetrievalResponse` type declares only 7. Gap is type augmentation, not backend work.
- **EDGE CASES**: Added handling for dangling citations, concurrent trace fetches, large response payloads, graph-disabled state, mismatched search_results vs results, tenant switching, SSE race conditions.

---

## Work Objectives

### Core Objective
Replace the raw JSON "placeholder frontend" inspectors in `RagStudio.tsx` with structured, interactive components that surface the evidence, citations, graph paths, and trace data already present in the `/v1/query` API response.

### Concrete Deliverables
1. Updated frontend types: `RetrievalResponse` gains `evidence`, `citations`, `cited_labels`, `source_spans`, `graph_paths`, `trace_id`, `answer`, `answer_provider` fields
2. `EvidenceCard` component: renders evidence items with labels, claim IDs, source refs, snippets, scores, status badges
3. `CitationPanel` component: clickable citation labels that highlight linked evidence/spans
4. `GraphPathSummary` component: structured graph traversal paths with entity/relation labels
5. `TraceDetailPanel` component: drilldown from trace_id to full trace via `/v1/traces/{trace_id}`
6. `RedactedText` utility: escapes and sanitizes citation/evidence/trace text before rendering
7. Consistent `formatScore()` resolver in a shared utility, used by both QueryInterface and RagStudio
8. `rag_answer_streaming_enabled` config flag wired to frontend (already exists, default `false`)
9. `RagStudio.tsx` refactored: structured inspectors replace lines 145-255 raw JSON blocks

### Definition of Done
- [~] `cd dashboard/frontend && npm run build` passes (no type errors)
- [~] `cd dashboard/frontend && npx vitest run` — all new component tests pass
- [~] `uv run ruff check src/triple_hybrid_rag/config.py` passes (new config field)
- [~] Playwright: RAG Studio page shows structured evidence cards, not raw JSON
- [~] Playwright: Clicking a citation label scrolls to/highlights the linked evidence
- [~] Playwright: Trace drilldown opens `/v1/traces/{trace_id}` detail panel
- [~] Playwright: Graph paths show entity→relation→entity chain, not raw JSON
- [~] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; assert hasattr(RAGConfig(), 'rag_answer_streaming_enabled')"` passes
- [~] QueryInterface and RagStudio produce identical score displays for same data
- [~] All rendered text in evidence/citation/trace panels is escaped (no XSS via raw innerHTML)

### Must Have
- Structured evidence cards with label, claim ID, source ref, snippet, score, status badge
- Clickable citations that link to evidence display
- Graph path summaries as entity→relation→entity chains
- Trace detail drilldown via existing `/v1/traces/{trace_id}` endpoint
- Text escaping/redaction on all evidence/citation/trace renderings
- Consistent score formatting across both query pages
- `rag_answer_streaming_enabled` config flag
- Backward compatibility: existing API consumers not broken

### Must NOT Have (Guardrails)
- Do NOT merge QueryInterface and RagStudio (decision: keep separate)
- Do NOT add new backend endpoints unless absolutely necessary (reuse existing `/v1/traces/`, `/v1/query`)
- Do NOT change the `/v1/query` response shape (already has all fields — just add to frontend types)
- Do NOT break the SSE streaming fallback (RagStudio must still fall back to `useRetrieval()` if streaming fails)
- Do NOT remove the legacy `/api/retrieve` endpoint (QueryInterface still uses it)
- Do NOT add new dependencies to `package.json` or `pyproject.toml`
- Do NOT render raw HTML/JSON as primary UI (structured components only; raw data in collapsed debug/details)
- Do NOT skip redaction: all citation/evidence/trace text must be escaped

### Lessons from Past Bugs (Design Constraints)
- **Plan #3 score bug**: Missing scores (`null`/`undefined`) must display as `—`, not as `0.0000`. Legitimate zero scores must display as `0.0000`.
- **Plan #3 retrieval-only**: `generation_status: 'not_run'` must show explicit "Generation not run / retrieval only" copy, not generic "No answer."
- **Plan #5 stubs**: Every frontend feature must have a real working backend. No mock/stub endpoints.
- **Recovery plan**: Config fields before endpoints. Schema before queries. Idempotent migrations.
- **Tenant isolation**: All trace/evidence queries must pass `X-Tenant-ID` header.

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — all verification is agent-executed.

### Test Decision
- **Infrastructure exists**: YES (Vitest for React components, Playwright for E2E, pytest for backend)
- **Automated tests**: Tests-after
- **Framework**: Vitest (component tests), Playwright (browser E2E), pytest (config field test)

### QA Policy
Every task MUST include agent-executed QA scenarios. Evidence saved to `.omo/evidence/task-{N}-{scenario-slug}.{ext}`.

- **Frontend/UI**: Use Playwright — navigate, interact, assert DOM, screenshot
- **API/Backend**: Use Bash (curl) — send requests, assert status + response fields
- **Type/Config**: Use Bash (uv run python, npm run build) — compile/typecheck/validate

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 0 (Pre-Flight — data pipeline fixes, MUST complete first):
├── Task 0: Correct Feature Ledger #123 from DONE to PARTIAL [quick]
├── Task 1: Update frontend types (RetrievalResponse + new type interfaces) [quick]
├── Task 2: Verify rag_answer_streaming_enabled exists + wire frontend [quick]
├── Task 3: Build shared formatScore() utility [quick]
├── Task 4: Build RedactedText escape utility [quick]
└── Task 5: Fix SSE fallback to preserve explainability data [quick]

Wave 1 (Components — MAX PARALLEL after Wave 0):
├── Task 6: EvidenceCard component [visual-engineering]
├── Task 7: CitationPanel component with click-to-highlight [visual-engineering]
├── Task 8: GraphPathSummary component [visual-engineering]
├── Task 9: TraceDetailPanel component (fetches /v1/traces/{id}) [visual-engineering]
├── Task 10: RAG Studio answer section refactor (structured, not raw) [visual-engineering]
└── Task 11: Component unit tests (Vitest) [quick]

Wave 2 (Integration — wire into RagStudio):
├── Task 12: Wire EvidenceCard + CitationPanel into RagStudio.tsx [visual-engineering]
├── Task 13: Wire GraphPathSummary into RagStudio.tsx [visual-engineering]
├── Task 14: Wire TraceDetailPanel into RagStudio.tsx [visual-engineering]
├── Task 15: Apply RedactedText to all rendered fields in RagStudio [quick]
├── Task 16: Apply shared formatScore to both QueryInterface and RagStudio [quick]
└── Task 17: Handle edge cases (concurrent fetches, dangling citations, large payloads) [deep]

Wave 3 (QA + Polish):
├── Task 18: Playwright E2E: structured evidence + citation interaction [visual-engineering]
├── Task 19: Playwright E2E: graph path + trace drilldown [visual-engineering]
├── Task 20: Playwright E2E: score consistency between QueryInterface and RagStudio [visual-engineering]
├── Task 21: Lint + typecheck + build verification [quick]
├── Task 22: Update docs (WEB_SERVER_IMPLEMENTATION_LEDGER, FEATURE_LEDGER) [writing]
└── Task 23: Verify no regressions in QueryInterface, ClaimEvidencePage, or SSE streaming [quick]

Wave FINAL (after ALL tasks):
├── F1: Plan Compliance Audit (oracle)
├── F2: Code Quality Review (unspecified-high)
├── F3: Real Manual QA (unspecified-high + playwright)
└── F4: Scope Fidelity Check (deep)
```

---

## TODOs

- [x] 0. Correct Feature Ledger entry #123 from DONE to PARTIAL

  **What to do**: Edit `docs/FEATURE_LEDGER.md` line 133. Change `"matrix_status":"DONE"` to `"matrix_status":"PARTIAL"` and update `"effort":"None"` to `"effort":"Medium"` with a note referencing this rebuild plan. This is a governance integrity prerequisite — capability lifecycle gates that check the ledger must not falsely pass this feature. Also update `docs/RESEARCH_ADOPTION_MATRIX.md` row 123 to match.

  **Must NOT do**: Do NOT change feature IDs, dependencies, or category. Do NOT remove the entry.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Two-line field update in existing JSON/YAML block.
  - **Skills**: `[]`

  **Parallelization**: Wave 0 | Blocks: None (all subsequent tasks can proceed, but this must be done before F1 audit) | Blocked By: None

  **References**:
  - Feature ledger: `docs/FEATURE_LEDGER.md:133` — entry #123
  - Adoption matrix: `docs/RESEARCH_ADOPTION_MATRIX.md:226` — row 123
  - Evidence this is PARTIAL: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:43-47, 110-114` — "placeholder frontend"

  **Acceptance Criteria**:
  - [ ] `docs/FEATURE_LEDGER.md` entry #123 shows `"matrix_status":"PARTIAL"`
  - [ ] `docs/RESEARCH_ADOPTION_MATRIX.md` row 123 shows PARTIAL
  - [ ] JSON block in FEATURE_LEDGER.md is still valid (no syntax errors)

  **QA Scenarios**:
  ```
  Scenario: Feature ledger JSON is valid after edit
    Tool: Bash
    Steps: python3 -c "import json; content=open('docs/FEATURE_LEDGER.md').read(); json.loads(content.split('\`\`\`')[1]); print('valid')"
    Expected: Prints 'valid'; entry 123 shows PARTIAL
    Evidence: .omo/evidence/task-0-ledger-valid.txt
  ```

  **Commit**: NO (grouped with Wave 0)

- [x] 1. Update frontend types to include explainability fields

  **What to do**: Extend the `RetrievalResponse` interface in both `dashboard/frontend/src/types/index.ts` and `dashboard/frontend/src/hooks/useApi.ts` to include the fields that `/v1/query` already returns but are not typed. Add these fields:
  - `evidence: Record<string, unknown>` — structured evidence dict from retrieval metadata
  - `citations: Citation[]` — list of citation objects with `label`, `quoted_text`, `evidence_links`
  - `cited_labels: string[]` — list of citation label strings
  - `source_spans: Record<string, unknown>` — source span metadata
  - `graph_paths: GraphPath[]` — structured graph traversal paths
  - `trace_id: string` — unique trace identifier for drilldown
  - `answer: string` — generated answer text (already in API, not in type)
  - `answer_provider: Record<string, unknown> | null` — provider info dict

  Define new type interfaces: `Citation`, `GraphPath` (with `entities`, `relations`, `paths` fields), `EvidenceItem`. Make all new fields optional (`?`) to maintain backward compatibility with the legacy `/api/retrieve` response which doesn't include them.

  **Must NOT do**: Do NOT remove existing fields. Do NOT break the `SearchResult` type. Do NOT change the `RetrievalResponse` shape from the API — only add type definitions for fields that already exist in the response.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Type definition addition with clear field specs from backend response.
  - **Skills**: `[]`

  **Parallelization**: Wave 0 | Blocks: 6-10, 12-17 | Blocked By: None

  **References**:
  - Backend response shape: `dashboard/backend/main.py:4979-5031` — every field in `body` dict
  - Current types: `dashboard/frontend/src/types/index.ts:63-68` — `RetrievalResponse`
  - Current types: `dashboard/frontend/src/hooks/useApi.ts:97-110` — `RetrievalResponse` (duplicated)
  - Citation helper: `dashboard/backend/main.py:4664-4665` — `_known_citation_labels()` shows citation shape
  - Graph path helper: `dashboard/backend/main.py:4652-4661` — `_extract_graph_paths()` shows graph_path shape

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run build` passes (no type errors from new fields being optional)
  - [ ] `RetrievalResponse` in both files has all 8 new fields typed
  - [ ] `Citation`, `GraphPath`, `EvidenceItem` interfaces defined and exported

  **QA Scenarios**:
  ```
  Scenario: TypeScript compilation accepts new optional fields
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npx tsc --noEmit`
    Expected: Exit 0; no type errors related to RetrievalResponse
    Evidence: .omo/evidence/task-1-types-build.txt

  Scenario: New types are importable
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npx vitest run --reporter=verbose 2>&1 | head -20`
    Expected: Test runner starts without import errors
    Evidence: .omo/evidence/task-1-vitest-import.txt
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 2. Verify rag_answer_streaming_enabled config flag and wire to frontend

  **What to do**: The `rag_answer_streaming_enabled` flag ALREADY EXISTS at `src/triple_hybrid_rag/config.py` (default `False`). No backend work needed. Instead:
  - Verify the flag is accessible: `uv run python -c "from triple_hybrid_rag.config import RAGConfig; print(RAGConfig().rag_answer_streaming_enabled)"`
  - Verify `.env.example` has `RAG_ANSWER_STREAMING_ENABLED=false` entry — if missing, add it
  - In `RagStudio.tsx`, read the flag from the config context (use `useConfig()` hook or pass via props)
  - When `false`: skip SSE streaming entirely, call `useRetrieval()` directly (but use `/v1/query` POST per Task 5 fix, not `/api/retrieve`)
  - When `true` (after user enables): current behavior — try SSE, fall back to `/v1/query` POST
  - Add a small indicator in the RAG Studio UI header: "Streaming: ON/OFF" based on the flag value

  **Must NOT do**: Do NOT add the field to config.py (already exists). Do NOT change the default from False to True — let users opt in. Do NOT add a UI toggle to change the config at runtime — read-only display only.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Verification + conditional branch based on existing config.
  - **Skills**: `[]`

  **Parallelization**: Wave 0 | Blocks: 12-17 | Blocked By: None

  **References**:
  - Existing config: `src/triple_hybrid_rag/config.py` — `rag_answer_streaming_enabled`
  - Config hook: `dashboard/frontend/src/hooks/useApi.ts:540-603` — `useConfig()`
  - SSE logic: `dashboard/frontend/src/components/RagStudio.tsx:84-149` — `handleSubmit`

  **Acceptance Criteria**:
  - [ ] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; assert hasattr(RAGConfig(), 'rag_answer_streaming_enabled')"` exits 0
  - [ ] `.env.example` contains `RAG_ANSWER_STREAMING_ENABLED=false`
  - [ ] When flag is `false`, no `EventSource` is created; query uses `/v1/query` POST directly
  - [ ] When flag is `true`, current SSE-then-fallback-to-POST behavior works
  - [ ] "Streaming: ON/OFF" indicator visible in RAG Studio header
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Streaming disabled skips EventSource
    Tool: Playwright
    Steps: Set flag=false in config response; submit query in RAG Studio
    Expected: No EventSource connection attempt; results load via POST; "Streaming: OFF" visible
    Evidence: .omo/evidence/task-2-streaming-off.png

  Scenario: Streaming enabled works with POST fallback
    Tool: Playwright
    Steps: Set flag=true; submit query; mock SSE failure
    Expected: Falls back to /v1/query POST (not /api/retrieve); explainability data preserved
    Evidence: .omo/evidence/task-2-streaming-fallback.png
  ```

  **Commit**: NO (grouped with Wave 0)

- [x] 3. Build shared `formatScore()` utility

  **What to do**: Create a new file `dashboard/frontend/src/utils/formatScore.ts` that exports a single `formatScore(score: number | undefined | null): string` function. The function must:
  - Return `'—'` (em dash) when `score === undefined || score === null`
  - Return `score.toFixed(4)` when score is a valid number (including `0`, `0.0`, etc.)
  - Never fall back to another score source (the fallback logic belongs in the caller, not the formatter)

  Then update BOTH `QueryInterface.tsx` (line 32-35) and `RagStudio.tsx` (line 155-158) to import and use this shared utility instead of their inline `formatScore` functions. This fixes the Plan #3 defect where the two components had different score resolution logic.

  **Must NOT do**: Do NOT add fallback logic inside `formatScore` — it's a pure formatter. Do NOT change how `QueryInterface` resolves which score to display (that's separate logic). Do NOT remove the `rerank_score` fallback in RagStudio's `normalizeSearchResult` — only unify the display formatting.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Extract shared utility, simple refactor.
  - **Skills**: `[]`

  **Parallelization**: Wave 0 | Blocks: 16 | Blocked By: None

  **References**:
  - Current QueryInterface formatter: `dashboard/frontend/src/components/QueryInterface.tsx:32-35`
  - Current RagStudio formatter: `dashboard/frontend/src/components/RagStudio.tsx:155-158`
  - Plan #3 defect: `dashboard/backend/tests/test_query_answer_synthesis.py` — score propagation contract

  **Acceptance Criteria**:
  - [ ] `formatScore(undefined)` returns `'—'`
  - [ ] `formatScore(null)` returns `'—'`
  - [ ] `formatScore(0)` returns `'0.0000'`
  - [ ] `formatScore(0.42)` returns `'0.4200'`
  - [ ] `formatScore(0.8123)` returns `'0.8123'`
  - [ ] Both `QueryInterface.tsx` and `RagStudio.tsx` import from `../utils/formatScore`
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Zero score renders as 0.0000 not em dash
    Tool: Playwright
    Preconditions: Mock /v1/query with result where all scores are 0
    Steps: Submit a query in both Query Interface and RAG Studio
    Expected: Score columns show '0.0000', NOT '—'. Rerank shows '—' if missing.
    Evidence: .omo/evidence/task-3-zero-score.png

  Scenario: Missing score renders as em dash
    Tool: Playwright
    Steps: Mock result with rerank_score=null; verify display
    Expected: Rerank column shows '—', not '0.0000'
    Evidence: .omo/evidence/task-3-missing-score.png
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 4. Build `RedactedText` escape utility and component

  **What to do**: Create `dashboard/frontend/src/utils/redact.ts` with a `redactText(text: string): string` function that:
  - Escapes HTML entities (`<`, `>`, `&`, `"`, `'`) to prevent XSS
  - Redacts common secret patterns: API keys (`sk-*`, `jina_*`), bearer tokens, connection strings with passwords
  - Preserves newlines as `<br>` only after escaping
  - Returns `'(redacted)'` for strings that were fully redacted

  Create `dashboard/frontend/src/components/RedactedText.tsx` — a simple React component that wraps `redactText()` and renders via `dangerouslySetInnerHTML` (safe because text is already escaped). Accept `text: string` and optional `maxLength?: number` (truncate with ellipsis).

  **Must NOT do**: Do NOT use regex that matches legitimate text. Do NOT render unescaped user content. Do NOT strip content silently — redacted content should show `[redacted]` placeholder.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Well-defined text processing utility with clear rules.
  - **Skills**: `[]`

  **Parallelization**: Wave 0 | Blocks: 15 | Blocked By: None

  **References**:
  - Security requirement: Plan #2 Task 50 AC — "Citation/evidence/trace text is escaped and redacted"
  - Existing redaction pattern: `dashboard/backend/main.py` — `_redact_comment()` in feedback endpoint
  - XSS prevention: OWASP XSS Prevention Cheat Sheet — entity escaping

  **Acceptance Criteria**:
  - [ ] `redactText('<script>alert(1)</script>')` returns `'&lt;script&gt;alert(1)&lt;/script&gt;'`
  - [ ] `redactText('key: sk-test-secret-123')` contains `[redacted]`
  - [ ] `redactText('Normal text with nothing secret')` returns unchanged (but escaped)
  - [ ] `redactText('Line 1\nLine 2')` contains `<br>` after entity escaping
  - [ ] `RedactedText` component renders without React warnings
  - [ ] Vitest: `redactText` unit tests pass (3+ test cases)

  **QA Scenarios**:
  ```
  Scenario: XSS payload is escaped
    Tool: Vitest
    Steps: Run `npx vitest run src/utils/redact.test.ts`
    Expected: Test asserts `<img onerror=...>` is fully escaped; no raw HTML passes through
    Evidence: .omo/evidence/task-4-xss-escaped.txt

  Scenario: API key pattern is redacted
    Tool: Vitest
    Steps: Test `redactText('Authorization: Bearer sk-abc123')`
    Expected: Returns string containing `[redacted]` and NOT containing `sk-abc123`
    Evidence: .omo/evidence/task-4-key-redacted.txt
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 5. Fix SSE fallback to preserve explainability data

  **What to do**: The current `RagStudio.tsx` `fallbackToRetrieval()` function (line 75-82) calls `useRetrieval().query()` which POSTs to `/api/retrieve`. The `/api/retrieve` endpoint wraps the response through `_canonical_to_legacy_retrieve()` (line 5047) which STRIPS evidence, citations, graph_paths, trace_id, and source_spans. This means when SSE fails, all explainability data is silently lost.

  Fix: Change the fallback to call `/v1/query` POST directly (using `fetchApi` from `useApi.ts`) instead of `useRetrieval().query()`. The `/v1/query` endpoint returns the full rich response at line 4979-5031. Alternatively, create a new hook `useCanonicalQuery()` that wraps `/v1/query` POST and use that for both the fallback and when `rag_answer_streaming_enabled=false`.

  **Must NOT do**: Do NOT change the `/api/retrieve` endpoint — it serves QueryInterface. Do NOT break the existing SSE flow. Do NOT change the response format of `/v1/query`.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Change fallback target endpoint, maintain same response shape.
  - **Skills**: `[]`

  **Parallelization**: Wave 0 | Blocks: 6-10, 12-17 (all explainability features depend on data being preserved) | Blocked By: 1 (types must be updated first)

  **References**:
  - Current fallback: `dashboard/frontend/src/components/RagStudio.tsx:75-82`
  - Legacy strip: `dashboard/backend/main.py:5047-5078` — `_canonical_to_legacy_retrieve()`
  - Rich response: `dashboard/backend/main.py:4979-5031` — `/v1/query` body dict
  - Fetch utility: `dashboard/frontend/src/hooks/useApi.ts:257-278` — `fetchApi<T>()`
  - API base: `dashboard/frontend/src/hooks/apiUtils.ts:28-29` — `V1_BASE`

  **Acceptance Criteria**:
  - [ ] When SSE fails, fallback calls `/v1/query` POST (not `/api/retrieve`)
  - [ ] Fallback response includes `evidence`, `citations`, `graph_paths`, `trace_id`, `source_spans`
  - [ ] Existing QueryInterface (which uses `/api/retrieve`) is unaffected
  - [ ] `cd dashboard/frontend && npm run build` passes
  - [ ] Vitest: fallback response shape test passes

  **QA Scenarios**:
  ```
  Scenario: SSE failure preserves explainability data via POST fallback
    Tool: Playwright
    Steps: Mock SSE endpoint to return error; submit query; verify fallback executes
    Expected: Response has evidence, citations, graph_paths, trace_id; NOT stripped
    Evidence: .omo/evidence/task-5-fallback-preserves-data.json

  Scenario: Direct POST (streaming disabled) preserves explainability
    Tool: Bash
    Steps: Set rag_answer_streaming_enabled=false; curl POST /v1/query with test query
    Expected: Response includes all 20+ fields; evidence/citations present
    Evidence: .omo/evidence/task-5-direct-post.json
  ```

  **Commit**: NO (grouped with Wave 0)

- [x] 6. Build `EvidenceCard` component

  **What to do**: Create `dashboard/frontend/src/components/EvidenceCard.tsx` — a structured card component that renders a single evidence item from the API response. Design per Plan #2 Task 50 spec:
  - **Header**: Evidence label (e.g., "E1"), claim ID badge, status badge (verified/unverified/pending)
  - **Body**: Source document reference, snippet text (truncated to 300 chars with expand), confidence score bar
  - **Footer**: Source span info (page/char range), created date
  - Use `RedactedText` component for all text content
  - Raw JSON hidden behind a collapsed `<details>` debug toggle (not primary UI)
  - Accept props: `evidence: EvidenceItem`, `highlighted?: boolean`, `onClick?: () => void`

  **Must NOT do**: Do NOT render raw JSON as primary UI. Do NOT skip redaction. Do NOT use inline styles — use existing CSS classes (`card`, `card-header`, `badge`, etc.).

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: New UI component with structured layout, badges, and interactive elements.
  - **Skills**: `[]`

  **Parallelization**: Wave 1 | Blocks: 12 | Blocked By: 1, 3, 4, 5

  **References**:
  - Evidence data shape: `dashboard/backend/main.py:4991` — `metadata.get("evidence", {})`
  - Citation-to-evidence linking: `dashboard/backend/main.py:4664-4665` — citation labels
  - Plan #2 Task 50 spec: structured cards with labels, claim IDs, source refs, snippets, scores, status badges
  - Existing card pattern: `dashboard/frontend/src/components/RagStudio.tsx:284-356` — result cards
  - CSS classes: `dashboard/frontend/src/index.css` — `.card`, `.card-header`, `.badge`, `.badge-success`

  **Acceptance Criteria**:
  - [ ] Component renders without crashing when `evidence` is empty/undefined
  - [ ] Component renders evidence label, source ref, snippet, confidence, status badge
  - [ ] Raw JSON is inside `<details><summary>Debug</summary>` only
  - [ ] All text rendered through `RedactedText`
  - [ ] `highlighted` prop applies a visual highlight (border or background change)
  - [ ] Vitest: component renders with mock evidence data

  **QA Scenarios**:
  ```
  Scenario: Evidence card displays structured data
    Tool: Playwright
    Steps: Mock /v1/query with evidence containing label="E1", source="doc-123", snippet, confidence=0.85
    Expected: Card shows "E1", "doc-123", snippet text, 85% confidence bar; no raw JSON visible
    Evidence: .omo/evidence/task-6-evidence-card.png

  Scenario: Empty evidence shows graceful empty state
    Tool: Playwright
    Steps: Mock /v1/query with evidence={}
    Expected: "No evidence available" message or empty section; no crash
    Evidence: .omo/evidence/task-6-evidence-empty.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 7. Build `CitationPanel` component with click-to-highlight

  **What to do**: Create `dashboard/frontend/src/components/CitationPanel.tsx` — renders the citation list from the API response with click-to-highlight interactivity:
  - **Citation list**: Each citation renders as a clickable chip/badge showing its `label` (e.g., `[c1]`)
  - **Active citation detail**: When clicked, expands to show `quoted_text`, linked evidence IDs, confidence
  - **Highlight mechanism**: Clicking a citation emits an `onCitationClick(citationLabel)` callback; the parent (`RagStudio`) uses this to scroll to/highlight the matching `EvidenceCard`
  - **"No citations" state**: Shows "No citations available for this query"
  - Accept props: `citations: Citation[]`, `citedLabels: string[]`, `activeCitation?: string`, `onCitationClick: (label: string) => void`

  **Must NOT do**: Do NOT use `window.find()` or text search for highlighting — use structured citation→evidence ID mapping. Do NOT render citations as raw `<pre>` JSON.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Interactive component with click handlers, expand/collapse, and parent communication.
  - **Skills**: `[]`

  **Parallelization**: Wave 1 | Blocks: 12 | Blocked By: 1, 3, 4, 5

  **References**:
  - Citation data shape: `dashboard/backend/main.py:4960` — `citations` list
  - Citation labels: `dashboard/backend/main.py:4664-4665` — `_known_citation_labels()`
  - Plan #2 Task 21 QA: "Citation click highlights evidence/source span"
  - Existing badge pattern: `dashboard/frontend/src/components/RagStudio.tsx:217-219` — status badges

  **Acceptance Criteria**:
  - [ ] All citations from API render as clickable chips
  - [ ] Clicking a chip sets it as active and expands detail view
  - [ ] Detail view shows quoted_text and linked evidence IDs
  - [ ] `onCitationClick` fires with correct label on click
  - [ ] Empty citations list shows "No citations" message
  - [ ] Vitest: click handler fires; detail expands

  **QA Scenarios**:
  ```
  Scenario: Citation click scrolls to matching evidence
    Tool: Playwright
    Steps: Mock /v1/query with 3 citations and 3 evidence items; click citation [c2]
    Expected: Evidence card for E2 highlights (border changes); citation panel shows detail for [c2]
    Evidence: .omo/evidence/task-7-citation-highlight.png

  Scenario: Citations render as badges not raw JSON
    Tool: Playwright
    Steps: Inspect citation panel after query with citations
    Expected: Visible clickable badges with labels like [c1], [c2]; no raw JSON text visible
    Evidence: .omo/evidence/task-7-citation-badges.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 8. Build `GraphPathSummary` component

  **What to do**: Create `dashboard/frontend/src/components/GraphPathSummary.tsx` — renders structured graph traversal paths from `_extract_graph_paths()` as entity→relation→entity chains:
  - **Path list**: Each graph path renders as a horizontal chain: `[Entity A] —[relation]→ [Entity B] —[relation]→ [Entity C]`
  - **Entity badges**: Entity names as styled pills/badges
  - **Relation labels**: Relation types as directional arrows with labels
  - **Path metadata**: Each path shows source (which result/chunk it came from), score/confidence
  - **"No paths" state**: Shows "No graph paths traversed for this query"
  - Raw JSON hidden behind collapsed `<details>` debug toggle
  - Accept props: `graphPaths: GraphPath[]`

  **Must NOT do**: Do NOT render raw JSON as primary UI. Do NOT implement a full graph visualizer (that's GraphViewer's job). Do NOT use D3/ReactFlow for this — keep it as a text chain.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Visual chain rendering with entity badges and relation arrows.
  - **Skills**: `[]`

  **Parallelization**: Wave 1 | Blocks: 13 | Blocked By: 1, 3, 4, 5

  **References**:
  - Graph path data: `dashboard/backend/main.py:4652-4661` — `_extract_graph_paths()` returns list of dicts
  - Plan #2 Task 21 AC: "graph path summaries" instead of raw JSON
  - Plan #2 Task 50 AC: "graph path summaries, and trace detail"
  - Existing GraphViewer: `dashboard/frontend/src/components/GraphViewer.tsx` — reference for entity naming

  **Acceptance Criteria**:
  - [ ] Component renders entity→relation→entity chains from graph_paths data
  - [ ] Entity names shown as styled badges; relation types as directional labels
  - [ ] Raw JSON hidden in debug details only
  - [ ] Empty graph_paths shows "No graph paths" message
  - [ ] Vitest: renders with mock graph path data

  **QA Scenarios**:
  ```
  Scenario: Graph paths render as entity chains
    Tool: Playwright
    Steps: Mock /v1/query with graph_paths containing entity→relation→entity data
    Expected: Page shows visual chains: [Tesla] —[manufactures]→ [Model 3]; no raw JSON
    Evidence: .omo/evidence/task-8-graph-paths.png

  Scenario: Empty graph paths shows graceful message
    Tool: Playwright
    Steps: Mock /v1/query with graph_paths=[]
    Expected: "No graph paths traversed" message visible; section not hidden
    Evidence: .omo/evidence/task-8-graph-empty.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 9. Build `TraceDetailPanel` component

  **What to do**: Create `dashboard/frontend/src/components/TraceDetailPanel.tsx` — fetches and displays full trace detail from the existing `/v1/traces/{trace_id}` endpoint:
  - **Trigger**: A "View Trace" button next to the trace_id in the query results header
  - **Panel**: Slides in or expands below the results showing:
    - Trace ID, query text, created_at timestamp
    - Steps list: each step with step name, duration, status (success/error/degraded)
    - Metadata: warnings, channel counts, provider info
  - **Loading state**: Spinner while fetching `/v1/traces/{trace_id}`
  - **Error state**: "Trace not found" or "Failed to load trace" messages
  - **Close button**: Dismisses the panel
  - Accept props: `traceId: string`, `tenantId: string`

  **Must NOT do**: Do NOT render raw JSON as primary UI. Do NOT block the main query results while loading trace. Do NOT cache stale traces.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Async data fetching panel with loading/error/empty states.
  - **Skills**: `[]`

  **Parallelization**: Wave 1 | Blocks: 14 | Blocked By: 1, 3, 4, 5

  **References**:
  - Trace endpoint: `dashboard/backend/main.py:6889-6920` — `GET /v1/traces/{trace_id}`
  - Trace response shape: `dashboard/backend/main.py:6908-6919` — trace dict with steps, metadata
  - API hook pattern: `dashboard/frontend/src/hooks/useApi.ts:257-278` — `fetchApi<T>()`
  - Panel pattern: `dashboard/frontend/src/components/RagStudio.tsx:208-225` — streaming answer card

  **Acceptance Criteria**:
  - [ ] "View Trace" button renders when `displayData.trace_id` is present
  - [ ] Clicking button fetches `/v1/traces/{trace_id}` and shows loading spinner
  - [ ] Trace panel shows steps list with names, durations, status badges
  - [ ] Panel shows metadata warnings if present
  - [ ] Close button dismisses panel
  - [ ] Error state: "Trace not found" for 404, "Failed to load" for network errors
  - [ ] Vitest: component renders with mock trace data; fetch mock works

  **QA Scenarios**:
  ```
  Scenario: Trace drilldown loads and displays steps
    Tool: Playwright
    Steps: Mock /v1/traces/trace-123 with 3 steps; click "View Trace" in RAG Studio
    Expected: Panel expands with step list, each showing name/duration/status; no raw JSON
    Evidence: .omo/evidence/task-9-trace-drilldown.png

  Scenario: Missing trace shows 404 state
    Tool: Playwright
    Steps: Mock /v1/traces/nonexistent returns 404; click "View Trace"
    Expected: Panel shows "Trace not found" with option to dismiss; no crash
    Evidence: .omo/evidence/task-9-trace-404.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 10. RAG Studio answer section refactor

  **What to do**: Refactor the answer display section in `RagStudio.tsx` (currently lines 227-263) to render structured answer content instead of plain text. The current two cards ("Answer Generation not_run" and "Answer Generation generated") should become:
  - **Generated answer card**: Shows the answer text with inline citation labels (`[c1]`, `[c2]`) rendered as clickable badges that scroll to the matching `CitationPanel` entry
  - **Provider info**: Shows which LLM provider/model generated the answer (from `answer_provider` field)
  - **Verification status**: Shows verification result with reason
  - **Retrieval-only state**: Clear message that no answer was generated (already correct from Plan #3 fix — verify it still works)
  - All text rendered through `RedactedText`

  **Must NOT do**: Do NOT change the streaming answer card (lines 208-225) — it works. Do NOT change the retrieval-only/generation-not-run logic from Plan #3 fix.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Refactor existing UI with structured components.
  - **Skills**: `[]`

  **Parallelization**: Wave 1 | Blocks: 12 | Blocked By: 1, 3, 4, 5

  **References**:
  - Current answer section: `dashboard/frontend/src/components/RagStudio.tsx:227-263`
  - Plan #3 fix: `dashboard/frontend/src/components/RagStudio.tsx:227-243` — retrieval-only state
  - Answer provider field: `dashboard/backend/main.py:4987` — `answer_provider`
  - Verification status: `dashboard/backend/main.py:4986` — `verification_status`
  - Citation labels in answer: `dashboard/backend/main.py:4668-4675` — `_filter_unknown_citations()`

  **Acceptance Criteria**:
  - [ ] Generated answer card shows answer text with clickable citation badge links
  - [ ] Provider info visible ("Generated by openai_compatible/gpt-4o-mini")
  - [ ] Verification status badge reflects actual status
  - [ ] Retrieval-only state still works correctly (regression check)
  - [ ] All text escaped via RedactedText

  **QA Scenarios**:
  ```
  Scenario: Generated answer shows provider and clickable citations
    Tool: Playwright
    Steps: Mock /v1/query with answer "Paris is the capital [c1].", answer_provider info, citations=[{label:"c1",...}]
    Expected: Answer rendered with [c1] as clickable badge; provider info visible; clicking [c1] highlights citation
    Evidence: .omo/evidence/task-10-answer-structured.png

  Scenario: Retrieval-only state unaffected
    Tool: Playwright
    Steps: Mock /v1/query with generation_status="not_run", answer=""
    Expected: "Generation not run / retrieval only" message; no answer card
    Evidence: .omo/evidence/task-10-retrieval-only.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 11. Component unit tests (Vitest)

  **What to do**: Write Vitest unit tests for all new components created in Tasks 6-10. Each component gets a `*.test.tsx` file:
  - `EvidenceCard.test.tsx`: renders with mock data, renders empty state, highlight prop applies
  - `CitationPanel.test.tsx`: renders all citations, click fires callback, empty state
  - `GraphPathSummary.test.tsx`: renders entity chains, empty state, debug toggle
  - `TraceDetailPanel.test.tsx`: fetch mock success, fetch mock 404, loading state, close button
  - `RedactedText.test.tsx`: XSS escaping, API key redaction, normal text passthrough
  - `formatScore.test.ts`: null/undefined/zero/valid number cases
  - `RagStudio.test.tsx`: extend existing tests for new evidence/citation/graph/trace sections

  **Must NOT do**: Do NOT mock the entire `/v1/query` endpoint in component tests — mock at the fetch/data level. Do NOT write E2E tests here (those go in Tasks 18-20).

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Standard unit test writing with clear acceptance criteria per component.
  - **Skills**: `[]`

  **Parallelization**: Wave 1 | Blocks: 18-20 | Blocked By: 6-10

  **References**:
  - Existing test: `dashboard/frontend/src/components/RagStudio.test.tsx` — test patterns
  - Vitest config: `dashboard/frontend/vite.config.ts` — test configuration
  - Mock pattern: `dashboard/frontend/src/components/ProviderConfig.test.tsx:74-123` — fetch mock pattern

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npx vitest run` passes (all tests green)
  - [ ] At least 3 test cases per component (happy path, empty, error state)
  - [ ] No console errors during test run

  **QA Scenarios**:
  ```
  Scenario: All component tests pass
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npx vitest run --reporter=verbose`
    Expected: All test files pass; exit 0
    Evidence: .omo/evidence/task-11-vitest-output.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 12. Wire EvidenceCard + CitationPanel into RagStudio.tsx

  **What to do**: Integrate the `EvidenceCard` and `CitationPanel` components into `RagStudio.tsx`, replacing the raw JSON evidence display at line 172 and the raw citation rendering. Specifically:
  - Import `EvidenceCard` and `CitationPanel` at the top of `RagStudio.tsx`
  - Add state: `activeCitation: string | null` to track which citation is selected
  - Add refs or scroll-to logic: when `onCitationClick` fires, scroll to the matching `EvidenceCard` and apply `highlighted` prop
  - Extract evidence items from `displayData.evidence` and render as `EvidenceCard` list
  - Extract citations from `displayData.citations` and render in `CitationPanel`
  - Position: Evidence section below results, Citation panel in a sidebar or below the answer
  - Remove the old raw JSON rendering at the lines that previously showed raw evidence

  **Must NOT do**: Do NOT break the existing result cards section. Do NOT remove the streaming answer card. Do NOT change the data flow from `displayData`.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Integration of multiple new components into existing page layout.
  - **Skills**: `[]`

  **Parallelization**: Wave 2 | Blocks: 18, 19 | Blocked By: 6, 7, 10

  **References**:
  - Current RagStudio: `dashboard/frontend/src/components/RagStudio.tsx` — full component
  - EvidenceCard: `dashboard/frontend/src/components/EvidenceCard.tsx` (Task 6)
  - CitationPanel: `dashboard/frontend/src/components/CitationPanel.tsx` (Task 7)
  - Plan #2 Task 21 QA: "Citation click highlights evidence/source span"

  **Acceptance Criteria**:
  - [ ] Evidence section shows `EvidenceCard` components for each evidence item
  - [ ] Citation section shows `CitationPanel` with clickable badges
  - [ ] Clicking citation badge scrolls to and highlights matching evidence card
  - [ ] No raw JSON visible in evidence or citation sections
  - [ ] Empty evidence shows "No evidence" state; empty citations shows "No citations"
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Full evidence + citation flow works end-to-end
    Tool: Playwright
    Steps: Submit query; verify evidence cards appear; click citation [c1]; verify evidence card E1 highlights and scrolls into view
    Expected: Evidence structured; citation interactive; highlight works
    Evidence: .omo/evidence/task-12-evidence-citation-flow.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 13. Wire GraphPathSummary into RagStudio.tsx

  **What to do**: Integrate the `GraphPathSummary` component into `RagStudio.tsx`, replacing the raw JSON graph path display at line 188. Specifically:
  - Import `GraphPathSummary`
  - Extract `graph_paths` from `displayData` and pass to component
  - Position: Below the evidence section or in a collapsible "Graph Paths" accordion
  - Remove the old raw JSON rendering

  **Must NOT do**: Do NOT create a full graph visualization — use the text chain summary. Do NOT break other sections.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Drop-in component integration.
  - **Skills**: `[]`

  **Parallelization**: Wave 2 | Blocks: 19 | Blocked By: 8

  **References**:
  - GraphPathSummary: `dashboard/frontend/src/components/GraphPathSummary.tsx` (Task 8)
  - Raw JSON location: `dashboard/frontend/src/components/RagStudio.tsx:188`

  **Acceptance Criteria**:
  - [ ] Graph paths rendered as entity→relation→entity chains
  - [ ] No raw JSON visible in graph path section
  - [ ] Empty graph_paths shows "No graph paths" message
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Graph paths show entity chains
    Tool: Playwright
    Steps: Submit query with graph_paths data
    Expected: [Entity] —[relation]→ [Entity] chains visible; no raw JSON
    Evidence: .omo/evidence/task-13-graph-integrated.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 14. Wire TraceDetailPanel into RagStudio.tsx

  **What to do**: Integrate the `TraceDetailPanel` component into `RagStudio.tsx`. Specifically:
  - Import `TraceDetailPanel`
  - Add a "View Trace" button in the results header (next to trace_id display)
  - Add state: `showTracePanel: boolean` to toggle the panel
  - Pass `displayData.trace_id` and tenant_id to the component
  - Position: Panel expands below the results header or as a slide-in overlay
  - Remove the old "trace list only" rendering at line 225

  **Must NOT do**: Do NOT auto-fetch trace on every query — must be user-initiated via button click.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Panel toggle + async data integration.
  - **Skills**: `[]`

  **Parallelization**: Wave 2 | Blocks: 19 | Blocked By: 9

  **References**:
  - TraceDetailPanel: `dashboard/frontend/src/components/TraceDetailPanel.tsx` (Task 9)
  - Trace ID in response: `dashboard/backend/main.py:4982` — `trace_id`
  - Tenant context: `dashboard/frontend/src/context/useTenant.ts`

  **Acceptance Criteria**:
  - [ ] "View Trace" button appears when trace_id is present
  - [ ] Click opens TraceDetailPanel with loading state
  - [ ] Panel shows trace steps and metadata on success
  - [ ] Close button dismisses panel
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Trace drilldown from query results
    Tool: Playwright
    Steps: Submit query; click "View Trace" button; verify panel opens with steps
    Expected: Steps list visible; timestamps; status badges; close button works
    Evidence: .omo/evidence/task-14-trace-integrated.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [~] 15. Apply RedactedText to all rendered fields in RagStudio

  **What to do**: Audit every text rendering path in `RagStudio.tsx` (and the new components integrated in Tasks 12-14) and ensure ALL user-generated or API-returned text passes through `RedactedText`. Specific targets:
  - Answer text (from `streamedAnswer` and `displayData.answer`)
  - Evidence snippets and source references
  - Citation quoted_text
  - Graph path entity names and relation types
  - Trace metadata values
  - Result text (`result.text`, `result.parent_text`)
  - Error messages that may contain API responses

  **Must NOT do**: Do NOT redact component labels or UI strings (only data from API). Do NOT redact score numbers.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Systematic application of existing utility across component tree.
  - **Skills**: `[]`

  **Parallelization**: Wave 2 | Blocks: 18, 19 | Blocked By: 4, 12, 13, 14

  **References**:
  - RedactedText: `dashboard/frontend/src/utils/redact.ts` (Task 4)
  - All text rendering in: `RagStudio.tsx`, `EvidenceCard.tsx`, `CitationPanel.tsx`, `GraphPathSummary.tsx`, `TraceDetailPanel.tsx`

  **Acceptance Criteria**:
  - [ ] No raw API text rendered without RedactedText wrapping
  - [ ] Manual audit: search all components for `{result.text}`, `{answer}`, etc. — all wrapped
  - [ ] Vitest: redact utility coverage at 100% of text rendering paths

  **QA Scenarios**:
  ```
  Scenario: XSS payload in evidence text is escaped
    Tool: Playwright
    Steps: Mock evidence with snippet containing `<script>alert(1)</script>`
    Expected: Text rendered as escaped entities; no alert dialog
    Evidence: .omo/evidence/task-15-xss-escaped.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 16. Apply shared formatScore to both QueryInterface and RagStudio

  **What to do**: Replace the inline `formatScore` functions in both `QueryInterface.tsx` (line 32-35) and `RagStudio.tsx` (line 155-158) with imports from the shared `../utils/formatScore` utility (Task 3). Verify that both components produce identical score displays for the same input data. Also verify that the score resolver logic (which score source to display) is consistent — both should:
  - Display `rerank_score` when available
  - Display `final_score` for the Final column
  - Display `—` only when score is truly missing (null/undefined), not when it's 0

  **Must NOT do**: Do NOT change the score resolution logic beyond unification. Do NOT change the score display columns.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Import swap in two files, verify consistency.
  - **Skills**: `[]`

  **Parallelization**: Wave 2 | Blocks: 20 | Blocked By: 3

  **References**:
  - Shared utility: `dashboard/frontend/src/utils/formatScore.ts` (Task 3)
  - QueryInterface formatter: `dashboard/frontend/src/components/QueryInterface.tsx:32-35`
  - RagStudio formatter: `dashboard/frontend/src/components/RagStudio.tsx:155-158`
  - Plan #3 Task 7 AC: "QueryInterface and RagStudio use consistent score resolution"

  **Acceptance Criteria**:
  - [ ] Both components import `formatScore` from `../utils/formatScore`
  - [ ] No inline `formatScore` functions remain in either component
  - [ ] Same mock data produces identical score strings in both components
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Same data produces same scores on both pages
    Tool: Playwright
    Steps: Mock /api/retrieve and /v1/query with identical results; capture score displays from both pages
    Expected: Every score value identical between Query Interface and RAG Studio
    Evidence: .omo/evidence/task-16-score-consistency.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [~] 17. Handle edge cases: concurrent fetches, dangling citations, large payloads

  **What to do**: Implement the edge case handling identified by Metis review:
  - **Concurrent trace fetches**: Add `AbortController` to `TraceDetailPanel` — when a new query is submitted while a trace fetch is in-flight, abort the old fetch before starting the new one. Match `trace_id` in the response to the current query's `trace_id` before rendering.
  - **Dangling citations**: When a citation's `evidence_id` doesn't exist in the `evidence` dict, render the citation label as non-clickable with a tooltip: "Evidence no longer available."
  - **Large response handling**: Cap displayed evidence items at 50. If more exist, show "Showing 50 of N evidence items" with a "Show All" button. Cap graph path display depth at 5 nodes per path.
  - **search_results vs results divergence**: The backend returns BOTH at lines 4988-4989 — log a console warning if they differ in length and trust `results` (what the answer was built from).
  - **SSE race condition**: When the `complete` event arrives before all token events, buffer tokens into a temporary array and transition to "complete" state only when both have arrived.
  - **Graph disabled state**: When `RAG_GRAPH_ENABLED=false`, show "Graph search disabled" instead of "No graph paths." Distinguish from "no entities found" vs "graph disabled."
  - **Tenant switch refresh**: When tenant changes in `TenantSelector`, clear all displayed explainability data and re-fetch with new tenant headers.

  **Must NOT do**: Do NOT implement pagination/infinite scroll (show-all button is sufficient). Do NOT build a full error recovery system — graceful degradation only.

  **Recommended Agent Profile**:
  - **Category**: `deep` — Reason: Multiple cross-cutting edge cases across components.
  - **Skills**: `[]`

  **Parallelization**: Wave 2 | Blocks: 18-20 | Blocked By: 12, 13, 14

  **References**:
  - AbortController: MDN `AbortController` API
  - Backend divergence: `dashboard/backend/main.py:4988-4989`
  - Graph config: `src/triple_hybrid_rag/config.py` — `rag_graph_enabled`
  - Tenant context: `dashboard/frontend/src/context/TenantContext.tsx`

  **Acceptance Criteria**:
  - [ ] AbortController cancels in-flight trace fetch on new query
  - [ ] Dangling citation renders non-clickable with tooltip
  - [ ] Evidence list capped at 50 with show-all button
  - [ ] Graph paths capped at depth 5
  - [ ] search_results/results divergence logged as console.warn
  - [ ] Graph disabled shows distinct message from "no paths"
  - [ ] Tenant switch clears and re-fetches
  - [ ] `cd dashboard/frontend && npm run build` passes

  **QA Scenarios**:
  ```
  Scenario: Rapid queries abort stale trace fetches
    Tool: Playwright
    Steps: Submit query; immediately submit second query; verify only second trace_id renders
    Expected: First trace fetch aborted; second trace displayed; no stale data flash
    Evidence: .omo/evidence/task-17-abort-controller.png

  Scenario: Dangling citation shows tooltip
    Tool: Playwright
    Steps: Mock /v1/query with citation referencing nonexistent evidence_id; hover citation
    Expected: Citation non-clickable; tooltip "Evidence no longer available"
    Evidence: .omo/evidence/task-17-dangling-citation.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [~] 18. Playwright E2E: structured evidence + citation interaction

  **What to do**: Write a Playwright E2E test that verifies the full evidence+citation flow in RAG Studio:
  - Navigate to RAG Studio page
  - Submit a query (use mocked backend via route interception)
  - Verify: Evidence cards render with structured data (labels, scores, snippets)
  - Verify: Citation panel shows clickable citation badges
  - Click a citation badge → verify matching evidence card highlights
  - Verify: No raw JSON visible in evidence or citation sections
  - Verify: Empty state when no evidence/citations
  - Capture screenshots at each verification point

  **Must NOT do**: Do NOT require live backend — use Playwright route mocking. Do NOT test QueryInterface (separate page).

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: E2E test with DOM assertions and screenshot capture.
  - **Skills**: `["playwright-cli"]`

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 12, 15, 17

  **References**:
  - Existing E2E: `dashboard/frontend/e2e/dashboard-shell.spec.ts` — Playwright test pattern
  - Route mocking: Playwright `page.route()` API
  - Mock data: `dashboard/backend/main.py:4979-5031` — response shape

  **Acceptance Criteria**:
  - [ ] E2E test passes: `cd dashboard/frontend && npx playwright test rag-studio-evidence.spec.ts`
  - [ ] Screenshots captured at key verification points
  - [ ] Test covers: structured display, citation click→highlight, empty state

  **QA Scenarios**:
  ```
  Scenario: Full evidence + citation E2E flow
    Tool: Playwright
    Steps: Run `npx playwright test rag-studio-evidence.spec.ts --reporter=html`
    Expected: All assertions pass; HTML report shows evidence cards, citation interaction
    Evidence: .omo/evidence/task-18-e2e-evidence-report/
  ```

  **Commit**: NO (grouped with Wave 4)

- [~] 19. Playwright E2E: graph path + trace drilldown

  **What to do**: Write a Playwright E2E test that verifies graph path summaries and trace drilldown:
  - Submit a query with graph_paths and trace_id in mock response
  - Verify: Graph paths rendered as entity→relation→entity chains (not raw JSON)
  - Verify: Empty graph_paths shows "No graph paths" message
  - Click "View Trace" button
  - Verify: Trace panel opens with loading state, then shows steps
  - Verify: Close button dismisses trace panel
  - Verify: 404 trace shows "Trace not found"
  - Capture screenshots

  **Must NOT do**: Do NOT require live backend. Do NOT test graph visualization (GraphViewer is separate).

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: E2E with multiple state transitions.
  - **Skills**: `["playwright-cli"]`

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 13, 14, 15

  **References**:
  - Existing E2E pattern: `dashboard/frontend/e2e/dashboard-shell.spec.ts`
  - Trace endpoint mock: `dashboard/backend/main.py:6908-6919` — response shape

  **Acceptance Criteria**:
  - [ ] E2E test passes: `cd dashboard/frontend && npx playwright test rag-studio-graph-trace.spec.ts`
  - [ ] Screenshots captured for graph paths and trace panel

  **QA Scenarios**:
  ```
  Scenario: Graph paths + trace drilldown E2E
    Tool: Playwright
    Steps: Run `npx playwright test rag-studio-graph-trace.spec.ts`
    Expected: Graph paths as entity chains; trace panel loads with steps; close works
    Evidence: .omo/evidence/task-19-e2e-graph-trace-report/
  ```

  **Commit**: NO (grouped with Wave 4)

- [~] 20. Playwright E2E: score consistency between QueryInterface and RagStudio

  **What to do**: Write a Playwright E2E test that verifies identical score displays across both pages:
  - Mock both `/api/retrieve` and `/v1/query` with identical search results
  - Navigate to Query Interface, submit query, capture all score text values
  - Navigate to RAG Studio, submit query, capture all score text values
  - Assert: every score field (Final, RRF, Lexical, Semantic, Graph, Rerank) has identical text between the two pages
  - Test edge cases: all-zero scores, mixed zero/nonzero, missing rerank_score
  - Capture comparison screenshots

  **Must NOT do**: Do NOT test the score values themselves (correctness) — only test consistency between pages.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Cross-page comparison E2E test.
  - **Skills**: `["playwright-cli"]`

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 16

  **References**:
  - QueryInterface: `dashboard/frontend/src/components/QueryInterface.tsx`
  - RagStudio: `dashboard/frontend/src/components/RagStudio.tsx`
  - Shared formatter: `dashboard/frontend/src/utils/formatScore.ts` (Task 3)

  **Acceptance Criteria**:
  - [ ] E2E test passes: `cd dashboard/frontend && npx playwright test score-consistency.spec.ts`
  - [ ] All score fields match between both pages for identical data
  - [ ] Edge cases covered: all-zero, mixed, missing scores

  **QA Scenarios**:
  ```
  Scenario: Scores match between Query Interface and RAG Studio
    Tool: Playwright
    Steps: Run `npx playwright test score-consistency.spec.ts`
    Expected: All assertions pass; comparison screenshot shows identical values
    Evidence: .omo/evidence/task-20-score-consistency.png
  ```

  **Commit**: NO (grouped with Wave 4)

- [~] 21. Lint + typecheck + build verification

  **What to do**: Run the full frontend and backend verification pipeline and fix any issues:
  - Frontend: `cd dashboard/frontend && npm run build` (TypeScript compilation)
  - Frontend lint: `cd dashboard/frontend && npx eslint src/` or equivalent
  - Backend: `uv run ruff check dashboard/backend/main.py src/triple_hybrid_rag/config.py`
  - Backend typecheck: `uv run mypy dashboard/backend/main.py` (if mypy covers it)
  - Run all existing tests to verify no regressions:
    - `cd dashboard/frontend && npx vitest run`
    - `uv run pytest dashboard/backend/tests/ -q`
  - Fix any failures. Document pre-existing failures that are not caused by this plan.

  **Must NOT do**: Do NOT fix pre-existing lint/type errors outside the scope of this plan. Do NOT modify package.json or tsconfig.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Run verification tools, fix scoped issues.
  - **Skills**: `[]`

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 12-17

  **References**:
  - AGENTS.md: `uv run ruff check`, `uv run mypy`, `npm run build` commands
  - Existing lint config: `pyproject.toml` — ruff settings
  - TS config: `dashboard/frontend/tsconfig.json`

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run build` exits 0
  - [ ] `uv run ruff check dashboard/backend/main.py src/triple_hybrid_rag/config.py` exits 0
  - [ ] `cd dashboard/frontend && npx vitest run` passes
  - [ ] `uv run pytest dashboard/backend/tests/ -q` passes (existing pass rate maintained)

  **QA Scenarios**:
  ```
  Scenario: Full build pipeline clean
    Tool: Bash
    Steps: Run build, lint, typecheck, and test commands sequentially
    Expected: All exit 0; no new errors introduced
    Evidence: .omo/evidence/task-21-build-pipeline.txt
  ```

  **Commit**: NO (grouped with Wave 4)

- [~] 22. Update documentation

  **What to do**: Update the documentation files to reflect the rebuilt RAG Studio explainability features:
  - `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md`: Remove the "placeholder frontend" entries for `RagStudio.tsx:145-193,224-255`. Replace with "structured inspectors implemented" note.
  - `docs/FEATURE_LEDGER.md`: Change feature #123 (`dashboard_rag_studio`) back from PARTIAL (set by Task 0) to DONE — the implementation now matches the design intent. Add a note referencing this rebuild plan.
  - `docs/RESEARCH_ADOPTION_MATRIX.md`: Change row 123 back from PARTIAL to DONE.
  - `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md`: Remove `RagStudio` from the dashboard UX inventory (line 61) or update to reflect new state.

  **Must NOT do**: Do NOT create new documentation files. Do NOT change feature IDs or statuses unless correcting an error.

  **Recommended Agent Profile**:
  - **Category**: `writing` — Reason: Documentation updates with factual accuracy.
  - **Skills**: `[]`

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 12-17

  **References**:
  - WEB_SERVER_IMPLEMENTATION_LEDGER: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:43-47, 61, 110-114, 144`
  - FEATURE_LEDGER: `docs/FEATURE_LEDGER.md:133`
  - ADOPTION_MATRIX: `docs/RESEARCH_ADOPTION_MATRIX.md:226`

  **Acceptance Criteria**:
  - [ ] `WEB_SERVER_IMPLEMENTATION_LEDGER.md` no longer lists RagStudio as "placeholder frontend"
  - [ ] Feature #123 entry changed back to DONE (from PARTIAL)
  - [ ] No broken doc references

  **QA Scenarios**:
  ```
  Scenario: Docs reflect structured implementation
    Tool: Bash
    Steps: grep for "RagStudio" and "placeholder frontend" in docs/
    Expected: RagStudio no longer tagged as placeholder; references updated
    Evidence: .omo/evidence/task-22-docs-updated.txt
  ```

  **Commit**: NO (grouped with Wave 4)

- [~] 23. Verify no regressions in QueryInterface, ClaimEvidencePage, SSE streaming, or existing tests

  **What to do**: Run the FULL existing test suite and verify no regressions from the changes made in this plan:
  - QueryInterface: Should still work with `/api/retrieve` — no changes expected except `formatScore` import
  - ClaimEvidencePage: Should still work — verify evidence/citation rendering unchanged
  - SSE streaming: Should still work when `rag_answer_streaming_enabled=true`
  - History replay: Should still work — navigates to QueryInterface, not RagStudio
  - Run: `cd dashboard/frontend && npx vitest run`
  - Run: `uv run pytest dashboard/backend/tests/ -q`
  - Run: `uv run pytest tests/ -q --ignore=tests/test_config_migration.py`
  - Document any pre-existing failures (not caused by this plan)

  **Must NOT do**: Do NOT fix pre-existing test failures outside the scope of this plan. Do NOT remove or skip tests.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Run existing test suites, document results.
  - **Skills**: `[]`

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 16, 22

  **References**:
  - AGENTS.md: `uv run pytest` commands
  - Test config: `pyproject.toml` — pytest settings
  - Vitest config: `dashboard/frontend/vite.config.ts`

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npx vitest run` passes (no new failures)
  - [ ] `uv run pytest dashboard/backend/tests/ -q` passes (same pass rate as baseline)
  - [ ] QueryInterface page renders correctly (manual Playwright check)
  - [ ] History replay to QueryInterface still works
  - [ ] Pre-existing failures documented in evidence file

  **QA Scenarios**:
  ```
  Scenario: Full regression suite passes
    Tool: Bash
    Steps: Run vitest + pytest backend + pytest core sequentially
    Expected: No new failures introduced; pass rate maintained or improved
    Evidence: .omo/evidence/task-23-regression.txt
  ```

  **Commit**: NO (grouped with Wave 3)

---

## Final Verification Wave

- [~] F1. **Plan Compliance Audit** — `oracle`
  Read this plan end-to-end. For each "Must Have": verify implementation exists (read frontend components, curl `/v1/query`, check `formatScore.ts`, check config field). For each "Must NOT Have": search codebase for forbidden patterns — raw JSON as primary UI in new components, new backend endpoints added unnecessarily, QueryInterface merged, new dependencies added. Check all evidence files exist in `.omo/evidence/`. Compare deliverables against plan.
  Output: `Must Have [9/9] | Must NOT Have [9/9] | Tasks [23/23] | VERDICT: APPROVE/REJECT`

- [~] F2. **Code Quality Review** — `unspecified-high`
  Run `cd dashboard/frontend && npm run build` + `npx eslint` + `npx vitest run`. Review all changed files for: `as any`/`@ts-ignore`, empty catches, `console.log` in production code, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names. Check redaction: verify no raw `dangerouslySetInnerHTML` without prior escaping. Check component file sizes — none should exceed 300 lines (split if needed).
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [~] F3. **Real Manual QA** — `unspecified-high` (+ `playwright` skill)
  Start from clean state. Execute EVERY QA scenario from EVERY task — follow exact steps, capture evidence. Test cross-task integration: citation click → evidence highlight, trace drilldown fetch → panel display, graph paths rendering, score consistency between pages, streaming on/off toggle. Test edge cases: empty evidence, empty citations, empty graph paths, missing trace (404), XSS payload in evidence text, API key in citation text, all-zero scores, missing rerank_score. Save to `.omo/evidence/final-qa/`.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [~] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff (`git diff`). Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance. Detect cross-task contamination: Task N touching Task M's files. Flag unaccounted changes. Verify no regression in QueryInterface (it should be unchanged except formatScore import).
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

### Dependency Matrix

- **0**: - - All tasks (governance prerequisite, non-blocking)
- **1**: - - 5-17 (all tasks need updated types first)
- **2**: - - 12-17 (streaming toggle needed before integration)
- **3**: - - 16 (formatScore utility needed before unification)
- **4**: - - 15 (redaction utility needed before application)
- **5**: - - 6-17 (SSE fallback fix needed before any explainability component can receive data)
- **6**: 1,5 - 12 (EvidenceCard component needed for integration)
- **7**: 1,5 - 12 (CitationPanel needed for integration)
- **8**: 1,5 - 13 (GraphPathSummary needed for integration)
- **9**: 1,5 - 14 (TraceDetailPanel needed for integration)
- **10**: 1,5 - 12 (Answer refactor needed for integration)
- **11**: 6-10 - 18-20 (Tests needed before E2E)
- **12**: 2,6,7,10 - 17,18 (Integration task, blocks edge cases and E2E)
- **13**: 8 - 17,19 (Integration task)
- **14**: 9 - 17,19 (Integration task)
- **15**: 4,12,13,14 - 18,19 (Redaction application)
- **16**: 3 - 20,23 (Score unification, blocks E2E and regression)
- **17**: 12,13,14 - 18-20 (Edge case handling)
- **18**: 12,15,17 - F1-F4 (E2E evidence)
- **19**: 13,14,15,17 - F1-F4 (E2E graph+trace)
- **20**: 16,17 - F1-F4 (E2E score consistency)
- **21**: 12-17 - F1-F4 (Lint/build verification)
- **22**: 12-17 - F1-F4 (Docs update)
- **23**: 16,22 - F1-F4 (Regression check)

### Agent Dispatch Summary

- **Wave 0**: 6 tasks — quick (x6)
- **Wave 1**: 6 tasks — visual-engineering (x5), quick (x1)
- **Wave 2**: 6 tasks — visual-engineering (x3), quick (x2), deep (x1)
- **Wave 3**: 6 tasks — visual-engineering (x3), quick (x2), writing (x1)
- **FINAL**: 4 tasks — oracle (x1), unspecified-high (x2), deep (x1)

---

## Commit Strategy

- **Wave 0**: `fix(governance,types,config,api): pre-flight fixes — ledger correction, type augmentation, SSE fallback, streaming toggle`
- **Wave 1**: `feat(frontend): build RAG Studio evidence/citation/graph/trace components`
- **Wave 2**: `feat(frontend): integrate explainability components into RAG Studio + edge cases`
- **Wave 3**: `test,docs,chore: E2E, regression, lint, docs for RAG Studio rebuild`

---

## Success Criteria

### Verification Commands
```bash
# Type check
cd dashboard/frontend && npm run build

# Component tests
cd dashboard/frontend && npx vitest run

# Config field
uv run python -c "from triple_hybrid_rag.config import RAGConfig; assert hasattr(RAGConfig(), 'rag_answer_streaming_enabled')"

# Backend response contract
curl -s -X POST https://localhost:8009/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query":"test","tenant_id":"default"}' \
  | python3 -c "import sys,json; b=json.load(sys.stdin); assert 'evidence' in b; assert 'citations' in b; assert 'graph_paths' in b; assert 'trace_id' in b; print('OK')"
```

### Final Checklist
- [~] All Must Have features present
- [~] All Must NOT Have guardrails respected
- [~] No raw JSON as primary UI in RagStudio
- [~] Score display consistent between QueryInterface and RagStudio
- [~] All text escaped/redacted
- [~] All tests pass
- [~] Build passes with no type errors
