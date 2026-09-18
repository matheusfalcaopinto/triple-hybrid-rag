# RAG Studio Explainability Rebuild — Learnings

## Session Start: 2026-06-12T02:39:19Z
## Plan: .omo/plans/rag-studio-explainability-rebuild.md

## Key Conventions
- Backend already returns evidence, citations, graph_paths, trace_id in /v1/query
- Frontend types are the gap — RetrievalResponse doesn't declare these fields
- SSE fallback to /api/retrieve strips explainability data — must fallback to /v1/query POST
- Feature Ledger #123 is fraudulently DONE — correct to PARTIAL first
- rag_answer_streaming_enabled already exists (default false) — no new config needed
- Zero new backend endpoints — reuse existing /v1/query, /v1/traces/{id}
- QueryInterface stays separate from RAG Studio
- ClaimEvidencePage has reusable evidence/citation rendering patterns

## Task 4 — RedactedText utility & component (2026-06-11)

- Created `dashboard/frontend/src/utils/redact.ts` with `redactText()`:
  - Entity-escapes HTML (< > & " ') **before** redacting (prevents false matches on escape sequences)
  - Redacts `sk-*` (min 10 chars after prefix), `jina_*` (min 4), `[Bb]earer` + token (min 8) — avoids false positives on short strings
  - Fully-redacted strings collapse to `(redacted)` (regex: `/^(\[redacted\]\s*)+$/`)
  - Newlines → `<br>` only after escaping (so `<` → `&lt;` before `<br>` insertion)
- Created `dashboard/frontend/src/components/RedactedText.tsx`:
  - `dangerouslySetInnerHTML` with pre-escaped input (safe by construction)
  - Optional `maxLength` prop with ellipsis truncation (applied after redaction)
- Created `dashboard/frontend/src/utils/redact.test.ts`:
  - 25 tests covering XSS payloads, all 5 HTML entities, mixed entities, OpenAI/jina/Bearer keys
  - False-positive guards: short `sk-id`, `bearer x` pass through unredacted
  - Fully-redacted short-circuit: single key, multiple keys, mixed credentials
  - Newline conversion after escaping
- **Build note**: `npm run build` fails on pre-existing type errors in `types/index.ts` (missing exports `UserPublic`, `TenantSummary`, etc.) — these are working tree changes, not caused by this task. New files compile cleanly in isolation (`tsc --noEmit` passes). vitest: 50/50 pass.
- Task 3: formatScore() extracted to shared utility at src/utils/formatScore.ts
  - Both QueryInterface and RagStudio had identical inline `const formatScore = (score: number | undefined | null) => { if (score === undefined || score === null) return '—'; return score.toFixed(4); }`
  - Unified into dashboard/frontend/src/utils/formatScore.ts with vitest coverage
  - Pre-existing TypeScript build errors (unrelated: App.tsx type mismatch, D3GraphViewer missing types, TenantManager/AuthContext missing exports) — not introduced by this change

## Task 1 — Frontend type updates for /v1/query explainability fields (2026-06-11)

- Backend /v1/query at main.py:4979 returns 20+ fields; frontend only declared 7
- Added to both `types/index.ts` and `useApi.ts` RetrievalResponse:
  - `api_version`, `trace_id`, `answer`, `answer_status`, `generation_status`, `verification_status`, `answer_provider`
  - `evidence`, `citations`, `cited_labels`, `source_spans`
  - `rerank_scores`, `graph_paths`, `refusal_status`, `metadata`
  - Added `channels` to types/index.ts (was missing there, already present in useApi.ts)
- Created new interfaces:
  - `EvidenceItem` (evidence_id, document_id, chunk_id, quote_text, weight) — for citation.evidence_links in /v1/query
  - `GraphPath` (tenant_id, node_ids, relation_ids, [key: string]) — flexible shape from graph backends
- Extended existing `Citation` interface with query-response optional fields:
  - `label`, `document_id`, `chunk_id`, `quoted_text`, `source_title`, `evidence_links`
  - Kept claim-provenance fields (citation_id, claim_id, etc.) untouched for backward compat
- Made `channels` optional in useApi.ts (was required) — matches /api/retrieve which doesn't return channels
- **Build**: All remaining errors are pre-existing (MetricsResponse obsidian_ingestion_enabled mismatch, missing types in AuthContext/TenantManager/D3GraphViewer) — zero new errors from this change
- Pre-existing Citation and EvidenceLink in types/index.ts are for claim-provenance system; EvidenceItem and extended Citation fields serve the query-response explainability pipeline — different shapes, same file

## Task 5 — Fix SSE fallback to /v1/query (2026-06-11)

- Changed `fallbackToRetrieval()` from calling `executeQuery(queryText)` (→ `/api/retrieve` which strips explainability) to direct `fetchApi<RetrievalResponse>('/v1/query', { method: 'POST', body: JSON.stringify({ query: queryText }) })`
- Removed unused `executeQuery` destructuring from `useRetrieval()` — `data`, `loading`, `error` still in use
- New fallback sets `streamedData` directly from response (same shape as SSE complete event, but with full explainability fields)
- Follows same pattern as the non-streaming `/v1/query` path already in `handleSubmit` (lines 112-128)
- Error handling: catch + setStreamError with descriptive message
- Build: zero new errors (all 12 errors pre-existing, same as Tasks 1-4)
- Key insight: `fallbackToRetrieval` is called from the SSE error handler when streaming fails before any token or complete event — this is the "degraded mode" path that needs explainability data most
