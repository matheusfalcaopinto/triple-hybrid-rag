# Learnings

## 2026-05-07 Task 1 contract baseline
- Backend `/v1/ingestion/jobs` currently reconstructs workflow-row jobs from `metadata.dashboard_job`; top-level `entity_extraction_*` metadata does not hydrate into v1 job payloads.
- Review Queue API/UI filters include tenant/status/entity/relation/document paths, but there is no object-side filter contract wired through the frontend filter form or backend route/repository call.
- `/v1/query` currently reports unconfigured generation as `generation_status=unconfigured`; the new baseline expects retrieval-only no-provider to be represented as generation `not_run` without a fake generated answer.
- Score serialization/ranking currently coerces missing rerank scores to `0.0` and falls back from legitimate `final_score=0.0` to RRF, so missing and real zero are not distinguishable.
- Frontend FileUpload still reads entity counts from `job.result.entities` instead of explicit `entity_extraction_status/result/error` fields; zero and failed extraction states render as blank/completed.

## 2026-05-07 Task 2 entity ingestion seam
- Canonical ingestion now owns the entity extraction stage after storage/evidence and persists `entity_extraction_status`, `entity_extraction_result`, and `entity_extraction_error` through workflow metadata and dashboard job payloads.
- Entity repair rehydrates tenant-scoped `rag_child_chunks` rows by document/chunk IDs before calling `EntityRelationExtractor` and `GraphEntityStore.store()`, so CLI/dashboard callers converge on durable chunks instead of in-memory upload chunks.
- `GraphEntityStore.store()` remains the canonical persistence path for entities, mentions, candidate facts, claims, and evidence links; extraction does not insert `rag_relations` directly.

## 2026-05-07 Task 4 object facts
- Review Queue now defaults to active review states (`candidate_pending`, `review_required`, `conflict_detected`) when no status filter is provided; terminal states remain visible only through explicit status filters.
- Extraction write-time canonical fields must use `canonicalize_fact_term()` for endpoints and `canonicalize_predicate()` for predicates so dashboard entity/object filters match mixed-case object values consistently.

## 2026-05-07 Task 3 entity ingestion UI
- Dashboard backend job serialization already includes `entity_extraction_status`, `entity_extraction_result`, and `entity_extraction_error`; no backend edit was needed for this task.
- FileUpload should treat `entity_extraction_result.entities` as the canonical displayed count, including `0`, and should not fall back to `job.result.entities` for extraction truth.
- Focused FileUpload tests can mock `/api/info` plus `/v1/ingestion/jobs` directly; the TenantProvider also needs `/api/tenants` mocked.

## 2026-05-07 Task 4 ReviewQueue object filter frontend
- Review Queue preserves the existing `entity` filter as subject-or-object search while the explicit Object input maps separately to the `object` candidate-fact query parameter.
- `candidateFactQueryString()` is the shared frontend seam that must know about new Review Queue query parameters; adding only component state is insufficient.

## 2026-05-07 Task 5 Claims/Evidence hydration
- Claim API payloads need hydrated `evidence`, `citations`, and `evidence_state` fields in addition to `evidence_ids`; `evidence_ids` alone is insufficient for the Claims/Evidence workflow.
- Evidence hydration should read tenant-scoped `rag_evidence_links` and only surface persisted quote/snippet metadata or source chunk spans; orphan links become `missing_evidence` with empty evidence/citation arrays.
- The Claims/Evidence workflow page should flatten `claim.evidence` and `claim.citations` into `ClaimEvidenceInspector`; otherwise the route renders claim rows while evidence and citation sections remain permanently empty.

## 2026-05-07 Task 6 Query Explorer answer states
- `/v1/query` no-provider answer generation should use `answer_status=retrieval_only`, `generation_status=not_run`, `verification_status=not_run`, and explanatory `metadata.answer_generation.reason=llm_unconfigured` without fabricating answer text.
- Answer verification still owns `verification_status=not_run` for non-generated answers; generated mocked-provider tests should disable the optional LLM judge explicitly when verifying deterministic citation success.
- RagStudio can distinguish no-provider retrieval-only responses from generated responses with existing `badge`, `provider-chip`, and answer-card patterns; no layout or design-token changes are needed for this state/copy fix.

## 2026-05-07 Task 7 score propagation
- `/v1/query` should serialize unavailable rerank/final values through a nullable score helper, not `_safe_float`, because `_safe_float` intentionally defaults missing numeric fields to `0.0` for legacy payloads.
- Parent expansion must copy `rerank_score` and `final_score` alongside channel/RRF scores; otherwise computed graph/rerank/final values disappear before API serialization.
- Frontend score display should resolve result-level scores with nullish checks so explicit `0` remains `0.000` and only missing/null values fall back to `rerank_scores`.

## 2026-05-07 Task 8 mocked dashboard regression
- `task34-mocked-dashboard-contract.spec.ts` remains the canonical mocked dashboard route harness for deterministic browser coverage; extending it keeps `npm run test:e2e:mocked-contract` aligned with the package script.
- Task 8 coverage asserts explicit entity extraction fields for both `3` and `0` entities, so legacy `job.result.entities` fallback regressions are caught in the browser flow.
- The mocked RAG edge response intentionally includes zero result scores plus nonzero `rerank_scores` fallback entries to catch score display regressions where legitimate `0` is replaced by fallback values.
- Review Queue and Claims/Evidence mocked routes can cover object-side facts, persisted evidence/citations, and explicit missing-evidence states without requiring a real backend or provider.

## 2026-05-07 Task 9 docs and verification
- Contract docs now describe only implemented dashboard repair behavior: extraction fields, retrieval-only/generated query states, score missing-vs-zero handling, Review Queue object filters/lifecycle, and Claims/Evidence hydration states.
- No additive schema note was needed for Task 9 because Tasks 2-8 already verified the existing schema and migration paths through focused backend tests.
- Full focused Definition-of-Done verification passed in one run, with docs/OpenAPI evidence saved separately from backend/frontend/e2e evidence.
