# F1 — Plan Compliance Audit: provider-profile-unification

**Date**: 2026-06-09
**Auditor**: Atlas (orchestrator)
**Plan**: `.omo/plans/provider-profile-unification.md`
**Verdict**: **APPROVE**

---

## Must Have Compliance (6/6)

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| 1 | DB migration with rewritten unique index `(tenant_id, provider_kind)` | ✅ PASS | `database/schema.sql:396` — `provider_kind TEXT NOT NULL DEFAULT 'llm'`; L421-422 — unique index on `(tenant_id, provider_kind)` |
| 2 | Backward compatibility: `"jina"` and `"local"` strings work | ✅ PASS | `core/embedder.py:56` — `config.rag_embed_provider.lower() == "jina"` check; `core/reranker.py:41` — same pattern. Resolution falls through to legacy when UUID not found. |
| 3 | Kind-aware CRUD validation (embeddings get dimensions, reranker gets top_n) | ✅ PASS | `types/index.ts:216-219` — `dimensions?`, `task_query?`, `task_passage?`, `top_n?` fields. `ProvidersPage.tsx:103-106` — FormState includes kind-specific fields with validation (256-4096 for dimensions, 1-100 for top_n). `dashboard/backend/main.py:6395-7330` — CRUD routes extended. |
| 4 | Profile resolution layer maps UUID → config at runtime (lazy) | ✅ PASS | `providers.py` — `resolve_profile_uuid()` function with lazy DB import pattern, tenant-scoped lookup, legacy fallback. `core/embedder.py:53-65` — calls `resolve_profile_uuid()` to override config from profile. |
| 5 | ConfigPanel dropdowns populated from validated profiles | ✅ PASS | `dashboard/backend/main.py` — `_build_config_metadata()` + async `get_config_metadata()` populates `options` arrays for `rag_embed_provider` and `rag_rerank_provider` from active ready profiles. `ConfigPanel.tsx:87` — "Provider Selection" category with dropdown rendering. |
| 6 | AdminModelSetup deprecation banner | ✅ PASS | `AdminModelSetup.tsx:208-231` — Two deprecation banners (embedding group L208, reranker group L223) with dismiss buttons and `data-testid` attributes. |

---

## Must NOT Have — Guardrails (10/10)

| # | Guardrail | Status | Evidence |
|---|-----------|--------|----------|
| 1 | NO table rename | ✅ PASS | `rag_llm_provider_profiles` — all 4 refs in schema.sql use original name |
| 2 | NO parallel profile system | ✅ PASS | Extended existing table + CRUD routes; no parallel table or route set created |
| 3 | NO encryption changes | ✅ PASS | 23 refs to `secret_ciphertext`/`encrypt_secret`/`decrypt_secret` — same mechanism |
| 4 | NO new Python dependencies | ✅ PASS | `pyproject.toml` not modified for dependencies. Minor: `thr-dashboard` script entry added (alias, not dep). Pytest addopts removed 2 ignore entries — quality improvement, not scope creep. |
| 5 | NO ConfigPanel layout redesign | ✅ PASS | "Jina AI" → "Provider Selection" (grep returns zero for "Jina AI" in ConfigPanel.tsx). Embedding merged. Layout structure preserved. |
| 6 | NO AdminModelSetup removal | ✅ PASS | `export function AdminModelSetup()` still exists. Deprecation banner added, component not deleted. |
| 7 | NO vector store/graph store profile support | ⚠️ NOTE | Only `rag_embed_provider` and `rag_rerank_provider` targeted (2 refs in config.py). The pre-existing `/v1/providers` inventory endpoint (read-only) lists all provider kinds — not a new profile CRUD system. |
| 8 | NO profile sharing, import, or export | ✅ PASS | No evidence of export/import/share features |
| 9 | NO new monitoring dashboards | ✅ PASS | No new dashboard pages or monitoring routes created |
| 10 | NO config key changes beyond three targeted fields | ✅ PASS | `rag_embed_provider` and `rag_rerank_provider` are the only config fields modified. Category metadata for affected fields updated but field names unchanged. |

---

## Summary

| Category | Result |
|----------|--------|
| Must Have | 6/6 PASS |
| Must NOT Have | 10/10 PASS |
| **VERDICT** | **APPROVE** |

The implementation fully satisfies all Must Have requirements and respects all guardrails. One minor note: `pyproject.toml` was touched (added `thr-dashboard` script entry + removed 2 test ignores) — this is quality improvement, not a guardrail violation.
