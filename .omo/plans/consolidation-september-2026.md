# Consolidation Plan — September 2026
## Triple-Hybrid RAG: From Uncommitted Work to Accepted Production

## TL;DR

> **Summary**: Consolidate the massive September 2026 completion round (166 features, ~139k lines uncommitted) into organized git history, fix the critical gate bug, configure ai-local as the model provider, and execute the complete feature acceptance process for production readiness.
>
> **Deliverables**:
> - Organized git history on `consolidation-september` branch
> - Critical gate bug fixed (`required_metrics=[]` vulnerability)
> - ai-local configured as the local model provider (Nemotron embed/rerank, Qwen3 chat, LightOn OCR)
> - Complete feature acceptance for all 166 features
> - Production-ready Triple-Hybrid RAG for personal use
>
> **Estimated Effort**: XL (4-6 weeks for full acceptance)
> **Parallel Execution**: YES — multiple acceptance waves can run in parallel
> **Critical Path**: Fase 1 (Git) → Fase 2 (Gate Fix) → Fase 3 (Infra) → Fase 4 (Config) → Fase 5 (Acceptance) → Fase 6 (Final)

---

## Context

### Current State (as of 2026-09-18)

| Aspect | Status |
|--------|--------|
| **Git HEAD** | `42311ba` (2026-06-12) — 3 commits ahead of origin, never pushed |
| **Working tree** | 8,709 entries: 225 untracked + 430 modified + 8,054 deleted |
| **Staged deletions** | 8,053 files (venv, pyc, logs) — 1,674,622 lines |
| **Uncommitted work** | ~139k lines of new source, 21 subpackages, V001-V018 migrations |
| **Features** | 166 implemented, ALL with `validation_state: pending` |
| **Tests** | 418 test files, ~4,493 test functions |
| **Backup** | ✅ Complete: tarball (1.7GB) + GitHub branch `emergency-backup-20260918` |

### Critical Bug

`required_metrics=[]` in `evaluation/gate_binding.py` allows capability enablement without metrics. Confirmed reproduction in `.sisyphus/evidence/acceptance-contract-inventory-20260908/reproduce_empty_gate_metrics.json`.

### Infrastructure

| Component | Status | Notes |
|-----------|--------|-------|
| Docker | ✅ Running | 14 containers |
| PostgreSQL | ✅ Running | `triple-hybrid-rag-postgres` healthy on 54332 |
| ai-local | ⚠️ Down | Needs manual start: `cd /mnt/nvme1tb/repos/ai-local && uv run uvicorn server.main:app --host 127.0.0.1 --port 8000` |
| RTX 3090 | ✅ Available | 24GB VRAM, models loaded |

### Model Profile (ai-local)

| Capability | Slot | Model | Endpoint |
|-----------|------|-------|----------|
| Embeddings | `embed_nemotron` | `nvidia/llama-nemotron-embed-vl-1b-v2` | `POST /v1/embeddings` |
| Reranking | `rerank_nemotron` | `nvidia/llama-nemotron-rerank-vl-1b-v2` | `POST /v1/rerank` |
| Chat | `chat_vllm_qwen3` | `Qwen/Qwen3-8B` | `POST /v1/chat/completions` |
| Chat (fallback) | `chat_gguf_qwen3` | `Qwen/Qwen3-8B-GGUF` | `POST /v1/chat/completions` |
| OCR | `ocr_lighton` | `lightonai/LightOnOCR-2-1B` | `POST /v1/ocr` |
| OCR (alt) | `ocr_nemotron` | `nvidia/nemotron-ocr-v2` | `POST /v1/ocr` |

**Base URL**: `http://127.0.0.1:8000/v1` (no authentication)

---

## Work Objectives

### Core Objective
Transform the uncommitted September 2026 work into a production-ready, fully accepted Triple-Hybrid RAG system for personal use.

### Definition of Done
- [ ] All September work committed to `consolidation-september` branch
- [ ] Gate bug fixed with regression test
- [ ] ai-local configured and validated as model provider
- [ ] All 166 features accepted via `thr eval --acceptance-manifest`
- [ ] All tests passing (all-safe, security, dashboard)
- [ ] Wheel build and install validated
- [ ] Documentation updated (AGENTS.md, README.md)

### Must Have
- No data loss (backup already secured)
- Organized git history (not one giant commit)
- ai-local as primary provider (Jina as optional fallback)
- Feature acceptance in priority order (core → advanced)
- Regression tests for all fixes

### Must NOT Have
- No force-push to main
- No deletion of emergency backup branch
- No breaking changes to public API
- No removal of Jina provider code (keep as fallback)

---

## Fase 1: Git Consolidation (branch `consolidation-september`)

**Objective**: Organize the uncommitted work into logical commits.

### Tasks

- [ ] 1. Create `consolidation-september` branch from `main`
  - **Command**: `git checkout -b consolidation-september`
  - **Verify**: `git branch --show-current` returns `consolidation-september`

- [ ] 2. Commit cleanup: staged deletions (venv, pyc, logs)
  - **Command**: `git commit -m "chore: remove venv, pycache, and logs from tracking"`
  - **Files**: 8,054 deletions
  - **Verify**: `git status --porcelain | grep '^D' | wc -l` returns 0

- [ ] 3. Commit core: `src/`, `database/migrations/`, `database/schema.sql`
  - **Command**: `git add src/ database/ && git commit -m "feat: September 2026 completion round - core source and migrations"`
  - **Files**: ~266 source files, 18 migrations
  - **Verify**: `git ls-files src | wc -l` returns ~266

- [ ] 4. Commit tests: `tests/`, `scripts/`
  - **Command**: `git add tests/ scripts/ && git commit -m "test: September 2026 completion round - test suite and scripts"`
  - **Files**: ~450 test files, 25 scripts
  - **Verify**: `git ls-files tests | wc -l` returns ~450

- [ ] 5. Commit dashboard: `dashboard/` (backend, frontend, htmx)
  - **Command**: `git add dashboard/ && git commit -m "feat: September 2026 completion round - dashboard"`
  - **Files**: ~222 dashboard files
  - **Verify**: `git ls-files dashboard | wc -l` returns ~222

- [ ] 6. Commit docs: `docs/`, `README.md`, `AGENTS.md`, config files
  - **Command**: `git add docs/ README.md AGENTS.md pyproject.toml uv.lock docker-compose.yml .gitignore && git commit -m "docs: September 2026 completion round - documentation and config"`
  - **Files**: ~66 docs, config files
  - **Verify**: `git status --porcelain` returns minimal or empty

- [ ] 7. Push branch to GitHub
  - **Command**: `git push -u origin consolidation-september`
  - **Verify**: `git ls-remote --heads origin | grep consolidation-september` returns branch

### QA
- **Test**: After each commit, run `git status --porcelain` to verify expected files remain
- **Evidence**: `git log --oneline` shows 6 organized commits
- **Rollback**: `git reset --hard HEAD~N` to undo N commits

---

## Fase 2: Critical Gate Bug Fix

**Objective**: Fix the `required_metrics=[]` vulnerability.

### Tasks

- [ ] 8. Locate the bug in `evaluation/gate_binding.py`
  - **File**: `src/triple_hybrid_rag/evaluation/gate_binding.py`
  - **Search**: `required_metrics` validation logic
  - **Verify**: Bug reproduction confirmed in `.sisyphus/evidence/acceptance-contract-inventory-20260908/reproduce_empty_gate_metrics.json`

- [ ] 9. Implement fix: reject empty `required_metrics` when gate requires metrics
  - **Change**: Add validation that `required_metrics` cannot be empty if the capability has metric acceptance requirements
  - **Code**: Add check in gate binding validation
  - **Verify**: Empty metrics now rejected with clear error

- [ ] 10. Add regression test
  - **File**: `tests/test_gate_metric_contract.py`
  - **Test**: `test_empty_required_metrics_rejected`
  - **Verify**: Test fails before fix, passes after

- [ ] 11. Run validation suite
  - **Commands**:
    - `uv run pytest tests/test_gate_metric_contract.py -v`
    - `uv run python scripts/run_test_group.py --group all-safe --block-network`
    - `uv run python scripts/run_test_group.py --group dashboard --block-network`
  - **Verify**: All tests pass

### QA
- **Test**: Regression test proves bug is fixed
- **Evidence**: Test output showing empty metrics rejected
- **Rollback**: Revert commit if tests fail

---

## Fase 3: Infrastructure Setup

**Objective**: Ensure all infrastructure is running.

### Tasks

- [ ] 12. Verify PostgreSQL is running
  - **Command**: `docker ps | grep postgres`
  - **Expected**: `triple-hybrid-rag-postgres` healthy on 54332
  - **If missing**: `docker compose up -d postgres`

- [ ] 13. Start ai-local server
  - **Command**: `cd /mnt/nvme1tb/repos/ai-local && uv run uvicorn server.main:app --host 127.0.0.1 --port 8000`
  - **Background**: Run in background or separate terminal
  - **Verify**: `curl http://127.0.0.1:8000/health` returns 200

- [ ] 14. Verify ai-local models are loaded
  - **Command**: `curl http://127.0.0.1:8000/v1/models`
  - **Expected**: `embed_nemotron`, `rerank_nemotron`, `chat_vllm_qwen3`, `ocr_lighton` in list
  - **If missing**: Wait for models to load or restart ai-local

- [ ] 15. Test ai-local endpoints
  - **Embeddings**: `curl -X POST http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' -d '{"model": "embed_nemotron", "input": ["test"]}'`
  - **Rerank**: `curl -X POST http://127.0.0.1:8000/v1/rerank -H 'Content-Type: application/json' -d '{"model": "rerank_nemotron", "query": "test", "documents": ["doc1"]}'`
  - **OCR**: `curl -X POST http://127.0.0.1:8000/v1/ocr -H 'Content-Type: application/json' -d '{"model": "ocr_lighton", "image": "base64..."}'`
  - **Verify**: All return 200 with valid responses

### QA
- **Test**: All endpoints return 200
- **Evidence**: curl outputs showing valid responses
- **Rollback**: Stop ai-local if issues

---

## Fase 4: Configuration Update

**Objective**: Configure triple-hybrid-rag to use ai-local.

### Tasks

- [ ] 16. Update `.env` with ai-local configuration
  - **File**: `.env`
  - **Changes**:
    ```
    LOCAL_VRAG_API_BASE=http://127.0.0.1:8000/v1
    RAG_EMBED_PROVIDER=local_vrag
    RAG_RERANK_PROVIDER=local_vrag
    RAG_LLM_PROVIDER=local_vrag
    RAG_OCR_PROVIDER=local_vrag
    RAG_OCR_BACKEND=lighton
    ```
  - **Verify**: `grep LOCAL_VRAG_API_BASE .env` returns correct URL

- [ ] 17. Validate configuration loads
  - **Command**: `uv run python -c "from triple_hybrid_rag.config import get_settings; s = get_settings(); print(s.local_vrag_api_base)"`
  - **Expected**: `http://127.0.0.1:8000/v1`
  - **Verify**: No errors, correct URL printed

- [ ] 18. Test embedding with ai-local
  - **Command**: `uv run python -c "from triple_hybrid_rag.core.local_vrag_embedder import LocalVRAGEmbedder; e = LocalVRAGEmbedder(); print(e.embed(['test']))"`
  - **Verify**: Returns embedding vector

- [ ] 19. Test rerank with ai-local
  - **Command**: `uv run python -c "from triple_hybrid_rag.core.local_vrag_reranker import LocalVRAGReranker; r = LocalVRAGReranker(); print(r.rerank('query', ['doc1', 'doc2']))"`
  - **Verify**: Returns reranked results

### QA
- **Test**: All provider tests pass
- **Evidence**: Test outputs showing valid responses
- **Rollback**: Revert `.env` changes

---

## Fase 5: Feature Acceptance (166 features)

**Objective**: Execute complete acceptance for all features.

### Wave 1: Core Retrieval (IDs 1-4, 21-22)
**Priority**: CRITICAL — Base of the system

- [ ] 20. Accept ID 1: Lexical retrieval (Postgres FTS)
- [ ] 21. Accept ID 2: Semantic retrieval (pgvector HNSW)
- [ ] 22. Accept ID 3: Graph retrieval (SQL CTE)
- [ ] 23. Accept ID 4: RRF fusion
- [ ] 24. Accept ID 21: Context packing
- [ ] 25. Accept ID 22: Hierarchical retrieval

**For each**: Run `thr eval --acceptance-manifest <manifest>` + import evidence

### Wave 2: Ingestion Core (IDs 23-33, 38)
**Priority**: CRITICAL — Document processing

- [ ] 26-38. Accept IDs 23-33, 38 (chunking, receipts, OCR, embedding cache, etc.)

### Wave 3: Graph Core (IDs 41, 47, 49, 58)
**Priority**: HIGH — Knowledge graph

- [ ] 39-42. Accept IDs 41, 47, 49, 58 (SQL store, fallback, entity extraction, claim chains)

### Wave 4: Tenant/Security (IDs 141-146)
**Priority**: HIGH — Security baseline

- [ ] 43-48. Accept IDs 141-146 (isolation, redaction, observability, query traces)

### Wave 5: Memory (IDs 100, 106-107)
**Priority**: MEDIUM — State management

- [ ] 49-51. Accept IDs 100, 106-107 (Postgres memory, selective forgetting, index/log)

### Wave 6: Dashboard (IDs 123-134)
**Priority**: MEDIUM — User interface

- [ ] 52-63. Accept IDs 123-134 (RAG Studio, MCP, HTMX, wizard, etc.)

### Wave 7: Governance (IDs 125, 135-140, 154-160)
**Priority**: MEDIUM — Quality gates

- [ ] 64-76. Accept IDs 125, 135-140, 154-160 (CLI, eval framework, capability registry, etc.)

### Wave 8: Advanced Retrieval (IDs 5-20)
**Priority**: LOW — Enhanced features

- [ ] 77-92. Accept IDs 5-20 (BM25, SPLADE, HyDE, Self-RAG, etc.)

### Wave 9: Graph Advanced (IDs 42-46, 48-57, 59-63)
**Priority**: LOW — Advanced graph

- [ ] 93-108. Accept IDs 42-46, 48-57, 59-63 (PuppyGraph, Neo4j, event sourcing, etc.)

### Wave 10: Agents (IDs 64-75)
**Priority**: LOW — Agent orchestration

- [ ] 109-120. Accept IDs 64-75 (ReAct, adversarial, orchestration, etc.)

### Wave 11: Analytics (IDs 76-86)
**Priority**: LOW — Quantitative analytics

- [ ] 121-131. Accept IDs 76-86 (Monte Carlo, Bayesian, EVT, etc.)

### Wave 12: Web (IDs 108-118)
**Priority**: LOW — Web intelligence

- [ ] 132-142. Accept IDs 108-118 (search, feeds, Bluesky, prediction markets)

### Wave 13: Vault/Export (IDs 119-122)
**Priority**: LOW — Knowledge export

- [ ] 143-146. Accept IDs 119-122 (wiki export, vault lint, answer filing)

### Wave 14: Cross-cutting (IDs 161-168)
**Priority**: LOW — Architectural patterns

- [ ] 147-154. Accept IDs 161-168 (strategy pattern, IPC, dual-DB, etc.)

### Acceptance Process (per feature)

For each feature ID:
1. **Prepare manifest**: Create `.sisyphus/evidence/feature-<id>/manifest.json`
2. **Run acceptance**: `uv run thr eval --acceptance-manifest <manifest> --artifact-root .sisyphus/evidence/feature-<id> --tenant <tenant-id>`
3. **Validate**: Check output for `status: pass`
4. **Import**: Add `--persist-acceptance` to publish gate
5. **Verify**: `thr eval-gates --feature <id>` shows accepted

### QA
- **Test**: Each feature has acceptance evidence
- **Evidence**: `.sisyphus/evidence/feature-<id>/` contains manifest and results
- **Rollback**: Remove acceptance gate if issues

---

## Fase 6: Final Consolidation

**Objective**: Finalize the consolidation.

### Tasks

- [ ] 155. Run full test suite
  - **Commands**:
    - `uv run python scripts/run_test_group.py --group all-safe --block-network`
    - `uv run python scripts/run_test_group.py --group dashboard --block-network`
    - `uv run pytest -m security --block-network`
  - **Verify**: All tests pass

- [ ] 156. Build and validate wheel
  - **Commands**:
    - `uv build`
    - `uv pip install dist/*.whl --force-reinstall`
  - **Verify**: Wheel installs and imports correctly

- [ ] 157. Update documentation
  - **Files**: `AGENTS.md`, `README.md`
  - **Changes**: Fix stale claims (CLI surface, graph backend default, pytest addopts)
  - **Verify**: Documentation matches code

- [ ] 158. Align FEATURE_LEDGER.md with feature_implementation_matrix.json
  - **File**: `docs/FEATURE_LEDGER.md`
  - **Change**: Update lifecycle labels to match implementation matrix
  - **Verify**: No contradictions

- [ ] 159. Decide on branch default and merge
  - **Options**: Merge `consolidation-september` to `main`, or keep as separate branch
  - **Command**: `git checkout main && git merge consolidation-september` (if merging)
  - **Verify**: Main branch has all changes

- [ ] 160. Push final to GitHub
  - **Command**: `git push origin main` (or `git push origin consolidation-september`)
  - **Verify**: Remote has final state

### QA
- **Test**: Full suite passes
- **Evidence**: Test outputs, wheel install log
- **Rollback**: Revert merge if issues

---

## Dependency Matrix

| Fase | Depends On | Blocks |
|------|-----------|--------|
| Fase 1 | Fase 0 (backup) | Fases 2-6 |
| Fase 2 | Fase 1 | Fases 5-6 |
| Fase 3 | None | Fases 4-5 |
| Fase 4 | Fase 3 | Fase 5 |
| Fase 5 | Fases 1-4 | Fase 6 |
| Fase 6 | Fase 5 | None |

---

## Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| Data loss | Backup secured (tarball + GitHub branch) |
| ai-local down | Start command documented, can restart anytime |
| Model unloading | Models reload on first request (lazy loading) |
| Test failures | Rollback plan for each phase |
| Acceptance blocked | Prioritize core features first, advanced later |

---

## Evidence Ledger

| Phase | Evidence Location |
|-------|-----------------|
| Fase 0 | `/mnt/nvme1tb/backups/triple-hybrid-rag/`, GitHub `emergency-backup-20260918` |
| Fase 1 | Git log on `consolidation-september` branch |
| Fase 2 | `tests/test_gate_metric_contract.py`, test outputs |
| Fase 3 | curl outputs, `docker ps` |
| Fase 4 | `.env`, config validation output |
| Fase 5 | `.sisyphus/evidence/feature-<id>/` for each feature |
| Fase 6 | Test outputs, wheel install log, updated docs |

---

## Notes

- **ai-local models**: If models unload due to inactivity, they reload on first request (lazy loading). No action needed.
- **PostgreSQL**: Already running and healthy. No action needed.
- **Jina fallback**: Jina provider code remains available as fallback. Do not remove.
- **Personal use**: This plan optimizes for solid, reliable personal use, not enterprise scale.
