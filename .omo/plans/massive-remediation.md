# Massive Remediation Plan — 18-Issue Audit Fix

**Provenance**: Produced by `/hyperplan` — 4-member adversarial team (risk-auditor, wave-planner, dependency-mapper, shortcut-finder) across 3 cross-critique rounds, distilled by lead, finalized by plan agent.

**Baseline**: `/tmp/ulw-20260607-011857.md` (Oracle-verified audit: 18 issues, 193 lines)
**Date**: 2026-06-07
**Status**: Ready for implementation

---

## Safety Policy (3-Tier — All Members Agreed)

| Tier | Scope | Policy | 
|------|-------|--------|
| **1 — Public API** | Functions/classes with callers | Deprecate → warn → remove after 1 cycle |
| **2 — Dead Code** | Zero production imports after grep verification | Remove directly |
| **3 — Orphaned Docs** | Stale files referencing wrong codebase | Remove directly |

**Cardinal Rule**: Do NOT delete/remove/break existing working features. Every fix must preserve all current functionality. No regressions.

---

## Wave 0: Foundation Cascade Breakers (~4h, 5 parallel tasks)

Tasks 1-5 can all start simultaneously — no cross-dependencies.

### Task 1: Add thr-dashboard entry point
- **Effort**: <5 min | **Category**: quick | **Parallel**: yes (independent)
- **File**: `pyproject.toml` — add `thr-dashboard = "triple_hybrid_rag.dev:main"` to `[project.scripts]`
- **Verify**: `uv run thr-dashboard --print-command` prints start commands

### Task 2: Fix GRAPH_LAYERS cascade (tigergraph.py broken import)
- **Effort**: <1h | **Category**: unspecified-high | **Parallel**: yes
- **Files**: `graph/schema.py` (add GRAPH_LAYERS tuple, validate_graph_layer(), BitemporalFact), `config.py` (add 8 TigerGraph fields), `graph/__init__.py` (export TigerGraphClient)
- **Verify**: test_tigergraph.py, test_bitemporal.py, test_hierarchical_graph.py pass collection

### Task 3: Fix BatchRetrievalConfig cascade
- **Effort**: <30min | **Category**: unspecified-high | **Parallel**: yes
- **Files**: `retrieval/batch.py` (add BatchRetrievalConfig alias for BatchConfig, add BatchRetrievalPlanner class)
- **Verify**: 11 cascading test files pass collection

### Task 4: Implement get_feature_flag_report() + validate_runtime_config_overrides()
- **Effort**: <30min | **Category**: unspecified-high | **Parallel**: yes
- **Files**: `config.py` (add 2 functions — introspect RAGConfig.model_fields, validate overrides)
- **Verify**: test_rollback.py, test_feature_flags.py pass collection

### Task 5: Fix rag.py ingest + 10 missing symbols across 8 modules
- **Effort**: <1h | **Category**: deep | **Parallel**: yes
- **Part A**: `rag.py:103` — swap `_load_text_file(path)` → use DocumentLoader from ingestion/loaders.py
- **Part B**: Add missing symbols: SourceKind (types.py), PuppyGraphError (puppygraph.py), AdvancedQueryIntent (query_planner.py), AdaptiveFusion alias (fusion.py), ObsidianParseRequest export (ingestion/__init__.py), LangfuseRetrievalObservabilitySink (observability.py), SelfRAGReflection (self_rag.py), register_rerank_stage (reranker.py), fix GLMOCR key (ocr_backends)
- **Verify**: All remaining non-cascade test files pass collection

### Wave 0 Completion Gate
`uv run pytest --collect-only` reports zero collection errors. All 230+ tests discoverable.

---

## Wave 1: Integration Bridge (~6h, 4 parallel tasks)

All depend on Wave 0 completion.

### Task 6: Config consolidation
- **Effort**: 1-2h | **Dependencies**: Task 2, Task 4
- **Files**: `config.py` (merge rag_image_ingestion_mode → rag_ocr_mode with deprecation redirect; add 7 rag_obsidian_* Field definitions)
- **Verify**: Obsidian config fields accessible; deprecation warning on old field access

### Task 7: CLI governance subcommands
- **Effort**: 2-4h | **Dependencies**: None (governance framework already complete)
- **Files**: `cli.py` (add 8 subparsers: doctor, lint, graph-check, provenance-check, eval-gates, export-wiki, stale-claims, db-migrate; shared _add_common_flags() helper; _run_governance() handler; wire into main())
- **Verify**: `uv run thr governance doctor --tenant default` produces valid GovernanceReport

### Task 8: Web __init__.py exports
- **Effort**: <30min | **Dependencies**: None
- **Files**: `web/__init__.py` (add prediction_markets exports: MarketOdds, MarketSource, OutcomeOdds, PredictionMarketClient; add institutional_monitor exports: InstitutionalMonitor, MonitorResult, PageChange, PageSnapshot, WebhookCallback, build_institutional_monitor)
- **Verify**: `python -c "from triple_hybrid_rag.web import PredictionMarketClient, InstitutionalMonitor"` works

### Task 9: Dashboard history DDL + route rewrite
- **Effort**: 1-2h | **Dependencies**: None
- **Files**: `database/schema.sql` (add rag_query_traces DDL), `dashboard/backend/main.py` (replace module-level query_history list with asyncpg queries; follow SessionStore pattern for in-memory fallback)
- **Verify**: History persists across backend restarts

### Wave 1 Completion Gate
Governance CLI works. Obsidian config fields exist. Web packages export all modules. History persists.

---

## Wave 2: Feature Recovery (~15h, 3 parallel tasks)

All depend on Waves 0+1 completion.

### Task 10: Obsidian/vault dashboard integration
- **Effort**: 6.5-10.5h (2 workers max: backend ∥ frontend) | **Dependencies**: Task 5, Task 6
- **Backend**: `dashboard/backend/main.py` — replace 5 stub functions (lines 4750-4834) with real library calls to ingestion/obsidian.py, ingestion/obsidian_sync.py, ingestion/obsidian_graph.py. Gate behind rag_obsidian_ingestion_enabled flag (default off).
- **Frontend**: New `ObsidianVaultManager.tsx` component, add to `Sidebar.tsx`, `App.tsx` switch, `types/index.ts` Page union
- **Verify**: `/v1/obsidian/sync/local` POST returns real data; frontend renders vault manager

### Task 11: CLI retrieval flags + from_rag_config fixes
- **Effort**: 4-8h | **Dependencies**: Task 3
- **Part A**: `cli.py` retrieve subparser — add 17 flags (--hyde, --query-expansion, --splade, --diversity, --context-compression, --strategy, --self-rag, --agentic-rag, --corrective-rag, --no-cache, --observability, --pipeline-preset, plus sub-flags)
- **Part B**: `retrieval/service.py` — fix 4 broken from_rag_config() calls on DiversityConfig, CompressionConfig, BatchConfig, RetrievalObservabilityExporter
- **Verify**: `uv run thr retrieve "test" --help` shows all 17 flags; from_rag_config() calls work

### Task 12: Dead code removal + PPTX loader
- **Effort**: 2-4h | **Dependencies**: Task 5
- **Files**: Delete `ingestion/semantic_chunker.py` + 3 test classes (Tier 2 — verified zero production imports). Deprecate `graph/blind_voting.py` (zero imports, superseded by voting.py). Add PPTX loader to `ingestion/loaders.py` (FileType.PPTX, ext_map entries, _load_pptx() method). Fix .doc/.xls (add conversion libs or clear error messages).
- **Verify**: grep shows zero production references to deleted modules; PPTX ingestion works

### Wave 2 Completion Gate
Obsidian dashboard works (behind flag). CLI has full retrieval flag set. Dead code removed. PPTX supported.

---

## Wave 3: Cleanup + Gate (~3h, 3 parallel tasks)

All depend on Waves 0-2 completion.

### Task 13: Graph __init__.py exports
- **Effort**: 1-2h | **Dependencies**: Task 2
- **Files**: `graph/__init__.py` — export all 19 of 23 non-init modules (backends, voting, event_sourcing, ontology_suggestions, cascade_reeval, etc.)
- **Verify**: All 24 graph modules importable from package

### Task 14: Unsilence test files + Final QA
- **Effort**: 1h | **Dependencies**: Task 4
- **Files**: Delete `tests/test_config_migration.py` and `tests/test_runtime_config_audit.py` (Tier 2 — symbols never existed in this repo). Remove `addopts` ignore entries from `pyproject.toml`.
- **Verify**: Zero ignored test files. Full suite: `uv run ruff check && uv run mypy src/ && uv run pytest`

### Task 15: FEATURE_LEDGER update
- **Effort**: <1h | **Dependencies**: Task 6
- **Files**: `docs/FEATURE_LEDGER.md` — update ~44 false ABSENTs to DONE. Only 4 remain genuinely absent.
- **Verify**: `grep -c "ABSENT" docs/FEATURE_LEDGER.md` ≤ 5

### Wave 3 Completion Gate
All tests green. Lint clean. Mypy clean. Feature ledger accurate. All exports visible.

---

## Wave 4: Documentation (~2h, 2 parallel tasks)

Cleanup only — no code changes.

### Task 16: Infrastructure decision
- **Effort**: Quick | **Dependencies**: None
- **Action**: Verify zero production imports of ipc.py, docker_runtime.py, loop_manager.py. Mark as SCAFFOLD in FEATURE_LEDGER. Decide: keep (if containerized workers planned) or remove (if single-process).
- **Verify**: Decision documented in FEATURE_LEDGER

### Task 17: Documentation cleanup
- **Effort**: 1-2h | **Dependencies**: Task 16
- **Files**: `git rm -r docs/legacy-implementation/` (20 stale files). Rewrite `docs/ARCHITECTURE.md` (currently identical to legacy — references voice_agent.rag2). Audit stale root docs/.
- **Verify**: No stale references to deleted modules; architecture doc matches current code

---

## Execution Summary

| Wave | Tasks | Parallel Workers | Est. Wall Clock | Gate |
|------|-------|-----------------|-----------------|------|
| 0 | 5 | 5 | ~1h | All tests discoverable |
| 1 | 4 | 4 | ~4h | Governance CLI + History + Exports |
| 2 | 3 | 3 (2 for obsidian) | ~8h | Obsidian dashboard + Retrieval CLI |
| 3 | 3 | 3 | ~2h | Full suite green + ledger accurate |
| 4 | 2 | 2 | ~1h | Documentation clean |
| **Total** | **17** | **4 avg** | **~16h** | **All 18 issues resolved** |

**Critical Path**: Task 2 → Task 6 → Task 10 → Task 13 → Task 14 (~10h)
**Commit Strategy**: 1 commit per wave (5 commits total), atomic and revertable.
