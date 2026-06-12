# Remove AI Slops Compliance Fix

## TL;DR
> **Summary**: Make the repository baseline green before running `remove-ai-slops` by completing missing config surfaces and deterministic analytics APIs that current tests already treat as contracts.
> **Deliverables**:
> - Complete `RAGConfig` + `.env.example` missing flag/provider inventory.
> - Full deterministic analytics implementations for enhanced/advanced/Bayesian APIs expected by tests.
> - Focused green gates proving collection/import/config/lint/type/test readiness.
> **Effort**: Large
> **Parallel**: YES - 4 waves
> **Critical Path**: Task 1 → Tasks 2-4 → Task 5 → Task 6 → Final Verification

## Context
### Original Request
Plan a compliance fix so the `remove-ai-slops` command can safely run after baseline blockers are fixed.

### Interview Summary
- User chose **make baseline green**, not narrow cleanup scope.
- User chose **Config + env example** for config documentation scope.
- User chose **Focused green gates** as acceptance bar.
- User chose **Full missing config surface**, not only first-order blockers.
- User chose **Full implementations** for analytics APIs, not import-only compatibility shims.

### Metis Review (gaps addressed)
- Tests are contracts: do not weaken, skip, xfail, or delete existing tests.
- No new dependencies; use deterministic local implementations with existing stdlib/numpy stack.
- Leave global pytest ignores unchanged.
- Do not run `remove-ai-slops` inside this plan.
- Acceptance must use exact commands, including full collection clean plus focused tests.

## Work Objectives
### Core Objective
Make focused baseline gates green so `remove-ai-slops` can run behavior-locked cleanup in a later workflow.

### Deliverables
- `src/triple_hybrid_rag/config.py`: missing config fields with explicit types/defaults/descriptions.
- `.env.example`: matching uppercase env variables for every added config field.
- `src/triple_hybrid_rag/analytics/*.py`: full deterministic implementations for expected enhanced/advanced/Bayesian APIs.
- `src/triple_hybrid_rag/analytics/__init__.py`: re-export new public analytics symbols.

### Definition of Done (verifiable conditions with commands)
```bash
uv run pytest --collect-only tests/ -q
uv run pytest tests/test_analytics_enhanced.py tests/test_analytics_advanced.py tests/test_bayesian_do_calculus.py tests/test_monte_carlo_enhanced.py -q
uv run ruff check src/triple_hybrid_rag/config.py src/triple_hybrid_rag/analytics tests/test_analytics_enhanced.py tests/test_analytics_advanced.py tests/test_bayesian_do_calculus.py tests/test_monte_carlo_enhanced.py
uv run mypy src/triple_hybrid_rag/config.py src/triple_hybrid_rag/analytics
```
Expected: all commands exit 0; no collection errors; no ImportError; no missing `RAGConfig` attribute errors.

### Must Have
- Full local deterministic analytics behavior; `external_services_used` remains `False` in records.
- Existing lower-level APIs remain backwards-compatible.
- `.env.example` values match config defaults.
- Config field names remain snake_case in `RAGConfig`, uppercase in `.env.example`.

### Must NOT Have
- No `remove-ai-slops` execution.
- No test weakening/skipping/xfail/deletion.
- No new dependencies or lockfile changes.
- No Docker, live provider calls, DB migrations, commits, or destructive git operations.
- No edits to `.env`.
- No changes to pytest global ignores/addopts.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: tests-after, because failing tests already define the contracts.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.omo/evidence/task-{N}-{slug}.{ext}`

## Missing Config Inventory
Add all fields below to `RAGConfig` using `Field(default=..., description=...)`, then mirror in `.env.example`.

| Field | Type | Default | Env var | Reference / Reason |
|---|---:|---|---|---|
| `rag_budget_enforcer_enabled` | bool | `False` | `RAG_BUDGET_ENFORCER_ENABLED=false` | `src/triple_hybrid_rag/agents/budget_enforcer.py` LSP missing attr |
| `rag_runtime_audit_trail_enabled` | bool | `False` | `RAG_RUNTIME_AUDIT_TRAIL_ENABLED=false` | `src/triple_hybrid_rag/core/runtime_audit.py:84` |
| `rag_session_state_management_enabled` | bool | `False` | `RAG_SESSION_STATE_MANAGEMENT_ENABLED=false` | `src/triple_hybrid_rag/core/session_manager.py:98` |
| `rag_brier_calibration_enabled` | bool | `False` | `RAG_BRIER_CALIBRATION_ENABLED=false` | `src/triple_hybrid_rag/evaluation/brier_calibration.py` LSP missing attr |
| `rag_evidence_chain_confidence_enabled` | bool | `False` | `RAG_EVIDENCE_CHAIN_CONFIDENCE_ENABLED=false` | `src/triple_hybrid_rag/graph/evidence_chain_confidence.py` LSP missing attr |
| `rag_evt_enhanced_enabled` | bool | `False` | `RAG_EVT_ENHANCED_ENABLED=false` | `tests/test_analytics_enhanced.py:28` |
| `rag_hmm_enhanced_enabled` | bool | `False` | `RAG_HMM_ENHANCED_ENABLED=false` | `tests/test_analytics_enhanced.py:32` |
| `rag_infotheory_enhanced_enabled` | bool | `False` | `RAG_INFOTHEORY_ENHANCED_ENABLED=false` | `tests/test_analytics_enhanced.py:36` |
| `rag_model_swap_enabled` | bool | `False` | `RAG_MODEL_SWAP_ENABLED=false` | `src/triple_hybrid_rag/core/model_swap.py:147` |
| `rag_model_swap_drain_timeout` | float | `30.0` | `RAG_MODEL_SWAP_DRAIN_TIMEOUT=30.0` | `src/triple_hybrid_rag/core/model_swap.py:232` |
| `rag_model_swap_allowed_models` | str | `""` | `RAG_MODEL_SWAP_ALLOWED_MODELS=` | `src/triple_hybrid_rag/core/model_swap.py:265` expects comma string |
| `rag_active_model_variant` | str | `""` | `RAG_ACTIVE_MODEL_VARIANT=` | `src/triple_hybrid_rag/core/model_swap.py:127` |
| `rag_file_back_synthesis_enabled` | bool | `False` | `RAG_FILE_BACK_SYNTHESIS_ENABLED=false` | `src/triple_hybrid_rag/ingestion/file_back_synthesis.py` LSP missing attr |
| `rag_memory_compression_enabled` | bool | `False` | `RAG_MEMORY_COMPRESSION_ENABLED=false` | `src/triple_hybrid_rag/memory_compression.py` LSP missing attr |
| `rag_code_ingestion_enabled` | bool | `False` | `RAG_CODE_INGESTION_ENABLED=false` | `tests/test_code_ingestion_contract.py` expects disabled default |
| `rag_code_ingestion_mode` | str | `"disabled"` | `RAG_CODE_INGESTION_MODE=disabled` | `tests/test_code_ingestion_contract.py:92` |
| `rag_graph_store_provider` | str | `"postgres"` | `RAG_GRAPH_STORE_PROVIDER=postgres` | `tests/test_tigergraph.py:336`, `tests/test_neo4j_adapter.py:382` |
| `rag_vector_store_provider` | str | `"postgres"` | `RAG_VECTOR_STORE_PROVIDER=postgres` | `tests/contracts/test_provider_contracts.py:71` |
| `rag_lexical_store_provider` | str | `"bm25"` | `RAG_LEXICAL_STORE_PROVIDER=bm25` | `tests/contracts/test_provider_contracts.py:133` |
| `rag_workflow_provider` | str | `"db"` | `RAG_WORKFLOW_PROVIDER=db` | `tests/test_workflow_jobs.py:642` |
| `rag_bm25_enabled` | bool | `True` | `RAG_BM25_ENABLED=true` | BM25 lexical feature test surface |
| `rag_context_compression_enabled` | bool | `False` | `RAG_CONTEXT_COMPRESSION_ENABLED=false` | `tests/test_context_compression.py:218` |
| `rag_context_compression_method` | str | `"extractive"` | `RAG_CONTEXT_COMPRESSION_METHOD=extractive` | `src/triple_hybrid_rag/retrieval/service.py:761` fallback |
| `rag_retrieval_observability_export_enabled` | bool | `False` | `RAG_RETRIEVAL_OBSERVABILITY_EXPORT_ENABLED=false` | `tests/test_retrieval_observability_export.py:228` |
| `rag_retrieval_observability_export_sinks` | str | `""` | `RAG_RETRIEVAL_OBSERVABILITY_EXPORT_SINKS=` | `tests/test_retrieval_observability_export.py:229` |
| `rag_semantic_chunking_enabled` | bool | `True` | `RAG_SEMANTIC_CHUNKING_ENABLED=true` | `tests/test_semantic_boundary_planner.py:223` |
| `rag_temporal_decay_enabled` | bool | `False` | `RAG_TEMPORAL_DECAY_ENABLED=false` | `tests/test_temporal_decay.py:110` |
| `rag_monte_carlo_enhanced_enabled` | bool | `False` | `RAG_MONTE_CARLO_ENHANCED_ENABLED=false` | `tests/test_monte_carlo_enhanced.py:220` |
| `rag_graph_promotion_enabled` | bool | `False` | `RAG_GRAPH_PROMOTION_ENABLED=false` | `src/triple_hybrid_rag/capabilities.py:1024` |
| `rag_temporal_memory_enabled` | bool | `False` | `RAG_TEMPORAL_MEMORY_ENABLED=false` | `src/triple_hybrid_rag/capabilities.py:1035` |

## Execution Strategy
### Parallel Execution Waves
Wave 1: Task 1 config foundation.
Wave 2: Tasks 2-4 analytics implementation families run in parallel after config flags exist.
Wave 3: Task 5 exports/import stabilization after analytics modules exist.
Wave 4: Task 6 focused gates and fix-forward loop.

### Dependency Matrix
- Task 1 blocks Tasks 2-4 test acceptance and Task 6 config assertions.
- Tasks 2-4 block Task 5 export/import stabilization.
- Task 5 blocks Task 6 focused analytics tests and package import assertions.
- Task 6 blocks final verification.

### Agent Dispatch Summary
- Wave 1: 1 task → quick
- Wave 2: 3 tasks → unspecified-high × 2, deep × 1
- Wave 3: 1 task → quick
- Wave 4: 1 task → unspecified-high

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Complete config and env surface

  **What to do**: Add every field in the Missing Config Inventory to `src/triple_hybrid_rag/config.py` near existing feature/provider sections (`config.py:243-520`). Add matching entries to `.env.example` near feature/provider sections (`.env.example:102-124` and provider area around `41-44`). Use exact defaults from the inventory. Do not edit `.env`.
  **Must NOT do**: Do not change pytest addopts, ignored tests, or config defaults not listed above.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: bounded config/env additions with exact inventory.
  - Skills: [] - no special skill needed.
  - Omitted: [`remove-ai-slops`] - this is baseline repair, not cleanup.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: [2, 3, 4, 6] | Blocked By: []

  **References**:
  - Pattern: `src/triple_hybrid_rag/config.py:19-33` - `RAGConfig(BaseSettings)` declaration and env behavior.
  - Pattern: `src/triple_hybrid_rag/config.py:243-520` - feature flag and validator placement.
  - Pattern: `.env.example:102-124` - feature flag env section.
  - API/Type: `src/triple_hybrid_rag/core/model_swap.py:262-267` - `rag_model_swap_allowed_models` must be comma-separated string.

  **Acceptance Criteria**:
  - [ ] `uv run python - <<'PY'
from pathlib import Path
from triple_hybrid_rag.config import RAGConfig
fields = {
    "rag_budget_enforcer_enabled": False,
    "rag_runtime_audit_trail_enabled": False,
    "rag_session_state_management_enabled": False,
    "rag_brier_calibration_enabled": False,
    "rag_evidence_chain_confidence_enabled": False,
    "rag_evt_enhanced_enabled": False,
    "rag_hmm_enhanced_enabled": False,
    "rag_infotheory_enhanced_enabled": False,
    "rag_model_swap_enabled": False,
    "rag_model_swap_drain_timeout": 30.0,
    "rag_model_swap_allowed_models": "",
    "rag_active_model_variant": "",
    "rag_file_back_synthesis_enabled": False,
    "rag_memory_compression_enabled": False,
    "rag_code_ingestion_enabled": False,
    "rag_code_ingestion_mode": "disabled",
    "rag_graph_store_provider": "postgres",
    "rag_vector_store_provider": "postgres",
    "rag_lexical_store_provider": "bm25",
    "rag_workflow_provider": "db",
    "rag_bm25_enabled": True,
    "rag_context_compression_enabled": False,
    "rag_context_compression_method": "extractive",
    "rag_retrieval_observability_export_enabled": False,
    "rag_retrieval_observability_export_sinks": "",
    "rag_semantic_chunking_enabled": True,
    "rag_temporal_decay_enabled": False,
    "rag_monte_carlo_enhanced_enabled": False,
    "rag_graph_promotion_enabled": False,
    "rag_temporal_memory_enabled": False,
}
config = RAGConfig(_env_file=None)
for name, expected in fields.items():
    assert getattr(config, name) == expected, (name, getattr(config, name), expected)
env_text = Path(".env.example").read_text()
for name in fields:
    assert name.upper() in env_text, name.upper()
PY` exits 0.
  - [ ] `uv run ruff check src/triple_hybrid_rag/config.py` exits 0.

  **QA Scenarios**:
  ```
  Scenario: Defaults and env vars match inventory
    Tool: Bash
    Steps: Run the Python assertion command in Acceptance Criteria.
    Expected: exit code 0; no assertion output.
    Evidence: .omo/evidence/task-1-config-surface.txt

  Scenario: Env override still works
    Tool: Bash
    Steps: Run `RAG_MODEL_SWAP_ENABLED=true RAG_GRAPH_STORE_PROVIDER=neo4j uv run python - <<'PY' ...` asserting those two overrides are applied.
    Expected: `RAGConfig(_env_file=None).rag_model_swap_enabled is True` and graph provider is `neo4j`.
    Evidence: .omo/evidence/task-1-config-env-override.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`src/triple_hybrid_rag/config.py`, `.env.example`]

- [x] 2. Implement enhanced EVT, HMM, and information-theory APIs

  **What to do**: Add full deterministic implementations expected by `tests/test_analytics_enhanced.py`: `GeneralizedParetoDistribution`, `run_enhanced_evt_tail_risk`, enhanced `RegimeDetector`, `run_enhanced_regime_detection`, `AgentDisagreement`, and `run_enhanced_information_metrics`. Existing local cores may be reused, but public methods/properties/record IDs must match tests. Ensure records include `external_services_used=False`.
  **Must NOT do**: Do not require SciPy, nashpy, live services, or new dependencies.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: deterministic numerical implementation across multiple modules.
  - Skills: [] - no special skill needed.
  - Omitted: [`remove-ai-slops`] - not cleanup.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [5] | Blocked By: [1]

  **References**:
  - Test: `tests/test_analytics_enhanced.py:9-18` - imports expected modules/classes.
  - Test: `tests/test_analytics_enhanced.py:25-39` - config flags default false.
  - Pattern: `src/triple_hybrid_rag/analytics/evt.py:24-220` - existing GPD fit/result core.
  - Pattern: `src/triple_hybrid_rag/analytics/hmm.py:24-177` - existing regime detection core.
  - Pattern: `src/triple_hybrid_rag/analytics/information_theory.py:21-156` - existing information metrics core.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_analytics_enhanced.py -q` exits 0.
  - [ ] `uv run ruff check src/triple_hybrid_rag/analytics/evt.py src/triple_hybrid_rag/analytics/hmm.py src/triple_hybrid_rag/analytics/information_theory.py tests/test_analytics_enhanced.py` exits 0.

  **QA Scenarios**:
  ```
  Scenario: Enhanced analytics test contract passes
    Tool: Bash
    Steps: Run `uv run pytest tests/test_analytics_enhanced.py -q`.
    Expected: exit code 0; output reports passed; no errors/failures.
    Evidence: .omo/evidence/task-2-enhanced-analytics-pytest.txt

  Scenario: Disabled config flags remain default false
    Tool: Bash
    Steps: Run Python import/assertions for `RAGConfig(_env_file=None).rag_evt_enhanced_enabled`, `rag_hmm_enhanced_enabled`, and `rag_infotheory_enhanced_enabled`.
    Expected: all are exactly `False`.
    Evidence: .omo/evidence/task-2-enhanced-flags.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`src/triple_hybrid_rag/analytics/evt.py`, `src/triple_hybrid_rag/analytics/hmm.py`, `src/triple_hybrid_rag/analytics/information_theory.py`]

- [x] 3. Implement advanced analytics wrapper APIs

  **What to do**: Implement full deterministic public classes expected by `tests/test_analytics_advanced.py`: `GrangerCausalityAnalyzer`, `CopulaModels`, `NashEquilibrium`, and `NetworkCentrality`. Preserve existing lower-level APIs. Use disabled-mode behavior returning degraded dicts when constructor `enabled=False`. Keep model/result dict keys exactly as asserted by tests.
  **Must NOT do**: Do not add optional dependency requirements; if optional imports are present, keep fallback behavior and silence LSP only with justified comments if needed.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: multiple deterministic analytics modules and record-shape contracts.
  - Skills: [] - no special skill needed.
  - Omitted: [`remove-ai-slops`] - not cleanup.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [5] | Blocked By: [1]

  **References**:
  - Test: `tests/test_analytics_advanced.py:8-15` - expected imports.
  - Test: `tests/test_analytics_advanced.py:23-76` - Granger analyzer contract.
  - Test: `tests/test_analytics_advanced.py:82-149` - CopulaModels contract.
  - Pattern: `src/triple_hybrid_rag/analytics/time_series.py:25-175` - VAR/Granger local core.
  - Pattern: `src/triple_hybrid_rag/analytics/copula.py:58-180` - copula config/result core.
  - Pattern: `src/triple_hybrid_rag/analytics/game_theory.py:28-167` - game theory result core.
  - Pattern: `src/triple_hybrid_rag/analytics/network_analytics.py:31-156` - graph/centrality core.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_analytics_advanced.py -q` exits 0.
  - [ ] `uv run ruff check src/triple_hybrid_rag/analytics/time_series.py src/triple_hybrid_rag/analytics/copula.py src/triple_hybrid_rag/analytics/game_theory.py src/triple_hybrid_rag/analytics/network_analytics.py tests/test_analytics_advanced.py` exits 0.

  **QA Scenarios**:
  ```
  Scenario: Advanced analytics test contract passes
    Tool: Bash
    Steps: Run `uv run pytest tests/test_analytics_advanced.py -q`.
    Expected: exit code 0; output reports passed; no collection errors.
    Evidence: .omo/evidence/task-3-advanced-analytics-pytest.txt

  Scenario: Disabled mode returns degraded dicts
    Tool: Bash
    Steps: Run focused Python assertions constructing each wrapper with `enabled=False` and checking returned `status == "degraded"` where tests require it.
    Expected: all disabled APIs return degraded records without exceptions.
    Evidence: .omo/evidence/task-3-advanced-disabled.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`src/triple_hybrid_rag/analytics/time_series.py`, `src/triple_hybrid_rag/analytics/copula.py`, `src/triple_hybrid_rag/analytics/game_theory.py`, `src/triple_hybrid_rag/analytics/network_analytics.py`]

- [x] 4. Implement Bayesian do-calculus façade and result types

  **What to do**: Add `BayesianDoCalculus`, `DoCalculusResult`, `ConfounderIdentificationResult`, and `CounterfactualQueryResult` to `src/triple_hybrid_rag/analytics/bayesian.py`. Implement full deterministic behavior for `do_operator`, `identify_confounders`, and `compute_counterfactual` matching exact probability expectations in tests. Existing `BayesianNetwork`, exact enumeration, intervention, and back-door helpers may be reused internally.
  **Must NOT do**: Do not replace existing `BayesianNetwork`/`BayesianNode` APIs or alter CPT validation semantics.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: causal inference semantics and exact numeric expectations require careful reasoning.
  - Skills: [] - no special skill needed.
  - Omitted: [`remove-ai-slops`] - not cleanup.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [5] | Blocked By: [1]

  **References**:
  - Test: `tests/test_bayesian_do_calculus.py:5-12` - expected imports.
  - Test: `tests/test_bayesian_do_calculus.py:92-141` - chain do/counterfactual numeric expectations.
  - Test: `tests/test_bayesian_do_calculus.py:147-210` - fork/collider confounder expectations.
  - Pattern: `src/triple_hybrid_rag/analytics/bayesian.py:22-140` - existing node and inference result types.
  - Pattern: `src/triple_hybrid_rag/analytics/bayesian.py:196-220` - existing network type and graph validation.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_bayesian_do_calculus.py -q` exits 0.
  - [ ] `uv run ruff check src/triple_hybrid_rag/analytics/bayesian.py tests/test_bayesian_do_calculus.py` exits 0.

  **QA Scenarios**:
  ```
  Scenario: Do-calculus test contract passes
    Tool: Bash
    Steps: Run `uv run pytest tests/test_bayesian_do_calculus.py -q`.
    Expected: exit code 0; exact pytest.approx probability assertions pass.
    Evidence: .omo/evidence/task-4-bayesian-pytest.txt

  Scenario: Existing Bayesian APIs remain importable
    Tool: Bash
    Steps: Run Python imports for `BayesianNode`, `BayesianNetwork`, `BayesianInferenceResult`, and new result types in one script.
    Expected: all imports succeed without changing old names.
    Evidence: .omo/evidence/task-4-bayesian-imports.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`src/triple_hybrid_rag/analytics/bayesian.py`]

- [x] 5. Stabilize analytics exports and optional-import diagnostics

  **What to do**: Update `src/triple_hybrid_rag/analytics/__init__.py` to export new public symbols. Fix import-related LSP/ruff issues introduced by Tasks 2-4. For optional dependencies such as `nashpy`, keep lazy imports inside functions and use precise ignore comments only where necessary.
  **Must NOT do**: Do not change package-level imports in a way that eagerly imports optional heavy dependencies.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: bounded export/import stabilization after implementations.
  - Skills: [] - no special skill needed.
  - Omitted: [`remove-ai-slops`] - not cleanup.

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: [6] | Blocked By: [2, 3, 4]

  **References**:
  - Pattern: `src/triple_hybrid_rag/analytics/__init__.py` - package export surface.
  - Pattern: `src/triple_hybrid_rag/analytics/game_theory.py:170-180` - lazy optional `nashpy` import.

  **Acceptance Criteria**:
  - [ ] `uv run python - <<'PY'
from triple_hybrid_rag.analytics.evt import GeneralizedParetoDistribution
from triple_hybrid_rag.analytics.hmm import RegimeDetector
from triple_hybrid_rag.analytics.information_theory import AgentDisagreement
from triple_hybrid_rag.analytics.copula import CopulaModels
from triple_hybrid_rag.analytics.game_theory import NashEquilibrium
from triple_hybrid_rag.analytics.network_analytics import NetworkCentrality
from triple_hybrid_rag.analytics.time_series import GrangerCausalityAnalyzer
from triple_hybrid_rag.analytics.bayesian import BayesianDoCalculus
print("analytics imports ok")
PY` exits 0 and prints `analytics imports ok`.
  - [ ] `uv run ruff check src/triple_hybrid_rag/analytics` exits 0.

  **QA Scenarios**:
  ```
  Scenario: Direct public imports succeed
    Tool: Bash
    Steps: Run the Python import script in Acceptance Criteria.
    Expected: exit code 0 and `analytics imports ok`.
    Evidence: .omo/evidence/task-5-analytics-imports.txt

  Scenario: Package import remains lightweight
    Tool: Bash
    Steps: Run `uv run python - <<'PY'\nimport triple_hybrid_rag.analytics as analytics\nprint('package import ok')\nPY`.
    Expected: exit code 0 without optional dependency import errors.
    Evidence: .omo/evidence/task-5-package-import.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`src/triple_hybrid_rag/analytics/__init__.py`, analytics modules touched by Tasks 2-4]

- [x] 6. Run focused green gates and fix only compliance regressions

  **What to do**: Run the exact Definition of Done commands. If a gate fails, fix only the compliance issue causing that failure within files already in scope. Capture output under `.omo/evidence/`. Repeat until all focused gates pass.
  **Must NOT do**: Do not start AI slop cleanup, broaden into unrelated failing modules, or run full test suite as a completion requirement.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: multi-command verification and targeted fix-forward loop.
  - Skills: [] - no special skill needed.
  - Omitted: [`remove-ai-slops`] - cleanup starts only after this plan completes.

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: [Final Verification] | Blocked By: [1, 2, 3, 4, 5]

  **References**:
  - Test: `tests/test_monte_carlo_enhanced.py:10-16` - existing enhanced Monte Carlo imports must remain green.
  - Repo rule: `AGENTS.md` testing section - run ruff before mypy before pytest for changed files; pytest ignored files caveat.

  **Acceptance Criteria**:
  - [ ] `uv run pytest --collect-only tests/ -q` exits 0.
  - [ ] `uv run pytest tests/test_analytics_enhanced.py tests/test_analytics_advanced.py tests/test_bayesian_do_calculus.py tests/test_monte_carlo_enhanced.py -q` exits 0.
  - [ ] `uv run ruff check src/triple_hybrid_rag/config.py src/triple_hybrid_rag/analytics tests/test_analytics_enhanced.py tests/test_analytics_advanced.py tests/test_bayesian_do_calculus.py tests/test_monte_carlo_enhanced.py` exits 0.
  - [ ] `uv run mypy src/triple_hybrid_rag/config.py src/triple_hybrid_rag/analytics` exits 0.
  - [ ] LSP diagnostics on touched files show zero new errors; warnings may remain only if pre-existing and documented in evidence.

  **QA Scenarios**:
  ```
  Scenario: Full collection clean
    Tool: Bash
    Steps: Run `uv run pytest --collect-only tests/ -q`.
    Expected: exit code 0; no `ERROR collecting`, `ImportError`, or missing `RAGConfig` attribute.
    Evidence: .omo/evidence/task-6-collect-only.txt

  Scenario: Focused gates green
    Tool: Bash
    Steps: Run focused pytest, ruff, mypy, and LSP diagnostics listed above.
    Expected: all required commands exit 0; LSP has no new errors.
    Evidence: .omo/evidence/task-6-focused-gates.txt
  ```

  **Commit**: NO | Message: N/A | Files: [all touched compliance files]

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [x] F1. Plan Compliance Audit — oracle
- [x] F2. Code Quality Review — unspecified-high
- [x] F3. Real Manual QA — unspecified-high
- [x] F4. Scope Fidelity Check — deep

## Commit Strategy
- No commits during this plan unless the user explicitly asks after green verification.
- If later requested, use one atomic commit for baseline compliance only; do not include generated caches, images, `.env`, or slop-cleanup edits.

## Success Criteria
- The previously failing pytest collection imports now succeed.
- Focused analytics/config tests pass.
- `RAGConfig(_env_file=None)` exposes every field in the Missing Config Inventory with exact defaults.
- `.env.example` documents every added field.
- `remove-ai-slops` remains unrun but is now safe to run in a subsequent workflow.
