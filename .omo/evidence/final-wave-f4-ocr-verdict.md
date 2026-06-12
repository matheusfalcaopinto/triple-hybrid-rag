## F4: Scope Fidelity Check

**Plan**: `.omo/plans/ocr-provider-cards.md`
**Date**: 2026-06-10
**Reviewer**: Sisyphus-Junior (`deep`)
**Source files audited**: `types/index.ts`, `ProvidersPage.tsx`, `main.py`

---

### Per-Task Audit

**Task 1 (Extend types/backend):**
- [x] ProviderKind includes "ocr" — **PASS** (types/index.ts:200: `"llm" | "embedding" | "reranker" | "ocr"`)
- [x] KIND_PROVIDER_TYPES has ocr entry — **PASS** (ProvidersPage.tsx:34: `ocr: ['local_vrag', 'openai_compatible']`)
- [x] All kind loops include "ocr" — **PASS** (lines 906, 990 both use `['llm', 'embedding', 'reranker', 'ocr']`)
- [x] Activate endpoint uses provider_kind filter — **PASS** (main.py:7621: `AND provider_kind = $4`, line 7626: `profile["provider_kind"]`)

**Task 2 (Readiness + config):**
- [x] OCR readiness probe added — **PASS** (main.py: `elif provider_kind == "ocr"` block sets ModelCompatible/Reachable to True)
- [x] rag_ocr_provider in config metadata — **PASS** (main.py: `_build_config_metadata()` includes `rag_ocr_provider` with type "select")
- [x] Options populated from active OCR profiles — **PASS** (main.py: `if "ocr" in kind_map: metadata["rag_ocr_provider"]["options"] = kind_map["ocr"]`)

**Task 3 (OCR section + cards):**
- [x] OCR ProviderKindSection renders — **PASS** (ProvidersPage.tsx:1058-1075, `<ProviderKindSection kind="ocr" label="OCR" ...>`)
- [x] OCR card shows engine/model/api_base — **PASS** (lines 250-268: Engine via PROVIDER_CATALOG, Model field, API Base URL field)
- [x] KIND_LABELS has ocr mapping — **PASS** (line 41: `ocr: 'OCR'`)

**Task 4 (OCR modal):**
- [x] Modal handles provider_kind="ocr" — **PASS** (line 1267: `{form.provider_kind === 'ocr' && (`)
- [x] Engine selector renders — **PASS** (lines 1271-1290: `<select>` with KIND_PROVIDER_TYPES.ocr.map)
- [x] Model and api_base fields render — **PASS** (lines 1297-1321: Model text input + API Base URL text input)
- [x] Validation requires model — **PASS** (lines 834-838: `if (form.provider_kind === 'ocr') { if (!form.model.trim()) errors.model = 'Model is required' }`)

**Task 5 (E2E):**
- [x] Evidence files saved — **PASS** (5 screenshots + task-5-ocr-e2e.txt exist in `.omo/evidence/`)
- [x] All API steps pass — **PASS** (per evidence file: create 201, readiness=true, activate ok, config has OCR options)
- [x] E2E Playwright test file created — **FAIL** (`dashboard/frontend/e2e/provider-cards-ocr.spec.ts` does NOT exist)

---

### Contamination Check

- [ ] No files outside scope modified — **FAIL** (working tree contains changes beyond the 3 plan-specified files):
  - `dashboard/frontend/src/App.tsx` — added ObsidianVaultManager import/route (unrelated to OCR)
  - `dashboard/frontend/src/components/Sidebar.tsx` — added "Obsidian Vault" nav item + filter logic (unrelated)
  - `pyproject.toml` — added `thr-dashboard` entry point, changed pytest ignores (unrelated)
  - `.gitignore` — added `.opencode/` (minor, unrelated)
  - Multiple `docs/` files restructured (unrelated)
  - Multiple `src/triple_hybrid_rag/` source files modified (unrelated)
  - Tests deleted (`test_config_migration.py`, `test_p1_enhancements.py`, `test_runtime_config_audit.py`)
  - **Note**: These changes appear to be from other plans/work interleaved in the same uncommitted working tree. The OCR-specific changes (types/index.ts, ProvidersPage.tsx, main.py) are properly scoped.

- [ ] No unrelated refactoring — **FAIL** (ObsidianVaultManager sidebar integration, docs restructuring, pyproject.toml changes are all unrelated to the OCR plan)

- [ ] No new dependencies — **PASS** (OCR implementation uses only existing PROVIDER_CATALOG const and existing API hooks; no new npm packages or Python deps)

---

### Bug fix

- [x] label prop destructured in ProviderKindSection — **PASS** (ProvidersPage.tsx:354-371: `label` is properly destructured from props in `function ProviderKindSection({ kind, label, profiles, ... })` — the `ReferenceError: label is not defined` bug reported in task-5 evidence has been resolved in the current code)

---

## VERDICT: **REJECT**

**Rationale**: The OCR implementation itself (Tasks 1-4) is faithfully executed against every plan specification — all 14 checklist items pass. However, two blockers prevent APPROVE:

1. **Task 5 FAIL**: The E2E Playwright test file (`dashboard/frontend/e2e/provider-cards-ocr.spec.ts`) was specified in the plan as a deliverable but was never created. The existing evidence only covers manual API verification (curl) and screenshots, not the automated Playwright flow the plan requires.

2. **Contamination FAIL**: The working tree contains modifications to `App.tsx`, `Sidebar.tsx`, `pyproject.toml`, `.gitignore`, multiple docs files, and multiple source files that are outside the OCR plan's scope. While these may originate from other plans, a scope fidelity audit cannot ignore them when they coexist uncommitted with the OCR changes.

3. **Missing evidence**: None of the plan-specified evidence files for Tasks 1-4 exist (`task-1-tsc.txt`, `task-1-create-ocr.json`, `task-2-ocr-readiness.txt`, `task-2-config-ocr.txt`, `task-3-ocr-section.png`, `task-4-create-ocr.png`). Only Task 5 evidence artifacts are present.

**Remediation needed**:
- Create `dashboard/frontend/e2e/provider-cards-ocr.spec.ts` per Task 5 spec
- Isolate OCR changes in clean commits (separate from ObsidianVault and other unrelated work)
- Generate the plan-specified evidence files for Tasks 1-4
