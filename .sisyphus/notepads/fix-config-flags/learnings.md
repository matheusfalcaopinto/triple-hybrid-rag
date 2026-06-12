## 2026-05-17: Fixed P0 crash bug - missing config flags

### Changes made to `src/triple_hybrid_rag/config.py`:

1. **Added `rag_feature_rollback_enabled`** (line 238) — referenced by `capabilities.py:1844` in `_global_rollback_active()` but was not declared. Caused `AttributeError` crash.

2. **Fixed `rag_vault_export_enabled` default** (line 831) — changed from `True` to `False` to match intended opt-in behavior.

3. **Added `rag_self_rag_enabled`** (line 452) — referenced by `capabilities.py:875` as `config_flag`.

4. **Added `rag_corrective_rag_enabled`** (line 456) — referenced by `capabilities.py:898` as `config_flag`.

5. **Added `rag_agentic_rag_enabled`** (line 460) — referenced by `capabilities.py:922` as `config_flag`.

6. **Added `rag_htmx_enabled`** (line 756) — HTMX dashboard feature flag.

7. **Added `rag_wizard_enabled`** (line 762) — Wizard flow feature flag.

All added with `Field(default=False, ...)`.

### Pre-existing issues (not introduced by this change):
- `tests/test_feature_flags.py` imports `get_feature_flag_report` and `validate_runtime_config_overrides` from `config.py`, which have never been implemented. This test was already broken before this change.
- `rollback.py` also imports `get_feature_flag_report` from `config` — same pre-existing bug.
