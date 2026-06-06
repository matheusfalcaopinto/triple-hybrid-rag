"""Memory subsystem modules: compression, selective forgetting, and related utilities."""

import importlib.util
import sys
import pathlib

# The triple_hybrid_rag.memory import resolves to this package, shadowing the
# sibling memory.py module.  Load memory.py explicitly via file path so that
# all symbols are available to downstream consumers.
_memory_mod_path = pathlib.Path(__file__).resolve().parent.parent / "memory.py"
_spec = importlib.util.spec_from_file_location(
    "triple_hybrid_rag._memory_module", _memory_mod_path,
)
assert _spec is not None, f"Could not load spec from {_memory_mod_path}"
_memory_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None, f"No loader for {_memory_mod_path}"
sys.modules[_memory_mod.__name__] = _memory_mod
_spec.loader.exec_module(_memory_mod)

# Public exports
ExternalMemoryStoreScaffold = _memory_mod.ExternalMemoryStoreScaffold
GraphitiMemoryStore = _memory_mod.GraphitiMemoryStore
InMemoryTemporalMemoryStore = _memory_mod.InMemoryTemporalMemoryStore
Mem0MemoryStore = _memory_mod.Mem0MemoryStore
MemoryProviderHealth = _memory_mod.MemoryProviderHealth
MemoryResolutionPolicy = _memory_mod.MemoryResolutionPolicy
MemoryStoreError = _memory_mod.MemoryStoreError
PostgresMemoryStore = _memory_mod.PostgresMemoryStore

# Private helpers used by sibling modules (memory_graphiti, memory_mem0)
_coerce_memory = _memory_mod._coerce_memory
_datetime_value = _memory_mod._datetime_value
_maybe_await = _memory_mod._maybe_await
_memory_to_dict = _memory_mod._memory_to_dict
_normalize_scopes = _memory_mod._normalize_scopes
_record_visible = _memory_mod._record_visible
_require_scope = _memory_mod._require_scope
_require_tenant = _memory_mod._require_tenant
_resolution_policy = _memory_mod._resolution_policy
_result_items = _memory_mod._result_items
