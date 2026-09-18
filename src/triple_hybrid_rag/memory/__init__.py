"""Memory contracts and stores with lazy optional provider adapters."""

from typing import TYPE_CHECKING

from triple_hybrid_rag.memory import base as _base
from triple_hybrid_rag.memory.base import (
    ExternalMemoryStoreScaffold as ExternalMemoryStoreScaffold,
)
from triple_hybrid_rag.memory.base import InMemoryTemporalMemoryStore as InMemoryTemporalMemoryStore
from triple_hybrid_rag.memory.base import PostgresMemoryStore as PostgresMemoryStore
from triple_hybrid_rag.memory.base import _change_count as _change_count
from triple_hybrid_rag.memory.base import _coerce_memory as _coerce_memory
from triple_hybrid_rag.memory.base import _datetime_value as _datetime_value
from triple_hybrid_rag.memory.base import _maybe_await as _maybe_await
from triple_hybrid_rag.memory.base import _memory_to_dict as _memory_to_dict
from triple_hybrid_rag.memory.base import _normalize_scopes as _normalize_scopes
from triple_hybrid_rag.memory.base import _record_visible as _record_visible
from triple_hybrid_rag.memory.base import _require_scope as _require_scope
from triple_hybrid_rag.memory.base import _require_tenant as _require_tenant
from triple_hybrid_rag.memory.base import _resolution_policy as _resolution_policy
from triple_hybrid_rag.memory.base import _result_items as _result_items
from triple_hybrid_rag.memory.types import (
    MemoryOwnershipConflictError as MemoryOwnershipConflictError,
)
from triple_hybrid_rag.memory.types import MemoryProviderHealth as MemoryProviderHealth
from triple_hybrid_rag.memory.types import MemoryResolutionPolicy as MemoryResolutionPolicy
from triple_hybrid_rag.memory.types import MemoryStoreError as MemoryStoreError

_GraphitiMemoryStoreBase = _base.GraphitiMemoryStore
_Mem0MemoryStoreBase = _base.Mem0MemoryStore

if TYPE_CHECKING:
    from triple_hybrid_rag.memory_graphiti import GraphitiMemoryStore as GraphitiMemoryStore
    from triple_hybrid_rag.memory_mem0 import Mem0MemoryStore as Mem0MemoryStore


def __getattr__(name: str) -> object:
    if name == "GraphitiMemoryStore":
        from triple_hybrid_rag.memory_graphiti import GraphitiMemoryStore

        return GraphitiMemoryStore
    if name == "Mem0MemoryStore":
        from triple_hybrid_rag.memory_mem0 import Mem0MemoryStore

        return Mem0MemoryStore
    raise AttributeError(name)
