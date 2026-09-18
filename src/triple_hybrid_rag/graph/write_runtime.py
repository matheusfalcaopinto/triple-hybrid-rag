"""Runtime authorization for the optional durable canonical graph queue."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, resolve_capability
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.config_runtime import (
    load_tenant_runtime_config_overrides,
    overrides_diverge_from_config,
)
from triple_hybrid_rag.evaluation.gate_binding import build_eval_gate_binding
from triple_hybrid_rag.graph.write_queue import GraphWriteQueueError
from triple_hybrid_rag.migrations import discover_migrations, migration_status
from triple_hybrid_rag.tenant import ConnectionBoundPool, TenantScopedPool, assert_tenant_scope

CAPABILITY_ID = "graph_write_serialization"


async def ensure_graph_write_allowed(pool: Any, config: RAGConfig, tenant_id: str) -> None:
    """Require current persisted evidence before enqueue, retry, or recovery.

    Public HTTP callers must first resolve identity, membership, write permission,
    and effective configuration on the server. Trusted library/CLI callers supply
    the same tenant-effective configuration. This check does not grant membership.
    The queue dispatcher accepts canonical PostgreSQL operations only; network
    providers and arbitrary submitted handlers are not part of recovery.
    """

    tenant_id = assert_tenant_scope(tenant_id)
    if getattr(config, "rag_graph_write_queue_enabled", False) is not True:
        raise GraphWriteQueueError("graph_write_flag_disabled")
    if config.rag_feature_rollback_enabled:
        raise GraphWriteQueueError("graph_write_global_rollback_active")
    if pool is None:
        raise GraphWriteQueueError("graph_write_storage_unavailable")
    definition = CAPABILITY_REGISTRY[CAPABILITY_ID]
    if definition.eval_gate is None:
        raise GraphWriteQueueError("graph_write_gate_unconfigured")
    scoped = TenantScopedPool(pool, tenant_id)
    try:
        async with scoped.acquire() as conn:
            migrations = discover_migrations()
            states = await migration_status(conn, migrations)
            if (
                not states
                or not all(state["applied"] for state in states)
                or not any(migration.version == 14 for migration in migrations)
                or await conn.fetchval("SELECT to_regclass('public.graph_write_queue')") is None
            ):
                raise GraphWriteQueueError("graph_write_schema_incompatible")
            tenant = await conn.fetchrow(
                """
                SELECT t.is_active, c.revision
                FROM rag_tenants t
                LEFT JOIN rag_corpus_revisions c ON c.tenant_id = t.id
                WHERE t.id = $1
                """,
                tenant_id,
            )
            if tenant is None or tenant["is_active"] is not True:
                raise GraphWriteQueueError("graph_write_tenant_unavailable")
            revision = tenant["revision"]
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
                raise GraphWriteQueueError("graph_write_corpus_revision_unavailable")
            overrides = await load_tenant_runtime_config_overrides(
                ConnectionBoundPool(conn), tenant_id=tenant_id, base_config=config
            )
            if overrides_diverge_from_config(config, overrides):
                raise GraphWriteQueueError("graph_write_effective_config_stale")
            gate = await conn.fetchrow(
                """
                SELECT g.status, g.metrics, g.metadata,
                       r.status AS run_status, r.metrics AS run_metrics,
                       r.metadata AS run_metadata
                FROM rag_eval_gates g
                JOIN rag_eval_runs r
                  ON r.tenant_id = g.tenant_id AND r.run_id = g.latest_run_id
                WHERE g.tenant_id = $1 AND g.gate_id = $2
                """,
                tenant_id,
                definition.eval_gate.gate_id,
            )
            if gate is None:
                raise GraphWriteQueueError("graph_write_gate_missing")
            metrics = _mapping(gate["metrics"])
            metadata = _mapping(gate["metadata"])
            if (
                gate["status"] != gate["run_status"]
                or metrics != _mapping(gate["run_metrics"])
                or metadata != _mapping(gate["run_metadata"])
            ):
                raise GraphWriteQueueError("graph_write_gate_run_mismatch")
        binding = build_eval_gate_binding(
            config=config,
            tenant_id=tenant_id,
            corpus_id="canonical_retrieval_corpus",
            corpus_revision=revision,
        )
        resolution = resolve_capability(
            CAPABILITY_ID,
            config=config,
            tenant_id=tenant_id,
            eval_gate_binding=binding,
            eval_gate_status={
                definition.eval_gate.gate_id: {
                    "status": gate["status"],
                    "metrics": metrics,
                    "metadata": metadata,
                }
            },
        )
        if not resolution.enabled:
            raise GraphWriteQueueError(f"graph_write_{resolution.reason}")
    except GraphWriteQueueError:
        raise
    except Exception as exc:
        raise GraphWriteQueueError("graph_write_gate_storage_unavailable") from exc


def _decoded(value: object) -> object:
    return json.loads(value) if isinstance(value, str) else value


def _mapping(value: object) -> dict[str, Any]:
    parsed = _decoded(value)
    if not isinstance(parsed, Mapping):
        raise GraphWriteQueueError("graph_write_gate_metadata_invalid")
    return dict(parsed)
