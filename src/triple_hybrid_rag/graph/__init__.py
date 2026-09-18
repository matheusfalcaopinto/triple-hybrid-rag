"""
Triple-Hybrid-RAG Graph Module

Native PuppyGraph integration using Bolt/Cypher protocol.
"""

from triple_hybrid_rag.graph.cascade_reeval import (
    AuditCascadeReevaluationRepository,
    CascadeReevaluationService,
)
from triple_hybrid_rag.graph.claim_chains import (
    ClaimChainService,
    DisputedFact,
    DisputeResolution,
    InMemoryDisputeRegistry,
)
from triple_hybrid_rag.graph.event_sourcing import (
    AuditEventGraphEventStore,
    InMemoryEventSourcedGraph,
)
from triple_hybrid_rag.graph.investigation_queue import (
    AsyncAuditInvestigationQueue,
    InMemoryInvestigationQueue,
)
from triple_hybrid_rag.graph.networkx_traversal import NetworkXGraphTraversal
from triple_hybrid_rag.graph.puppygraph import PuppyGraphClient
from triple_hybrid_rag.graph.schema import GraphSchema
from triple_hybrid_rag.graph.sql_fallback import SQLGraphFallback
from triple_hybrid_rag.graph.tigergraph import (
    TigerGraphClient,
    TigerGraphEdge,
    TigerGraphError,
    TigerGraphHealth,
    TigerGraphQueryResult,
    TigerGraphVertex,
)

GraphSearch = SQLGraphFallback

__all__ = [
    "AuditCascadeReevaluationRepository",
    "AuditEventGraphEventStore",
    "AsyncAuditInvestigationQueue",
    "CascadeReevaluationService",
    "InMemoryEventSourcedGraph",
    "InMemoryInvestigationQueue",
    "NetworkXGraphTraversal",
    "ClaimChainService",
    "DisputedFact",
    "DisputeResolution",
    "InMemoryDisputeRegistry",
    "PuppyGraphClient",
    "GraphSchema",
    "GraphSearch",
    "SQLGraphFallback",
    "TigerGraphClient",
    "TigerGraphEdge",
    "TigerGraphError",
    "TigerGraphHealth",
    "TigerGraphQueryResult",
    "TigerGraphVertex",
]
