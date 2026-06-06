"""
Advanced Retrieval Components for Triple-Hybrid-RAG

This module contains state-of-the-art retrieval enhancements:
- HyDE: Hypothetical Document Embeddings
- Query Expansion: Multi-query generation with PRF
- Multi-Stage Reranking: Progressive refinement pipeline
- Diversity Optimization: MMR and DPP algorithms
"""

from triple_hybrid_rag.retrieval.adaptive_fusion import (
    AdaptiveFusionConfig,
    AdaptiveFusionPredictor,
    AdaptiveRRFFusion,
    FusionWeights,
    QueryFeatureExtractor,
    QueryFeatures,
    QueryIntent,
)
from triple_hybrid_rag.retrieval.agentic_rag import (
    AgentAction,
    AgenticRAG,
    AgenticRAGConfig,
    AgenticRAGResult,
    AgentStep,
    CalculateTool,
    RAGOrchestrator,
    SearchTool,
    StreamingRAG,
    SummarizeTool,
    Tool,
    ToolResult,
    ToolType,
)
from triple_hybrid_rag.retrieval.batch import (
    BatchConfig,
    BatchProcessor,
    BatchQuery,
    BatchResult,
    BatchStats,
    Priority,
    StreamingBatchProcessor,
)
from triple_hybrid_rag.retrieval.caching import (
    CacheConfig,
    CacheEntry,
    CacheStats,
    CacheStrategy,
    MultiLevelCache,
    QueryCache,
)
from triple_hybrid_rag.retrieval.context_compression import (
    CompressionConfig,
    CompressionResult,
    CompressionStrategy,
    ContextCompressor,
    LongContextHandler,
)
from triple_hybrid_rag.retrieval.corrective_rag import (
    CorrectionAction,
    CorrectiveRAG,
    CRAGConfig,
    CRAGResult,
    KnowledgeRefiner,
    RetrievalAssessment,
    RetrievalQuality,
)
from triple_hybrid_rag.retrieval.diversity import (
    DiversityConfig,
    DiversityOptimizer,
    DiversityResult,
    IntentDiversifier,
)
from triple_hybrid_rag.retrieval.hierarchical import (
    AutoMergingRetriever,
    DocumentNode,
    HierarchicalChunk,
    ParentDocumentConfig,
    ParentDocumentRetriever,
    SentenceWindowConfig,
    SentenceWindowRetriever,
)
from triple_hybrid_rag.retrieval.hyde import (
    HyDEConfig,
    HyDEEnsemble,
    HyDEGenerator,
    HyDEResult,
)
from triple_hybrid_rag.retrieval.multi_stage_rerank import (
    ListwiseReranker,
    MultiStageReranker,
    RerankedResult,
    RerankerConfig,
)
from triple_hybrid_rag.retrieval.multimodal import (
    ColBERTConfig,
    ColBERTRetriever,
    ModalityType,
    MultimodalConfig,
    MultimodalContent,
    MultimodalResult,
    MultimodalRetriever,
    MultiVectorRetriever,
)
from triple_hybrid_rag.retrieval.observability import (
    ComponentType,
    MetricsCollector,
    PipelineMetrics,
    RAGObserver,
    SpanContext,
    Tracer,
    get_global_observer,
    traced,
)
from triple_hybrid_rag.retrieval.query_expansion import (
    ExpandedQuery,
    QueryExpander,
    QueryExpansionConfig,
    RAGFusion,
)
from triple_hybrid_rag.retrieval.query_router import (
    AdaptiveRouter,
    QueryCategory,
    QueryClassification,
    QueryClassifier,
    QueryRouter,
    RetrievalStrategy,
    RouterConfig,
    RoutingDecision,
)
from triple_hybrid_rag.retrieval.self_rag import (
    AdaptiveRAG,
    GenerationResult,
    PassageEvaluation,
    RelevanceLevel,
    RetrievalDecision,
    SelfRAG,
    SelfRAGConfig,
    SupportLevel,
)
from triple_hybrid_rag.retrieval.splade import (
    SparseVector,
    SpladeConfig,
    SpladeEncoder,
    SpladeResult,
    SpladeRetriever,
)
from triple_hybrid_rag.retrieval.strategies import (
    AgenticRAGStrategy,
    CorrectiveRAGStrategy,
    RAGStrategy,
    RAGStrategyRouter,
    SelfRAGStrategy,
    StrategyRegistry,
)

__all__ = [
    # HyDE
    "HyDEGenerator",
    "HyDEConfig",
    "HyDEResult",
    "HyDEEnsemble",
    # Query Expansion
    "QueryExpander",
    "QueryExpansionConfig",
    "ExpandedQuery",
    "RAGFusion",
    # Multi-Stage Reranking
    "MultiStageReranker",
    "RerankerConfig",
    "RerankedResult",
    "ListwiseReranker",
    # Diversity
    "DiversityOptimizer",
    "DiversityConfig",
    "DiversityResult",
    "IntentDiversifier",
    # Adaptive Fusion
    "AdaptiveRRFFusion",
    "AdaptiveFusionConfig",
    "AdaptiveFusionPredictor",
    "QueryFeatureExtractor",
    "FusionWeights",
    "QueryFeatures",
    "QueryIntent",
    # Context Compression
    "ContextCompressor",
    "CompressionConfig",
    "CompressionResult",
    "CompressionStrategy",
    "LongContextHandler",
    # SPLADE
    "SpladeEncoder",
    "SpladeRetriever",
    "SpladeConfig",
    "SpladeResult",
    "SparseVector",
    # Query Router
    "QueryRouter",
    "QueryClassifier",
    "QueryClassification",
    "QueryCategory",
    "RetrievalStrategy",
    "RoutingDecision",
    "RouterConfig",
    "AdaptiveRouter",
    # Caching
    "QueryCache",
    "CacheConfig",
    "CacheStrategy",
    "CacheEntry",
    "CacheStats",
    "MultiLevelCache",
    # Observability
    "RAGObserver",
    "MetricsCollector",
    "Tracer",
    "SpanContext",
    "PipelineMetrics",
    "ComponentType",
    "traced",
    "get_global_observer",
    # Batch Processing
    "BatchProcessor",
    "StreamingBatchProcessor",
    "BatchConfig",
    "BatchQuery",
    "BatchResult",
    "BatchStats",
    "Priority",
    # Self-RAG
    "SelfRAG",
    "SelfRAGConfig",
    "AdaptiveRAG",
    "RetrievalDecision",
    "SupportLevel",
    "RelevanceLevel",
    "PassageEvaluation",
    "GenerationResult",
    # Hierarchical Retrieval
    "ParentDocumentRetriever",
    "ParentDocumentConfig",
    "SentenceWindowRetriever",
    "SentenceWindowConfig",
    "AutoMergingRetriever",
    "DocumentNode",
    "HierarchicalChunk",
    # Corrective RAG
    "CorrectiveRAG",
    "CRAGConfig",
    "CRAGResult",
    "RetrievalQuality",
    "CorrectionAction",
    "RetrievalAssessment",
    "KnowledgeRefiner",
    # Multimodal
    "MultimodalRetriever",
    "MultimodalConfig",
    "MultimodalContent",
    "MultimodalResult",
    "ModalityType",
    "ColBERTRetriever",
    "ColBERTConfig",
    "MultiVectorRetriever",
    # Agentic RAG
    "AgenticRAG",
    "AgenticRAGConfig",
    "AgenticRAGResult",
    "Tool",
    "ToolResult",
    "ToolType",
    "SearchTool",
    "CalculateTool",
    "SummarizeTool",
    "AgentAction",
    "AgentStep",
    "StreamingRAG",
    "RAGOrchestrator",
    # Strategies
    "RAGStrategy",
    "SelfRAGStrategy",
    "AgenticRAGStrategy",
    "CorrectiveRAGStrategy",
    "StrategyRegistry",
    "RAGStrategyRouter",
]
