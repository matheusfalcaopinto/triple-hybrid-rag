# Ultimate RAG Feature Checklist

## Multimodal document ingestion

Priority: must_have

Parse text, tables, figures, formulas, page regions, and scanned content into evidence-ready units.

Groups: ingestion_parsing, multimodal_multilingual

Top supporting papers:
- `2604.13731` Doc-V*:Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA (core, support 6)
- `2508.17079` Zero-shot Multimodal Document Retrieval via Cross-modal Question Generation (core, support 4)
- `2509.02123` CMRAG: Co-modality-based visual document retrieval and question answering (core, support 4)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core, support 4)
- `2510.12323` RAG-Anything: All-in-One RAG Framework (core, support 4)
- `2603.01666` Beyond the Grid: Layout-Informed Multi-Vector Retrieval with Parsed Visual Document Representations (core, support 4)
- `2604.10167` Visual Late Chunking: An Empirical Study of Contextual Chunking for Efficient Visual Document Retrieval (core, support 4)
- `2509.00798` Progressive Multimodal Search and Reasoning for Knowledge-Intensive Visual Question Answering (high_value_support, support 4)

## Hybrid dense+sparse+graph retrieval

Priority: must_have

Combine vector, sparse, graph, and relational evidence paths behind one routing policy.

Groups: retrieval_routing, graph_hybrid_indexing

Top supporting papers:
- `2510.10114` LinearRAG: Linear Graph Retrieval Augmented Generation on Large-scale Corpora (core, support 7)
- `2509.10467` DSRAG: A Domain-Specific Retrieval Framework Based on Document-derived Multimodal Knowledge Graph (core, support 6)
- `2509.21336` HetaRAG: Hybrid Deep Retrieval-Augmented Generation across Heterogeneous Data Stores (core, support 6)
- `2604.20844` AtomicRAG: Atom-Entity Graphs for Retrieval-Augmented Generation (core, support 6)
- `2601.15678` Connect the Dots: Knowledge Graph-Guided Crawler Attack on Retrieval-Augmented Generation Systems (core, support 5)
- `2602.12278` AttentionRetriever: Attention Layers are Secretly Long Document Retrievers (core, support 5)
- `2602.20926` HELP: HyperNode Expansion and Logical Path-Guided Evidence Localization for Accurate and Efficient GraphRAG (core, support 5)
- `2603.01666` Beyond the Grid: Layout-Informed Multi-Vector Retrieval with Parsed Visual Document Representations (core, support 5)

## Adaptive query routing and search-depth control

Priority: must_have

Choose search depth, retrieval mode, and execution path dynamically from query intent and uncertainty.

Groups: retrieval_routing, agent_orchestration

Top supporting papers:
- `2603.14229` Agentic DAG-Orchestrated Planner Framework for Multi-Modal, Multi-Hop Question Answering in Hybrid Data Lakes (core, support 7)
- `2604.04565` PassiveQA: A Three-Action Framework for Epistemically Calibrated Question Answering via Supervised Finetuning (core, support 7)
- `2604.20860` RealRoute: Dynamic Query Routing System via Retrieve-then-Verify Paradigm (high_value_support, support 7)
- `2602.00296` RAGRouter-Bench: A Dataset and Benchmark for Adaptive RAG Routing (high_value_support, support 6)
- `2604.03173` Detecting and Correcting Reference Hallucinations in Commercial LLMs and Deep Research Agents (high_value_support, support 6)
- `2604.04503` Memory Intelligence Agent (high_value_support, support 6)
- `2509.02123` CMRAG: Co-modality-based visual document retrieval and question answering (core, support 5)
- `2509.07666` MoLoRAG: Bootstrapping Document Understanding via Multi-modal Logic-aware Retrieval (core, support 5)

## Planner-executor-verifier agent graph

Priority: must_have

Run specialized agents over a graph workflow instead of a single-shot RAG chain.

Groups: agent_orchestration, reliability_evaluation

Top supporting papers:
- `2604.05952` Towards Trustworthy Report Generation: A Deep Research Agent with Progressive Confidence Estimation and Calibration (high_value_support, support 6)
- `2604.04565` PassiveQA: A Three-Action Framework for Epistemically Calibrated Question Answering via Supervised Finetuning (core, support 4)
- `2509.21336` HetaRAG: Hybrid Deep Retrieval-Augmented Generation across Heterogeneous Data Stores (core, support 3)
- `2603.08329` SPD-RAG: Sub-Agent Per Document Retrieval-Augmented Generation (core, support 3)
- `2603.14229` Agentic DAG-Orchestrated Planner Framework for Multi-Modal, Multi-Hop Question Answering in Hybrid Data Lakes (core, support 3)
- `2602.03304` To Search or Not to Search: Aligning the Decision Boundary of Deep Search Agents via Causal Intervention (high_value_support, support 3)
- `2604.03173` Detecting and Correcting Reference Hallucinations in Commercial LLMs and Deep Research Agents (high_value_support, support 3)
- `2604.04503` Memory Intelligence Agent (high_value_support, support 3)

## Long-horizon memory and retrieval trace reuse

Priority: must_have

Persist successful retrieval trajectories, user context, and reusable evidence structures.

Groups: memory_personalization, agent_orchestration

Top supporting papers:
- `2509.00798` Progressive Multimodal Search and Reasoning for Knowledge-Intensive Visual Question Answering (high_value_support, support 4)
- `2601.05488` MemBuilder: Reinforcing LLMs for Long-Term Memory Construction via Attributed Dense Rewards (high_value_support, support 4)
- `2603.00503` M$^2$: Dual-Memory Augmentation for Long-Horizon Web Agents via Trajectory Summarization and Insight Retrieval (high_value_support, support 4)
- `2603.01425` LaSER: Internalizing Explicit Reasoning into Latent Space for Dense Retrieval (high_value_support, support 4)
- `2604.03675` PRAISE: Prefix-Based Rollout Reuse in Agentic Search Training (high_value_support, support 4)
- `2604.09508` VISOR: Agentic Visual Retrieval-Augmented Generation via Iterative Search and Over-horizon Reasoning (high_value_support, support 4)
- `2604.11193` TRACE: An Experiential Framework for Coherent Multi-hop Knowledge Graph Question Answering (high_value_support, support 4)
- `2604.11407` Retrieval as Generation: A Unified Framework with Self-Triggered Information Planning (high_value_support, support 4)

## Hallucination control and answer verification

Priority: must_have

Detect unsupported claims, verify evidence, calibrate confidence, and abstain when needed.

Groups: reliability_evaluation

Top supporting papers:
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core, support 5)
- `2603.03293` SE-Search: Self-Evolving Search Agent via Memory and Dense Reward (core, support 5)
- `2604.08046` Guaranteeing Knowledge Integration with Joint Decoding for Retrieval-Augmented Generation (core, support 5)
- `2604.20844` AtomicRAG: Atom-Entity Graphs for Retrieval-Augmented Generation (core, support 5)
- `2602.06034` V-Retrver: Evidence-Driven Agentic Reasoning for Universal Multimodal Retrieval (high_value_support, support 5)
- `2603.07670` Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers (high_value_support, support 5)
- `2604.05952` Towards Trustworthy Report Generation: A Deep Research Agent with Progressive Confidence Estimation and Calibration (high_value_support, support 5)
- `2604.18235` Negative Advantage Is a Double-Edged Sword: Calibrating Advantage in GRPO for Deep Search (high_value_support, support 5)

## Multilingual retrieval and answer grounding

Priority: should_have

Support cross-lingual retrieval, localized chunking, and multilingual response grounding.

Groups: multimodal_multilingual, retrieval_routing

Top supporting papers:
- `2508.17079` Zero-shot Multimodal Document Retrieval via Cross-modal Question Generation (core, support 3)
- `2602.12278` AttentionRetriever: Attention Layers are Secretly Long Document Retrievers (core, support 3)
- `2603.01425` LaSER: Internalizing Explicit Reasoning into Latent Space for Dense Retrieval (high_value_support, support 3)
- `2509.02123` CMRAG: Co-modality-based visual document retrieval and question answering (core, support 2)
- `2509.07666` MoLoRAG: Bootstrapping Document Understanding via Multi-modal Logic-aware Retrieval (core, support 2)
- `2509.10467` DSRAG: A Domain-Specific Retrieval Framework Based on Document-derived Multimodal Knowledge Graph (core, support 2)
- `2509.21336` HetaRAG: Hybrid Deep Retrieval-Augmented Generation across Heterogeneous Data Stores (core, support 2)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core, support 2)

## Runtime optimization and serving efficiency

Priority: must_have

Use memory-aware serving, cache reuse, and context packing to keep the system fast and affordable.

Groups: performance_serving

Top supporting papers:
- `2603.09250` Evoking User Memory: Personalizing LLM via Recollection-Familiarity Adaptive Retrieval (high_value_support, support 5)
- `2309.06180` Efficient Memory Management for Large Language Model Serving with PagedAttention (adjacent_support, support 5)
- `2603.01425` LaSER: Internalizing Explicit Reasoning into Latent Space for Dense Retrieval (high_value_support, support 4)
- `2603.07670` Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers (high_value_support, support 4)
- `2603.15421` CLAG: Adaptive Memory Organization via Agent-Driven Clustering for Small Language Model Agents (high_value_support, support 4)
- `2604.11193` TRACE: An Experiential Framework for Coherent Multi-hop Knowledge Graph Question Answering (high_value_support, support 4)
- `2604.12967` Cycle-Consistent Search: Question Reconstructability as a Proxy Reward for Search Agent Training (high_value_support, support 4)
- `2602.20926` HELP: HyperNode Expansion and Logical Path-Guided Evidence Localization for Accurate and Efficient GraphRAG (core, support 3)

## End-to-end benchmark harness

Priority: must_have

Measure retrieval quality, evidence coverage, answer quality, latency, and robustness across modalities.

Groups: reliability_evaluation, ingestion_parsing

Top supporting papers:
- `2508.17079` Zero-shot Multimodal Document Retrieval via Cross-modal Question Generation (core, support 3)
- `2509.02123` CMRAG: Co-modality-based visual document retrieval and question answering (core, support 3)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core, support 3)
- `2602.19961` Unlocking Multimodal Document Intelligence: From Current Triumphs to Future Frontiers of Visual Document Retrieval (core, support 3)
- `2602.20926` HELP: HyperNode Expansion and Logical Path-Guided Evidence Localization for Accurate and Efficient GraphRAG (core, support 3)
- `2603.01666` Beyond the Grid: Layout-Informed Multi-Vector Retrieval with Parsed Visual Document Representations (core, support 3)
- `2603.03293` SE-Search: Self-Evolving Search Agent via Memory and Dense Reward (core, support 3)
- `2603.08329` SPD-RAG: Sub-Agent Per Document Retrieval-Augmented Generation (core, support 3)

## Retrieval attack and poisoning resilience

Priority: should_have

Harden the system against poisoned corpora, manipulated links, and retrieval-time attacks.

Groups: reliability_evaluation, graph_hybrid_indexing

Top supporting papers:
- `2604.05952` Towards Trustworthy Report Generation: A Deep Research Agent with Progressive Confidence Estimation and Calibration (high_value_support, support 4)
- `2602.03304` To Search or Not to Search: Aligning the Decision Boundary of Deep Search Agents via Causal Intervention (high_value_support, support 3)
- `2604.20860` RealRoute: Dynamic Query Routing System via Retrieve-then-Verify Paradigm (high_value_support, support 3)
- `2509.21336` HetaRAG: Hybrid Deep Retrieval-Augmented Generation across Heterogeneous Data Stores (core, support 2)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core, support 2)
- `2603.03293` SE-Search: Self-Evolving Search Agent via Memory and Dense Reward (core, support 2)
- `2603.28773` UltRAG: a Universal Simple Scalable Recipe for Knowledge Graph RAG (core, support 2)
- `2604.04565` PassiveQA: A Three-Action Framework for Epistemically Calibrated Question Answering via Supervised Finetuning (core, support 2)

## Evidence explainability and citation trace

Priority: must_have

Expose why a passage, node, or document was selected and how it influenced the final answer.

Groups: reliability_evaluation, agent_orchestration

Top supporting papers:
- `2602.06034` V-Retrver: Evidence-Driven Agentic Reasoning for Universal Multimodal Retrieval (high_value_support, support 4)
- `2603.07670` Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers (high_value_support, support 4)
- `2604.05952` Towards Trustworthy Report Generation: A Deep Research Agent with Progressive Confidence Estimation and Calibration (high_value_support, support 4)
- `2604.18235` Negative Advantage Is a Double-Edged Sword: Calibrating Advantage in GRPO for Deep Search (high_value_support, support 4)
- `2508.17079` Zero-shot Multimodal Document Retrieval via Cross-modal Question Generation (core, support 3)
- `2509.02123` CMRAG: Co-modality-based visual document retrieval and question answering (core, support 3)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core, support 3)
- `2602.19961` Unlocking Multimodal Document Intelligence: From Current Triumphs to Future Frontiers of Visual Document Retrieval (core, support 3)

## Continuous learning from retrieval outcomes

Priority: should_have

Use successful and failed runs to refine routing, search, memory, and prompting policies.

Groups: memory_personalization, retrieval_routing, agent_orchestration

Top supporting papers:
- `2603.09250` Evoking User Memory: Personalizing LLM via Recollection-Familiarity Adaptive Retrieval (high_value_support, support 6)
- `2309.06180` Efficient Memory Management for Large Language Model Serving with PagedAttention (adjacent_support, support 5)
- `2603.14229` Agentic DAG-Orchestrated Planner Framework for Multi-Modal, Multi-Hop Question Answering in Hybrid Data Lakes (core, support 4)
- `2603.01425` LaSER: Internalizing Explicit Reasoning into Latent Space for Dense Retrieval (high_value_support, support 4)
- `2603.06660` Approximate Nearest Neighbor Search for Modern AI: A Projection-Augmented Graph Approach (high_value_support, support 4)
- `2603.07670` Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers (high_value_support, support 4)
- `2603.15421` CLAG: Adaptive Memory Organization via Agent-Driven Clustering for Small Language Model Agents (high_value_support, support 4)
- `2604.04503` Memory Intelligence Agent (high_value_support, support 4)
