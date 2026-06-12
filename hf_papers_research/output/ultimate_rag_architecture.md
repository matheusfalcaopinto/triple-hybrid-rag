# Ultimate RAG Architecture

This architecture is synthesized from the grouped 80-paper ultimate-RAG corpus.

## Ingestion And Parsing Layer

Goal: Convert raw enterprise data and documents into structured, chunked, citation-ready retrieval assets.

Primary groups:
- Ingestion And Parsing
- Multimodal And Multilingual

Responsibilities:
- ingest PDFs, HTML, Office docs, images, tables, slides, diagrams, and scanned documents
- perform OCR, layout parsing, formula extraction, chart/figure caption linking, and metadata normalization
- produce chunk families for text, tables, figures, and page regions with traceable provenance
- support multilingual preprocessing, translation hooks, and modality-aware chunking

Outputs:
- document objects with page/region provenance
- multimodal chunks and embeddings
- layout graphs, table objects, and ingestion metadata

Key papers:
- `2604.13731` Doc-V*:Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA (core)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core)
- `2509.02123` CMRAG: Co-modality-based visual document retrieval and question answering (core)
- `2603.01666` Beyond the Grid: Layout-Informed Multi-Vector Retrieval with Parsed Visual Document Representations (core)
- `2508.17079` Zero-shot Multimodal Document Retrieval via Cross-modal Question Generation (core)

## Retrieval And Routing Layer

Goal: Choose the right retriever path and search strategy per query while keeping latency under control.

Primary groups:
- Retrieval And Routing
- Performance And Serving

Responsibilities:
- run query understanding, decomposition, reformulation, and search-depth selection
- route among dense, sparse, graph, multimodal, and long-context retrieval paths
- apply retriever ensembles, reranking, retrieve-then-verify loops, and adaptive stopping
- optimize for precision/recall, latency, and failure recovery under difficult questions

Outputs:
- ranked evidence candidates
- retrieval traces and confidence signals
- routing decisions and search policy telemetry

Key papers:
- `2604.04565` PassiveQA: A Three-Action Framework for Epistemically Calibrated Question Answering via Supervised Finetuning (core)
- `2604.20860` RealRoute: Dynamic Query Routing System via Retrieve-then-Verify Paradigm (high_value_support)
- `2603.14229` Agentic DAG-Orchestrated Planner Framework for Multi-Modal, Multi-Hop Question Answering in Hybrid Data Lakes (core)
- `2603.03293` SE-Search: Self-Evolving Search Agent via Memory and Dense Reward (core)
- `2603.28773` UltRAG: a Universal Simple Scalable Recipe for Knowledge Graph RAG (core)
- `2603.09250` Evoking User Memory: Personalizing LLM via Recollection-Familiarity Adaptive Retrieval (high_value_support)
- `2602.20926` HELP: HyperNode Expansion and Logical Path-Guided Evidence Localization for Accurate and Efficient GraphRAG (core)
- `2603.06660` Approximate Nearest Neighbor Search for Modern AI: A Projection-Augmented Graph Approach (high_value_support)

## Graph And Hybrid Knowledge Layer

Goal: Fuse vector indexes, graph structures, and memory stores into one coherent knowledge substrate.

Primary groups:
- Graph And Hybrid Indexing
- Memory And Personalization

Responsibilities:
- maintain vector, sparse, graph, and hybrid indexes over the same corpus
- build entity, relation, citation, section, and cross-document graphs
- support write-time reconciliation, deduplication, ontology alignment, and graph expansion
- store long-term memory, reusable trajectories, and user or tenant context safely

Outputs:
- hybrid searchable knowledge stores
- graph neighborhoods and memory capsules
- cross-document link structures and persistent state

Key papers:
- `2510.10114` LinearRAG: Linear Graph Retrieval Augmented Generation on Large-scale Corpora (core)
- `2509.21336` HetaRAG: Hybrid Deep Retrieval-Augmented Generation across Heterogeneous Data Stores (core)
- `2509.10467` DSRAG: A Domain-Specific Retrieval Framework Based on Document-derived Multimodal Knowledge Graph (core)
- `2604.20844` AtomicRAG: Atom-Entity Graphs for Retrieval-Augmented Generation (core)
- `2603.28773` UltRAG: a Universal Simple Scalable Recipe for Knowledge Graph RAG (core)
- `2603.09250` Evoking User Memory: Personalizing LLM via Recollection-Familiarity Adaptive Retrieval (high_value_support)
- `2603.15421` CLAG: Adaptive Memory Organization via Agent-Driven Clustering for Small Language Model Agents (high_value_support)
- `2603.07670` Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers (high_value_support)

## Agent Orchestration Layer

Goal: Coordinate planner, retriever, verifier, and synthesizer agents in a graph-based workflow.

Primary groups:
- Agent Orchestration
- Retrieval And Routing

Responsibilities:
- orchestrate planner-executor-verifier-reflector loops
- assign sub-agents per document, per hop, or per hypothesis when useful
- allow tool use, staged reasoning, and fallback execution paths
- capture trajectories for reuse, distillation, and online improvement

Outputs:
- agent traces and intermediate hypotheses
- validated evidence bundles
- final response plans and execution logs

Key papers:
- `2604.04565` PassiveQA: A Three-Action Framework for Epistemically Calibrated Question Answering via Supervised Finetuning (core)
- `2603.14229` Agentic DAG-Orchestrated Planner Framework for Multi-Modal, Multi-Hop Question Answering in Hybrid Data Lakes (core)
- `2604.05952` Towards Trustworthy Report Generation: A Deep Research Agent with Progressive Confidence Estimation and Calibration (high_value_support)
- `2604.20860` RealRoute: Dynamic Query Routing System via Retrieve-then-Verify Paradigm (high_value_support)
- `2603.03293` SE-Search: Self-Evolving Search Agent via Memory and Dense Reward (core)
- `2603.28773` UltRAG: a Universal Simple Scalable Recipe for Knowledge Graph RAG (core)

## Reliability, Evaluation, And Governance Layer

Goal: Make answers verifiable, calibrated, and measurable while defending against failure modes.

Primary groups:
- Reliability And Evaluation
- Retrieval And Routing

Responsibilities:
- detect hallucinations, unsupported claims, retrieval poisoning, and citation failures
- run verification, calibration, self-check, contrastive retrieval, and abstention logic
- benchmark end-to-end quality with document, retrieval, reasoning, and factuality metrics
- log evidence coverage, confidence, and policy decisions for auditability

Outputs:
- confidence and calibration scores
- benchmark dashboards and regression reports
- governance artifacts and answer-level evidence audits

Key papers:
- `2603.03293` SE-Search: Self-Evolving Search Agent via Memory and Dense Reward (core)
- `2510.03663` UNIDOC-BENCH: A Unified Benchmark for Document-Centric Multimodal RAG (core)
- `2604.08046` Guaranteeing Knowledge Integration with Joint Decoding for Retrieval-Augmented Generation (core)
- `2604.20844` AtomicRAG: Atom-Entity Graphs for Retrieval-Augmented Generation (core)
- `2604.06179` ARIA: Adaptive Retrieval Intelligence Assistant -- A Multimodal RAG Framework for Domain-Specific Engineering Education (core)
- `2604.04565` PassiveQA: A Three-Action Framework for Epistemically Calibrated Question Answering via Supervised Finetuning (core)
- `2604.20860` RealRoute: Dynamic Query Routing System via Retrieve-then-Verify Paradigm (high_value_support)
- `2603.14229` Agentic DAG-Orchestrated Planner Framework for Multi-Modal, Multi-Hop Question Answering in Hybrid Data Lakes (core)

## Serving, Optimization, And Runtime Layer

Goal: Serve the whole stack efficiently at scale with memory-aware runtime optimization.

Primary groups:
- Performance And Serving
- Memory And Personalization

Responsibilities:
- control batching, cache reuse, paged memory management, and context packing
- compress or distill memories, retrieved evidence, and intermediate traces
- manage latency budgets across retrieval, reranking, tool use, and generation
- support online adaptation without destabilizing reliability

Outputs:
- runtime policies and latency budgets
- cache and memory telemetry
- scaling levers for throughput and cost control

Key papers:
- `2603.09250` Evoking User Memory: Personalizing LLM via Recollection-Familiarity Adaptive Retrieval (high_value_support)
- `2602.20926` HELP: HyperNode Expansion and Logical Path-Guided Evidence Localization for Accurate and Efficient GraphRAG (core)
- `2603.06660` Approximate Nearest Neighbor Search for Modern AI: A Projection-Augmented Graph Approach (high_value_support)
- `2604.10167` Visual Late Chunking: An Empirical Study of Contextual Chunking for Efficient Visual Document Retrieval (core)
- `2603.01425` LaSER: Internalizing Explicit Reasoning into Latent Space for Dense Retrieval (high_value_support)
- `2603.15421` CLAG: Adaptive Memory Organization via Agent-Driven Clustering for Small Language Model Agents (high_value_support)
- `2603.07670` Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers (high_value_support)
- `2604.12967` Cycle-Consistent Search: Question Reconstructability as a Proxy Reward for Search Agent Training (high_value_support)
