from __future__ import annotations

import json
from pathlib import Path


GROUPED_JSON = Path("hf_papers_research/output/papers_grouped_ultimate_rag.json")
MATRIX_JSON = Path("hf_papers_research/output/papers_capability_matrix_ultimate_rag.json")

ARCHITECTURE_MD = Path("hf_papers_research/output/ultimate_rag_architecture.md")
PRIORITY_JSON = Path("hf_papers_research/output/ultimate_rag_group_priorities.json")
PRIORITY_MD = Path("hf_papers_research/output/ultimate_rag_group_priorities.md")
CHECKLIST_JSON = Path("hf_papers_research/output/ultimate_rag_feature_checklist.json")
CHECKLIST_MD = Path("hf_papers_research/output/ultimate_rag_feature_checklist.md")


MODULES = [
    {
        "id": "m1_ingestion",
        "name": "Ingestion And Parsing Layer",
        "groups": ["ingestion_parsing", "multimodal_multilingual"],
        "goal": "Convert raw enterprise data and documents into structured, chunked, citation-ready retrieval assets.",
        "responsibilities": [
            "ingest PDFs, HTML, Office docs, images, tables, slides, diagrams, and scanned documents",
            "perform OCR, layout parsing, formula extraction, chart/figure caption linking, and metadata normalization",
            "produce chunk families for text, tables, figures, and page regions with traceable provenance",
            "support multilingual preprocessing, translation hooks, and modality-aware chunking",
        ],
        "outputs": [
            "document objects with page/region provenance",
            "multimodal chunks and embeddings",
            "layout graphs, table objects, and ingestion metadata",
        ],
    },
    {
        "id": "m2_retrieval",
        "name": "Retrieval And Routing Layer",
        "groups": ["retrieval_routing", "performance_serving"],
        "goal": "Choose the right retriever path and search strategy per query while keeping latency under control.",
        "responsibilities": [
            "run query understanding, decomposition, reformulation, and search-depth selection",
            "route among dense, sparse, graph, multimodal, and long-context retrieval paths",
            "apply retriever ensembles, reranking, retrieve-then-verify loops, and adaptive stopping",
            "optimize for precision/recall, latency, and failure recovery under difficult questions",
        ],
        "outputs": [
            "ranked evidence candidates",
            "retrieval traces and confidence signals",
            "routing decisions and search policy telemetry",
        ],
    },
    {
        "id": "m3_knowledge",
        "name": "Graph And Hybrid Knowledge Layer",
        "groups": ["graph_hybrid_indexing", "memory_personalization"],
        "goal": "Fuse vector indexes, graph structures, and memory stores into one coherent knowledge substrate.",
        "responsibilities": [
            "maintain vector, sparse, graph, and hybrid indexes over the same corpus",
            "build entity, relation, citation, section, and cross-document graphs",
            "support write-time reconciliation, deduplication, ontology alignment, and graph expansion",
            "store long-term memory, reusable trajectories, and user or tenant context safely",
        ],
        "outputs": [
            "hybrid searchable knowledge stores",
            "graph neighborhoods and memory capsules",
            "cross-document link structures and persistent state",
        ],
    },
    {
        "id": "m4_agent",
        "name": "Agent Orchestration Layer",
        "groups": ["agent_orchestration", "retrieval_routing"],
        "goal": "Coordinate planner, retriever, verifier, and synthesizer agents in a graph-based workflow.",
        "responsibilities": [
            "orchestrate planner-executor-verifier-reflector loops",
            "assign sub-agents per document, per hop, or per hypothesis when useful",
            "allow tool use, staged reasoning, and fallback execution paths",
            "capture trajectories for reuse, distillation, and online improvement",
        ],
        "outputs": [
            "agent traces and intermediate hypotheses",
            "validated evidence bundles",
            "final response plans and execution logs",
        ],
    },
    {
        "id": "m5_reliability",
        "name": "Reliability, Evaluation, And Governance Layer",
        "groups": ["reliability_evaluation", "retrieval_routing"],
        "goal": "Make answers verifiable, calibrated, and measurable while defending against failure modes.",
        "responsibilities": [
            "detect hallucinations, unsupported claims, retrieval poisoning, and citation failures",
            "run verification, calibration, self-check, contrastive retrieval, and abstention logic",
            "benchmark end-to-end quality with document, retrieval, reasoning, and factuality metrics",
            "log evidence coverage, confidence, and policy decisions for auditability",
        ],
        "outputs": [
            "confidence and calibration scores",
            "benchmark dashboards and regression reports",
            "governance artifacts and answer-level evidence audits",
        ],
    },
    {
        "id": "m6_serving",
        "name": "Serving, Optimization, And Runtime Layer",
        "groups": ["performance_serving", "memory_personalization"],
        "goal": "Serve the whole stack efficiently at scale with memory-aware runtime optimization.",
        "responsibilities": [
            "control batching, cache reuse, paged memory management, and context packing",
            "compress or distill memories, retrieved evidence, and intermediate traces",
            "manage latency budgets across retrieval, reranking, tool use, and generation",
            "support online adaptation without destabilizing reliability",
        ],
        "outputs": [
            "runtime policies and latency budgets",
            "cache and memory telemetry",
            "scaling levers for throughput and cost control",
        ],
    },
]


GROUP_CAPABILITY_WEIGHTS = {
    "ingestion_parsing": ["document_intelligence", "multimodal_retrieval", "benchmarking_eval"],
    "retrieval_routing": ["dense_sparse_retrieval", "reranking_routing", "query_planning"],
    "graph_hybrid_indexing": ["graph_rag", "vector_indexing", "hybrid_search"],
    "agent_orchestration": ["agentic_workflows", "query_planning", "verification_calibration"],
    "memory_personalization": ["memory_systems", "personalization", "performance_scaling"],
    "multimodal_multilingual": ["multimodal_retrieval", "document_intelligence", "multilingual_support"],
    "reliability_evaluation": ["hallucination_control", "verification_calibration", "benchmarking_eval"],
    "performance_serving": ["performance_scaling", "vector_indexing", "memory_systems"],
}


FEATURES = [
    {
        "id": "f01_multimodal_ingestion",
        "name": "Multimodal document ingestion",
        "priority": "must_have",
        "groups": ["ingestion_parsing", "multimodal_multilingual"],
        "capabilities": ["document_intelligence", "multimodal_retrieval"],
        "description": "Parse text, tables, figures, formulas, page regions, and scanned content into evidence-ready units.",
    },
    {
        "id": "f02_hybrid_retrieval",
        "name": "Hybrid dense+sparse+graph retrieval",
        "priority": "must_have",
        "groups": ["retrieval_routing", "graph_hybrid_indexing"],
        "capabilities": ["dense_sparse_retrieval", "graph_rag", "vector_indexing", "hybrid_search"],
        "description": "Combine vector, sparse, graph, and relational evidence paths behind one routing policy.",
    },
    {
        "id": "f03_query_routing",
        "name": "Adaptive query routing and search-depth control",
        "priority": "must_have",
        "groups": ["retrieval_routing", "agent_orchestration"],
        "capabilities": ["query_planning", "reranking_routing", "agentic_workflows"],
        "description": "Choose search depth, retrieval mode, and execution path dynamically from query intent and uncertainty.",
    },
    {
        "id": "f04_agent_graph",
        "name": "Planner-executor-verifier agent graph",
        "priority": "must_have",
        "groups": ["agent_orchestration", "reliability_evaluation"],
        "capabilities": ["agentic_workflows", "verification_calibration"],
        "description": "Run specialized agents over a graph workflow instead of a single-shot RAG chain.",
    },
    {
        "id": "f05_memory",
        "name": "Long-horizon memory and retrieval trace reuse",
        "priority": "must_have",
        "groups": ["memory_personalization", "agent_orchestration"],
        "capabilities": ["memory_systems", "personalization"],
        "description": "Persist successful retrieval trajectories, user context, and reusable evidence structures.",
    },
    {
        "id": "f06_reliability",
        "name": "Hallucination control and answer verification",
        "priority": "must_have",
        "groups": ["reliability_evaluation"],
        "capabilities": ["hallucination_control", "verification_calibration", "benchmarking_eval"],
        "description": "Detect unsupported claims, verify evidence, calibrate confidence, and abstain when needed.",
    },
    {
        "id": "f07_multilingual",
        "name": "Multilingual retrieval and answer grounding",
        "priority": "should_have",
        "groups": ["multimodal_multilingual", "retrieval_routing"],
        "capabilities": ["multilingual_support", "dense_sparse_retrieval"],
        "description": "Support cross-lingual retrieval, localized chunking, and multilingual response grounding.",
    },
    {
        "id": "f08_runtime",
        "name": "Runtime optimization and serving efficiency",
        "priority": "must_have",
        "groups": ["performance_serving"],
        "capabilities": ["performance_scaling", "memory_systems"],
        "description": "Use memory-aware serving, cache reuse, and context packing to keep the system fast and affordable.",
    },
    {
        "id": "f09_benchmarks",
        "name": "End-to-end benchmark harness",
        "priority": "must_have",
        "groups": ["reliability_evaluation", "ingestion_parsing"],
        "capabilities": ["benchmarking_eval"],
        "description": "Measure retrieval quality, evidence coverage, answer quality, latency, and robustness across modalities.",
    },
    {
        "id": "f10_security",
        "name": "Retrieval attack and poisoning resilience",
        "priority": "should_have",
        "groups": ["reliability_evaluation", "graph_hybrid_indexing"],
        "capabilities": ["hallucination_control", "verification_calibration"],
        "description": "Harden the system against poisoned corpora, manipulated links, and retrieval-time attacks.",
    },
    {
        "id": "f11_explainability",
        "name": "Evidence explainability and citation trace",
        "priority": "must_have",
        "groups": ["reliability_evaluation", "agent_orchestration"],
        "capabilities": ["verification_calibration", "benchmarking_eval"],
        "description": "Expose why a passage, node, or document was selected and how it influenced the final answer.",
    },
    {
        "id": "f12_continuous_improvement",
        "name": "Continuous learning from retrieval outcomes",
        "priority": "should_have",
        "groups": ["memory_personalization", "retrieval_routing", "agent_orchestration"],
        "capabilities": ["memory_systems", "query_planning", "performance_scaling"],
        "description": "Use successful and failed runs to refine routing, search, memory, and prompting policies.",
    },
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def tier_rank(tier: str) -> int:
    return {"core": 0, "high_value_support": 1, "adjacent_support": 2}[tier]


def top_papers_for_group(rows: list[dict], group: str, limit: int = 10) -> list[dict]:
    weights = GROUP_CAPABILITY_WEIGHTS[group]
    ranked = []
    for row in rows:
        if group not in row["groups"]:
            continue
        score = sum(row.get(capability, 0) for capability in weights)
        score += 2 if row["ultimate_rag_tier"] == "core" else 1 if row["ultimate_rag_tier"] == "high_value_support" else 0
        score += row["relevance_score"] / 100.0
        ranked.append(
            {
                "paper_id": row["paper_id"],
                "title": row["title"],
                "ultimate_rag_tier": row["ultimate_rag_tier"],
                "relevance_score": row["relevance_score"],
                "group_priority_score": round(score, 2),
                "strengths": {capability: row.get(capability, 0) for capability in weights},
            }
        )
    ranked.sort(key=lambda item: (-item["group_priority_score"], tier_rank(item["ultimate_rag_tier"]), -item["relevance_score"], item["paper_id"]))
    return ranked[:limit]


def feature_score(rows: list[dict], feature: dict) -> dict:
    supporting = []
    for row in rows:
        group_match = any(group in row["groups"] for group in feature["groups"])
        capability_score = sum(row.get(capability, 0) for capability in feature["capabilities"])
        if group_match and capability_score > 0:
            supporting.append(
                {
                    "paper_id": row["paper_id"],
                    "title": row["title"],
                    "ultimate_rag_tier": row["ultimate_rag_tier"],
                    "support_score": capability_score,
                }
            )
    supporting.sort(key=lambda item: (-item["support_score"], tier_rank(item["ultimate_rag_tier"]), item["paper_id"]))
    return {
        "paper_count": len(supporting),
        "top_supporting_papers": supporting[:8],
    }


def build_architecture_md(modules: list[dict], group_data: dict, rows: list[dict]) -> str:
    lines = [
        "# Ultimate RAG Architecture",
        "",
        "This architecture is synthesized from the grouped 80-paper ultimate-RAG corpus.",
        "",
    ]
    for module in modules:
        lines.append(f"## {module['name']}")
        lines.append("")
        lines.append(f"Goal: {module['goal']}")
        lines.append("")
        lines.append("Primary groups:")
        for group in module["groups"]:
            lines.append(f"- {group_data[group]['label']}")
        lines.append("")
        lines.append("Responsibilities:")
        for item in module["responsibilities"]:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("Outputs:")
        for item in module["outputs"]:
            lines.append(f"- {item}")
        lines.append("")
        module_papers = []
        for group in module["groups"]:
            module_papers.extend(top_papers_for_group(rows, group, limit=5))
        seen = set()
        unique = []
        for item in module_papers:
            if item["paper_id"] not in seen:
                seen.add(item["paper_id"])
                unique.append(item)
        unique = unique[:8]
        lines.append("Key papers:")
        for item in unique:
            lines.append(f"- `{item['paper_id']}` {item['title']} ({item['ultimate_rag_tier']})")
        lines.append("")
    return "\n".join(lines)


def build_priority_md(group_data: dict, priorities: dict) -> str:
    lines = ["# Ultimate RAG Group Priorities", ""]
    for group, items in priorities.items():
        lines.append(f"## {group_data[group]['label']}")
        lines.append("")
        for idx, item in enumerate(items, start=1):
            lines.append(
                f"{idx}. `{item['paper_id']}` {item['title']} - score {item['group_priority_score']} - {item['ultimate_rag_tier']}"
            )
        lines.append("")
    return "\n".join(lines)


def build_checklist_md(features: list[dict]) -> str:
    lines = ["# Ultimate RAG Feature Checklist", ""]
    for feature in features:
        lines.append(f"## {feature['name']}")
        lines.append("")
        lines.append(f"Priority: {feature['priority']}")
        lines.append("")
        lines.append(feature["description"])
        lines.append("")
        lines.append(f"Groups: {', '.join(feature['groups'])}")
        lines.append("")
        lines.append("Top supporting papers:")
        for item in feature["top_supporting_papers"]:
            lines.append(f"- `{item['paper_id']}` {item['title']} ({item['ultimate_rag_tier']}, support {item['support_score']})")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    grouped = load_json(GROUPED_JSON)
    matrix = load_json(MATRIX_JSON)
    rows = matrix["rows"]

    priorities = {
        group: top_papers_for_group(rows, group, limit=12)
        for group in GROUP_CAPABILITY_WEIGHTS
    }

    checklist_features = []
    for feature in FEATURES:
        scored = feature_score(rows, feature)
        checklist_features.append({**feature, **scored})

    architecture_md = build_architecture_md(MODULES, grouped["groups"], rows)
    priority_md = build_priority_md(grouped["groups"], priorities)
    checklist_md = build_checklist_md(checklist_features)

    ARCHITECTURE_MD.write_text(architecture_md, encoding="utf-8")
    PRIORITY_JSON.write_text(json.dumps({"source_file": str(GROUPED_JSON), "group_priorities": priorities}, indent=2, ensure_ascii=True), encoding="utf-8")
    PRIORITY_MD.write_text(priority_md, encoding="utf-8")
    CHECKLIST_JSON.write_text(json.dumps({"source_file": str(MATRIX_JSON), "features": checklist_features}, indent=2, ensure_ascii=True), encoding="utf-8")
    CHECKLIST_MD.write_text(checklist_md, encoding="utf-8")

    print(
        json.dumps(
            {
                "modules": len(MODULES),
                "group_priority_lists": len(priorities),
                "features": len(checklist_features),
            },
            indent=2,
        )
    )
    print(f"wrote {ARCHITECTURE_MD}")
    print(f"wrote {PRIORITY_JSON}")
    print(f"wrote {PRIORITY_MD}")
    print(f"wrote {CHECKLIST_JSON}")
    print(f"wrote {CHECKLIST_MD}")


if __name__ == "__main__":
    main()
