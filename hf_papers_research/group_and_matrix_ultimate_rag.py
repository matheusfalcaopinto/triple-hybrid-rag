from __future__ import annotations

import csv
import json
import re
from pathlib import Path


INPUT_JSON = Path("hf_papers_research/output/papers_index_ultimate_rag.json")
GROUPED_JSON = Path("hf_papers_research/output/papers_grouped_ultimate_rag.json")
MATRIX_JSON = Path("hf_papers_research/output/papers_capability_matrix_ultimate_rag.json")
MATRIX_CSV = Path("hf_papers_research/output/papers_capability_matrix_ultimate_rag.csv")


GROUPS = {
    "ingestion_parsing": {
        "label": "Ingestion And Parsing",
        "description": "Document ingestion, parsing, chunking, OCR, and multimodal preprocessing.",
        "patterns": [
            r"document",
            r"parsing",
            r"ocr",
            r"visual document",
            r"multi-page",
            r"chunking",
            r"doc-",
            r"doc[a-z]",
        ],
    },
    "retrieval_routing": {
        "label": "Retrieval And Routing",
        "description": "Retriever design, reranking, query planning, routing, and search policies.",
        "patterns": [
            r"retriev",
            r"retriever",
            r"rerank",
            r"routing",
            r"router",
            r"search",
            r"query",
            r"ranking",
        ],
    },
    "graph_hybrid_indexing": {
        "label": "Graph And Hybrid Indexing",
        "description": "Knowledge graphs, graph RAG, vector/graph fusion, hybrid indexes, ANN structures.",
        "patterns": [
            r"graphrag",
            r"knowledge graph",
            r"hypergraph",
            r"graph retrieval",
            r"vector",
            r"multi-vector",
            r"nearest neighbor",
            r"hybrid",
            r"graph-of-worlds",
        ],
    },
    "agent_orchestration": {
        "label": "Agent Orchestration",
        "description": "Agentic workflows, planner-executor patterns, multi-agent RAG, tool orchestration.",
        "patterns": [
            r"agentic",
            r"agent",
            r"planner",
            r"sub-agent",
            r"orchestration",
            r"tool",
            r"deep research",
        ],
    },
    "memory_personalization": {
        "label": "Memory And Personalization",
        "description": "Long-horizon memory, personalization, experience stores, context reuse and compression.",
        "patterns": [
            r"memory",
            r"long-horizon",
            r"personaliz",
            r"context reuse",
            r"trajectory",
            r"nonparametric",
            r"compression",
        ],
    },
    "multimodal_multilingual": {
        "label": "Multimodal And Multilingual",
        "description": "Cross-modal retrieval, visual QA, document vision, and multilingual coverage.",
        "patterns": [
            r"multimodal",
            r"visual",
            r"vqa",
            r"cross-modal",
            r"multilingual",
            r"multi-language",
            r"cross-lingual",
        ],
    },
    "reliability_evaluation": {
        "label": "Reliability And Evaluation",
        "description": "Hallucination mitigation, verification, calibration, trustworthiness, and benchmarks.",
        "patterns": [
            r"hallucination",
            r"verify",
            r"calibrat",
            r"trust",
            r"robust",
            r"benchmark",
            r"evaluation",
            r"poison",
            r"factual",
        ],
    },
    "performance_serving": {
        "label": "Performance And Serving",
        "description": "Efficiency, scalability, latency, serving, acceleration, and systems optimization.",
        "patterns": [
            r"efficient",
            r"scalable",
            r"latency",
            r"acceleration",
            r"serving",
            r"speed",
            r"fast",
            r"adaptive",
            r"pagedattention",
        ],
    },
}


GROUP_ORDER = list(GROUPS)
MUST_HAVE_GROUPS = {
    "2604.22239": ["ingestion_parsing", "multimodal_multilingual", "reliability_evaluation"],
    "2309.06180": ["performance_serving"],
    "2407.07061": ["agent_orchestration", "performance_serving"],
    "2509.21336": ["graph_hybrid_indexing", "retrieval_routing"],
    "2509.21237": ["graph_hybrid_indexing", "retrieval_routing"],
    "2510.10114": ["graph_hybrid_indexing", "retrieval_routing"],
    "2510.12323": ["ingestion_parsing", "retrieval_routing", "graph_hybrid_indexing", "multimodal_multilingual"],
    "2603.08329": ["agent_orchestration", "retrieval_routing"],
    "2604.05952": ["reliability_evaluation"],
    "2604.11193": ["graph_hybrid_indexing", "reliability_evaluation"],
}


CAPABILITIES = {
    "agentic_workflows": [r"agentic", r"planner", r"sub-agent", r"orchestration", r"deep research"],
    "query_planning": [r"query", r"search depth", r"planner", r"retrieve-then-verify"],
    "dense_sparse_retrieval": [r"dense retrieval", r"sparse retrieval", r"retriever", r"retrieval"],
    "reranking_routing": [r"rerank", r"router", r"routing", r"ranking"],
    "graph_rag": [r"graphrag", r"knowledge graph", r"hypergraph", r"graph retrieval"],
    "vector_indexing": [r"vector", r"multi-vector", r"nearest neighbor", r"pagedattention"],
    "hybrid_search": [r"hybrid", r"heterogeneous data stores", r"graph-of-worlds"],
    "multimodal_retrieval": [r"multimodal", r"visual", r"cross-modal", r"vqa"],
    "document_intelligence": [r"document", r"ocr", r"parsing", r"chunking", r"multi-page"],
    "multilingual_support": [r"multilingual", r"multi-language", r"cross-lingual"],
    "memory_systems": [r"memory", r"long-horizon", r"context reuse", r"trajectory"],
    "personalization": [r"personaliz", r"user profile"],
    "hallucination_control": [r"hallucination", r"factual", r"poison"],
    "verification_calibration": [r"verify", r"calibrat", r"confidence", r"trustworthy"],
    "benchmarking_eval": [r"benchmark", r"evaluation", r"bench"],
    "performance_scaling": [r"efficient", r"scalable", r"latency", r"fast", r"acceleration", r"serving", r"adaptive"],
}


def text_for(paper: dict) -> str:
    return " ".join(
        [
            paper.get("title", ""),
            paper.get("abstract", ""),
            " ".join(paper.get("focus_areas", [])),
            paper.get("why_useful", ""),
        ]
    ).lower()


def assign_groups(paper: dict) -> list[str]:
    text = text_for(paper)
    groups: list[str] = []
    for key, meta in GROUPS.items():
        if any(re.search(pattern, text) for pattern in meta["patterns"]):
            groups.append(key)
    groups.extend(MUST_HAVE_GROUPS.get(paper["paper_id"], []))
    groups = sorted(set(groups), key=GROUP_ORDER.index)
    if not groups:
        groups = ["retrieval_routing"]
    return groups


def capability_value(paper: dict, patterns: list[str]) -> int:
    text = text_for(paper)
    hits = sum(1 for pattern in patterns if re.search(pattern, text))
    if hits >= 3:
        return 3
    if hits == 2:
        return 2
    if hits == 1:
        return 1
    return 0


def main() -> None:
    payload = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    papers = payload["papers"]

    grouped_papers = []
    groups_index: dict[str, dict] = {
        key: {
            "label": meta["label"],
            "description": meta["description"],
            "papers": [],
        }
        for key, meta in GROUPS.items()
    }

    matrix_rows = []
    for paper in papers:
        groups = assign_groups(paper)
        enriched = dict(paper)
        enriched["architecture_groups"] = groups
        grouped_papers.append(enriched)
        for group in groups:
            groups_index[group]["papers"].append(
                {
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "ultimate_rag_tier": paper["ultimate_rag_tier"],
                    "relevance_score": paper["relevance_score"],
                }
            )

        row = {
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "ultimate_rag_tier": paper["ultimate_rag_tier"],
            "relevance_score": paper["relevance_score"],
            "groups": groups,
        }
        for capability, patterns in CAPABILITIES.items():
            row[capability] = capability_value(paper, patterns)
        matrix_rows.append(row)

    for group in groups_index.values():
        group["papers"].sort(key=lambda item: ({"core": 0, "high_value_support": 1, "adjacent_support": 2}[item["ultimate_rag_tier"]], -item["relevance_score"], item["paper_id"]))
        group["count"] = len(group["papers"])

    grouped_payload = {
        "source_file": str(INPUT_JSON),
        "counts": {
            "papers": len(grouped_papers),
            "groups": len(groups_index),
        },
        "groups": groups_index,
        "papers": grouped_papers,
    }

    matrix_payload = {
        "source_file": str(INPUT_JSON),
        "capability_scale": {
            "0": "not a meaningful focus",
            "1": "mentioned or lightly relevant",
            "2": "clear secondary contribution",
            "3": "strong primary contribution",
        },
        "rows": matrix_rows,
    }

    GROUPED_JSON.write_text(json.dumps(grouped_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    MATRIX_JSON.write_text(json.dumps(matrix_payload, indent=2, ensure_ascii=True), encoding="utf-8")

    fieldnames = ["paper_id", "title", "ultimate_rag_tier", "relevance_score", "groups", *CAPABILITIES.keys()]
    with MATRIX_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in matrix_rows:
            csv_row = dict(row)
            csv_row["groups"] = ", ".join(row["groups"])
            writer.writerow(csv_row)

    print(
        json.dumps(
            {
                "papers": len(grouped_papers),
                "groups": {key: value["count"] for key, value in groups_index.items()},
                "matrix_rows": len(matrix_rows),
            },
            indent=2,
        )
    )
    print(f"wrote {GROUPED_JSON}")
    print(f"wrote {MATRIX_JSON}")
    print(f"wrote {MATRIX_CSV}")


if __name__ == "__main__":
    main()
