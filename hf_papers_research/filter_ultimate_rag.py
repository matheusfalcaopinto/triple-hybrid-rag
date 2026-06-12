from __future__ import annotations

import json
import re
from pathlib import Path


INPUT_JSON = Path("hf_papers_research/output/papers_index.json")
OUTPUT_JSON = Path("hf_papers_research/output/papers_index_ultimate_rag.json")
EXCLUDED_JSON = Path("hf_papers_research/output/papers_excluded_ultimate_rag.json")


KEEP_IDS = {
    "2603.03293",
    "2603.23849",
    "2604.06179",
    "2603.28773",
    "2604.11563",
    "2602.19961",
    "2602.12278",
    "2603.26668",
    "2604.04503",
    "2604.18478",
    "2604.03173",
    "2604.09666",
    "2604.17337",
    "2603.15280",
    "2604.07146",
    "2603.15421",
    "2604.04565",
    "2604.20487",
    "2603.27253",
    "2604.08046",
    "2604.13731",
    "2602.06034",
    "2603.09250",
    "2603.13017",
    "2603.28108",
    "2604.20860",
    "2602.17215",
    "2602.20926",
    "2512.07515",
    "2602.22769",
    "2603.00503",
    "2603.07670",
    "2603.14229",
    "2604.00901",
    "2603.01666",
    "2604.05952",
    "2604.07415",
    "2602.00296",
    "2602.12192",
    "2604.12185",
    "2602.05152",
    "2602.12957",
    "2603.22289",
    "2604.03675",
    "2604.20844",
    "2601.15678",
    "2604.17931",
    "2601.05488",
    "2602.16313",
    "2604.09508",
    "2602.05366",
    "2604.11407",
    "2604.17555",
    "2603.06660",
    "2604.05557",
    "2604.09494",
    "2604.10167",
    "2604.12967",
    "2603.07179",
    "2602.03304",
    "2603.01425",
    "2604.11193",
    "2604.18235",
    "2509.21336",
    "2508.15851",
    "2604.22239",
    "2309.06180",
}


FOCUS_PATTERNS = {
    "agentic_rag": r"\brag\b|retrieval augmented generation|agentic search|deep research|search agent",
    "graph_vector_hybrid": r"graphrag|knowledge graph|hypergraph|vector|multi-vector|nearest neighbor|dense retrieval|sparse retrieval|hybrid",
    "retrieval_routing": r"retriev\w*|retriever|rerank|routing|router|query routing|document ranking|search depth|retrieve-then-verify",
    "multimodal_document": r"multimodal|document|ocr|visual retrieval|visual document|multi-page|vqa",
    "reliability_robustness": r"hallucination|verify|calibrat|trustworthy|robust|benchmark|evaluation|poison|factual|confidence",
    "memory_personalization": r"memory|long-horizon|trajectory|context reuse|personaliz|nonparametric",
    "performance_scalability": r"efficient|scalable|latency|acceleration|adaptive|compression|reuse|cuckoo filter",
    "multilingual": r"multilingual|multi-language|cross-lingual",
}

AUTO_EXCLUDE_PATTERNS = re.compile(
    r"iot|intrusion|hospital|clinical|medical|fiscal|tax|legal|finance|financial|smart contract|earth intelligence|organic solar|laser powder|robotic|ultrasound|defect|security|penetration|fraud|travel itinerary|simulation|electromagnetic",
    re.I,
)


def focus_areas(text: str) -> list[str]:
    hits = []
    lowered = text.lower()
    for name, pattern in FOCUS_PATTERNS.items():
        if re.search(pattern, lowered):
            hits.append(name)
    return hits


def tier_for(focus: list[str]) -> str:
    core = {
        "agentic_rag",
        "graph_vector_hybrid",
        "retrieval_routing",
        "multimodal_document",
        "reliability_robustness",
    }
    core_hits = len([item for item in focus if item in core])
    if core_hits >= 4:
        return "core"
    if core_hits >= 2:
        return "high_value_support"
    return "adjacent_support"


def why_useful(focus: list[str]) -> str:
    reasons = {
        "agentic_rag": "useful for agentic orchestration and multi-step search/generation",
        "graph_vector_hybrid": "useful for graph-plus-vector retrieval design and hybrid evidence fusion",
        "retrieval_routing": "useful for retrievers, rerankers, routing, and retrieval policy design",
        "multimodal_document": "useful for multimodal/document ingestion and retrieval over complex inputs",
        "reliability_robustness": "useful for reliability, hallucination control, evaluation, and trustworthiness",
        "memory_personalization": "useful for long-horizon memory, personalization, and reusable context organization",
        "performance_scalability": "useful for performance, scaling, and efficiency tuning",
        "multilingual": "useful for multilingual coverage",
    }
    selected = [reasons[item] for item in focus if item in reasons]
    return "; ".join(selected[:4])


def auto_keep_manual_addition(paper: dict, focus: list[str]) -> bool:
    text = f"{paper['title']} {paper['abstract']}"
    if AUTO_EXCLUDE_PATTERNS.search(text):
        return False

    core = {
        "agentic_rag",
        "graph_vector_hybrid",
        "retrieval_routing",
        "multimodal_document",
        "reliability_robustness",
    }
    support = {
        "memory_personalization",
        "performance_scalability",
        "multilingual",
    }
    core_hits = len([item for item in focus if item in core])
    support_hits = len([item for item in focus if item in support])
    return core_hits >= 3 or (core_hits >= 2 and support_hits >= 1)


def exclusion_reason(paper: dict) -> str:
    text = f"{paper['title']} {paper['abstract']}".lower()
    domain_markers = [
        "medical",
        "clinical",
        "legal",
        "financial",
        "iot",
        "intrusion",
        "smart contract",
        "supply chain",
        "robotic",
        "security",
        "solar",
        "ultrasound",
        "code",
        "sql",
        "travel itinerary",
    ]
    for marker in domain_markers:
        if marker in text:
            return f"excluded as domain-specific ({marker}) rather than broadly reusable for a general-purpose RAG stack"
    return "excluded because it is less directly useful for a unified agentic graph/vector RAG architecture than the curated subset"


def main() -> None:
    payload = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    papers = payload["papers"]

    kept = []
    excluded = []
    for paper in papers:
        paper_focus = focus_areas(f"{paper['title']} {paper['abstract']}")
        if paper["paper_id"] in KEEP_IDS or (
            paper.get("collection_source") == "manual_addition"
            and auto_keep_manual_addition(paper, paper_focus)
        ):
            enriched = dict(paper)
            enriched["ultimate_rag_tier"] = tier_for(paper_focus)
            enriched["focus_areas"] = paper_focus
            enriched["why_useful"] = why_useful(paper_focus)
            kept.append(enriched)
        else:
            excluded.append(
                {
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "relevance_score": paper["relevance_score"],
                    "reason": exclusion_reason(paper),
                }
            )

    kept.sort(key=lambda item: ({"core": 0, "high_value_support": 1, "adjacent_support": 2}[item["ultimate_rag_tier"]], -item["relevance_score"], item["paper_id"]))
    excluded.sort(key=lambda item: (-item["relevance_score"], item["paper_id"]))

    out_payload = {
        "filtered_for": "Ultimate agentic graph-plus-vector hybrid RAG system emphasizing reliability, robustness, performance, flexibility, retrieval quality, multimodality, and multilinguality",
        "source_file": str(INPUT_JSON),
        "counts": {
            "original_records": len(papers),
            "kept_records": len(kept),
            "excluded_records": len(excluded),
            "core_records": sum(1 for paper in kept if paper["ultimate_rag_tier"] == "core"),
            "high_value_support_records": sum(1 for paper in kept if paper["ultimate_rag_tier"] == "high_value_support"),
            "adjacent_support_records": sum(1 for paper in kept if paper["ultimate_rag_tier"] == "adjacent_support"),
        },
        "papers": kept,
    }

    excluded_payload = {
        "source_file": str(INPUT_JSON),
        "counts": {
            "excluded_records": len(excluded),
        },
        "excluded_papers": excluded,
    }

    OUTPUT_JSON.write_text(json.dumps(out_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    EXCLUDED_JSON.write_text(json.dumps(excluded_payload, indent=2, ensure_ascii=True), encoding="utf-8")

    print(json.dumps(out_payload["counts"], indent=2))
    print(f"wrote {OUTPUT_JSON}")
    print(f"wrote {EXCLUDED_JSON}")


if __name__ == "__main__":
    main()
