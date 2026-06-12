from __future__ import annotations

import json
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import requests


ARXIV_API = "https://export.arxiv.org/api/query"
OPENALEX_WORKS = "https://api.openalex.org/works"
HF_BASE = "https://huggingface.co/papers"

MONTH_RANGES = [
    ("2026-04", "202604010000", "202604302359"),
    ("2026-03", "202603010000", "202603312359"),
    ("2026-02", "202602010000", "202602282359"),
    ("2026-01", "202601010000", "202601312359"),
    ("2025-12", "202512010000", "202512312359"),
    ("2025-11", "202511010000", "202511302359"),
]

SEARCH_QUERIES = [
    ("memory_retrieval", "RAG retrieval augmented generation retrieval memory agent memory deep research"),
    ("document_ingest", "document parsing document understanding document processing document ingestion OCR"),
]

USER_KEYWORDS = ["RAG", "Retrieval", "Memory", "Document ingest"]

POSITIVE_PATTERNS = {
    r"\brag\b": 8,
    r"retrieval augmented generation": 8,
    r"retriev\w*": 5,
    r"rerank\w*": 4,
    r"memory": 4,
    r"agentic memory": 5,
    r"episodic memory": 4,
    r"long[- ]term memory": 4,
    r"document (ingestion|ingest|parsing|understanding|processing|analysis)": 8,
    r"ocr": 4,
    r"deep research": 6,
    r"search": 3,
    r"knowledge": 2,
    r"vector": 2,
    r"embedding": 2,
    r"query": 2,
    r"planner": 2,
    r"tool": 2,
    r"llm": 3,
    r"language model": 3,
    r"agent": 3,
    r"multimodal": 2,
}

PATTERN_LABELS = {
    r"\brag\b": "RAG",
    r"retrieval augmented generation": "retrieval augmented generation",
    r"retriev\w*": "retrieval",
    r"rerank\w*": "reranking",
    r"memory": "memory",
    r"agentic memory": "agentic memory",
    r"episodic memory": "episodic memory",
    r"long[- ]term memory": "long-term memory",
    r"document (ingestion|ingest|parsing|understanding|processing|analysis)": "document ingest",
    r"ocr": "ocr",
    r"deep research": "deep research",
    r"search": "search",
    r"knowledge": "knowledge",
    r"vector": "vector",
    r"embedding": "embedding",
    r"query": "query",
    r"planner": "planner",
    r"tool": "tool",
    r"llm": "llm",
    r"language model": "language model",
    r"agent": "agent",
    r"multimodal": "multimodal",
}

AI_CONTEXT_PATTERNS = [
    r"llm",
    r"language model",
    r"agent",
    r"retriev",
    r"document",
    r"search",
    r"knowledge",
    r"multimodal",
    r"question answering",
    r"ocr",
    r"benchmark",
    r"dataset",
    r"reasoning",
]

NEGATIVE_PATTERNS = {
    r"dram|sram|gpu memory|memory bandwidth|cache": -8,
    r"graph memory|space complexity|runtime|algorithmic graph": -6,
    r"quantum memory|neuromorphic memory": -5,
    r"semiconductor|circuit|fpga|eeprom": -7,
}

ALLOWED_CATEGORIES = {
    "Artificial Intelligence",
    "Language and Linguistics",
    "Computer Vision and Pattern Recognition",
    "Information Systems",
    "Human-Computer Interaction",
    "Control and Systems Engineering",
    "Signal Processing",
    "Software",
}

REQUEST_GAP_SECONDS = 0.6
TIMEOUT = 60
MAX_RESULTS_PER_QUERY = 200
MAX_RETRIES = 5
REFERENCE_LIMIT_PER_SEED = 8


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    published: str
    updated: str
    authors: list[str]
    categories: list[str]
    month_bucket: str
    source_queries: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    relevance_score: int = 0
    ai_context_hits: list[str] = field(default_factory=list)
    huggingface_url: str | None = None
    arxiv_abs_url: str | None = None
    pdf_url: str | None = None
    openalex_id: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    topics: list[str] = field(default_factory=list)
    openalex_keywords: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    about: str | None = None
    key_features: list[str] = field(default_factory=list)
    reference_ids: list[str] = field(default_factory=list)
    reference_source_ids: list[str] = field(default_factory=list)
    is_reference: bool = False
    local_pdf: str | None = None
    download_status: str | None = None


class Client:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "OpenWork-HFPaperCollector/1.0 "
                    "(mailto:noreply@example.com)"
                )
            }
        )

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return self.get(url, params=params).json()

    def get_text(self, url: str, params: dict[str, Any] | None = None) -> str:
        return self.get(url, params=params).text

    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            time.sleep(REQUEST_GAP_SECONDS + random.uniform(0, 0.2))
            try:
                response = self.session.get(url, params=params, timeout=TIMEOUT)
                if response.status_code in {429, 500, 502, 503, 504}:
                    last_error = requests.HTTPError(
                        f"{response.status_code} for {response.url}", response=response
                    )
                    time.sleep(min(12, attempt * 2))
                    continue
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(12, attempt * 2))
        if last_error:
            raise last_error
        raise RuntimeError(f"Request failed for {url}")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text: str) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "paper"


def paper_month_bucket(published: str) -> str:
    return published[:7]


def seed_paper_from_openalex(item: dict[str, Any], source_query: str) -> Paper | None:
    landing_page = (
        (item.get("best_oa_location") or {}).get("landing_page_url")
        or (item.get("primary_location") or {}).get("landing_page_url")
        or ""
    )
    arxiv_match = re.search(r"arxiv\.org/abs/([^/?#]+)", landing_page)
    if not arxiv_match:
        return None
    paper_id = arxiv_match.group(1).split("v", 1)[0]
    abstract = rebuild_openalex_abstract(item.get("abstract_inverted_index") or {})
    pdf_url = (
        (item.get("best_oa_location") or {}).get("pdf_url")
        or item.get("open_access", {}).get("oa_url")
        or f"https://arxiv.org/pdf/{paper_id}.pdf"
    )
    concepts = [concept.get("display_name") for concept in item.get("concepts", []) if concept.get("display_name")]
    topics = [topic.get("display_name") for topic in item.get("topics", []) if topic.get("display_name")]
    keywords = [kw.get("display_name") for kw in item.get("keywords", []) if kw.get("display_name")]
    categories = [
        topic.get("subfield", {}).get("display_name", "")
        for topic in item.get("topics", [])
        if topic.get("subfield", {}).get("display_name")
    ]
    return Paper(
        paper_id=paper_id,
        title=item.get("display_name") or item.get("title") or paper_id,
        abstract=normalize_space(abstract),
        published=(item.get("publication_date") or "") + "T00:00:00Z",
        updated=(item.get("updated_date") or "") + "Z",
        authors=[
            auth.get("author", {}).get("display_name", "")
            for auth in item.get("authorships", [])
            if auth.get("author", {}).get("display_name")
        ],
        categories=categories,
        month_bucket=(item.get("publication_date") or "")[:7],
        source_queries=[source_query],
        matched_keywords=[],
        relevance_score=0,
        ai_context_hits=[],
        huggingface_url=f"{HF_BASE}/{paper_id}",
        arxiv_abs_url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=pdf_url,
        openalex_id=item.get("id"),
        doi=item.get("doi"),
        publication_year=item.get("publication_year"),
        topics=topics[:5],
        openalex_keywords=keywords[:8],
        concepts=concepts[:8],
        reference_ids=[ref.rsplit('/', 1)[-1] for ref in item.get("referenced_works", [])[:REFERENCE_LIMIT_PER_SEED]],
    )


def score_paper(paper: Paper) -> tuple[int, list[str], list[str]]:
    text = normalize_space(f"{paper.title} {paper.abstract}").lower()
    score = 0
    matched: list[str] = []
    for pattern, value in POSITIVE_PATTERNS.items():
        if re.search(pattern, text):
            score += value
            matched.append(PATTERN_LABELS[pattern])
    for pattern, value in NEGATIVE_PATTERNS.items():
        if re.search(pattern, text):
            score += value
    context_hits = [pattern for pattern in AI_CONTEXT_PATTERNS if re.search(pattern, text)]
    if context_hits:
        score += min(8, len(context_hits) * 2)
    if set(paper.categories) & ALLOWED_CATEGORIES:
        score += 3
    elif any("computer" in c.lower() or "language" in c.lower() or "artificial" in c.lower() for c in paper.categories):
        score += 2
    if re.search(r"\brag\b", text):
        matched.append("RAG")
    if re.search(r"retriev\w*", text):
        matched.append("Retrieval")
    if re.search(r"memory", text):
        matched.append("Memory")
    if re.search(r"document (ingestion|ingest|parsing|understanding|processing|analysis)", text):
        matched.append("Document ingest")
    return score, dedupe(matched), dedupe(context_hits)


def is_relevant(paper: Paper) -> bool:
    score, matched, context_hits = score_paper(paper)
    paper.relevance_score = score
    paper.matched_keywords = matched
    paper.ai_context_hits = context_hits
    if score < 10:
        return False
    if matched:
        return True
    return bool(context_hits and (set(paper.categories) & ALLOWED_CATEGORIES))


def build_about(paper: Paper) -> str:
    if paper.abstract:
        return " ".join(split_sentences(paper.abstract)[:2])
    return paper.title


def build_features(paper: Paper) -> list[str]:
    features: list[str] = []
    for sentence in split_sentences(paper.abstract):
        lowered = sentence.lower()
        if any(
            token in lowered
            for token in [
                "propose",
                "introduce",
                "framework",
                "model",
                "benchmark",
                "dataset",
                "retrieve",
                "memory",
                "document",
                "ocr",
                "outperform",
                "improv",
            ]
        ):
            features.append(sentence)
        if len(features) >= 5:
            break
    if not features:
        features = split_sentences(paper.abstract)[:3]
    return dedupe(features)


def search_openalex(client: Client, output_dir: Path) -> dict[str, Paper]:
    papers: dict[str, Paper] = {}
    raw_dir = output_dir / "raw_openalex_search"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for month, date_start, date_end in MONTH_RANGES:
        start_date = f"{month}-01"
        if month.endswith("-02"):
            end_date = f"{month}-28"
        elif month.endswith(("-04", "-06", "-09", "-11")):
            end_date = f"{month}-30"
        else:
            end_date = f"{month}-31"
        for query_name, query_text in SEARCH_QUERIES:
            raw_name = slugify(f"{month}-{query_name}") + ".json"
            raw_path = raw_dir / raw_name
            if raw_path.exists():
                data = json.loads(raw_path.read_text(encoding="utf-8"))
            else:
                params = {
                    "search": query_text,
                    "filter": (
                        f"from_publication_date:{start_date},"
                        f"to_publication_date:{end_date},"
                        "primary_location.source.id:https://openalex.org/S4306400194"
                    ),
                    "per-page": MAX_RESULTS_PER_QUERY,
                    "sort": "publication_date:desc",
                }
                data = client.get_json(OPENALEX_WORKS, params=params)
                raw_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            for item in data.get("results", []):
                paper = seed_paper_from_openalex(item, query_name)
                if not paper:
                    continue
                if paper.month_bucket not in {m for m, _, _ in MONTH_RANGES}:
                    continue
                if paper.paper_id in papers:
                    papers[paper.paper_id].source_queries = dedupe(
                        papers[paper.paper_id].source_queries + [query_name]
                    )
                    continue
                papers[paper.paper_id] = paper
    return papers


def enrich_with_openalex(client: Client, paper: Paper, raw_dir: Path) -> None:
    if not paper.arxiv_abs_url:
        return
    params = {
        "filter": f"locations.landing_page_url:{paper.arxiv_abs_url}",
        "per-page": 1,
    }
    data = client.get_json(OPENALEX_WORKS, params=params)
    (raw_dir / f"openalex-{paper.paper_id}.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    results = data.get("results", [])
    if not results:
        return
    item = results[0]
    paper.openalex_id = item.get("id")
    paper.doi = item.get("doi")
    paper.publication_year = item.get("publication_year")
    paper.topics = [topic.get("display_name") for topic in item.get("topics", []) if topic.get("display_name")][:5]
    paper.openalex_keywords = [kw.get("display_name") for kw in item.get("keywords", []) if kw.get("display_name")][:8]
    paper.concepts = [concept.get("display_name") for concept in item.get("concepts", []) if concept.get("display_name")][:8]
    paper.reference_ids = []
    for ref in item.get("referenced_works", [])[:REFERENCE_LIMIT_PER_SEED]:
        ref_id = ref.rsplit("/", 1)[-1]
        if ref_id:
            paper.reference_ids.append(ref_id)
    best_oa = item.get("best_oa_location") or {}
    paper.pdf_url = (
        best_oa.get("pdf_url")
        or item.get("open_access", {}).get("oa_url")
        or paper.pdf_url
    )


def fetch_openalex_work(client: Client, openalex_id: str, raw_dir: Path) -> dict[str, Any] | None:
    url = f"{OPENALEX_WORKS}/{openalex_id}"
    try:
        data = client.get_json(url)
    except requests.RequestException:
        return None
    (raw_dir / f"ref-{openalex_id}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def paper_from_openalex(item: dict[str, Any], source_seed: str) -> Paper | None:
    landing_page = (
        (item.get("best_oa_location") or {}).get("landing_page_url")
        or (item.get("primary_location") or {}).get("landing_page_url")
        or ""
    )
    paper_id = None
    arxiv_match = re.search(r"arxiv\.org/abs/([^/?#]+)", landing_page)
    if arxiv_match:
        paper_id = arxiv_match.group(1).split("v", 1)[0]
    if not paper_id:
        doi = item.get("doi")
        if doi:
            paper_id = slugify(doi)
    if not paper_id:
        return None
    abstract = rebuild_openalex_abstract(item.get("abstract_inverted_index") or {})
    pdf_url = (
        (item.get("best_oa_location") or {}).get("pdf_url")
        or item.get("open_access", {}).get("oa_url")
        or (item.get("primary_location") or {}).get("pdf_url")
    )
    paper = Paper(
        paper_id=paper_id,
        title=item.get("display_name") or item.get("title") or paper_id,
        abstract=normalize_space(abstract),
        published=(item.get("publication_date") or "") + "T00:00:00Z",
        updated=(item.get("updated_date") or "") + "Z",
        authors=[a.get("author", {}).get("display_name", "") for a in item.get("authorships", []) if a.get("author", {}).get("display_name")],
        categories=[],
        month_bucket=(item.get("publication_date") or "")[:7],
        source_queries=[],
        huggingface_url=f"{HF_BASE}/{paper_id}" if re.match(r"^\d{4}\.\d{5}$", paper_id) else None,
        arxiv_abs_url=landing_page if "arxiv.org/abs/" in landing_page else None,
        pdf_url=pdf_url,
        openalex_id=item.get("id"),
        doi=item.get("doi"),
        publication_year=item.get("publication_year"),
        topics=[topic.get("display_name") for topic in item.get("topics", []) if topic.get("display_name")][:5],
        openalex_keywords=[kw.get("display_name") for kw in item.get("keywords", []) if kw.get("display_name")][:8],
        concepts=[concept.get("display_name") for concept in item.get("concepts", []) if concept.get("display_name")][:8],
        reference_source_ids=[source_seed],
        is_reference=True,
    )
    paper.reference_ids = [ref.rsplit("/", 1)[-1] for ref in item.get("referenced_works", [])[:REFERENCE_LIMIT_PER_SEED]]
    paper.about = build_about(paper)
    paper.key_features = build_features(paper)
    score, matched, context_hits = score_paper(paper)
    paper.relevance_score = score
    paper.matched_keywords = matched
    paper.ai_context_hits = context_hits
    return paper


def rebuild_openalex_abstract(inverted_index: dict[str, list[int]]) -> str:
    if not inverted_index:
        return ""
    size = 1 + max(position for positions in inverted_index.values() for position in positions)
    words = [""] * size
    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word
    return " ".join(words)


def collect_references(client: Client, seeds: dict[str, Paper], output_dir: Path) -> dict[str, Paper]:
    raw_dir = output_dir / "raw_openalex_refs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    references: dict[str, Paper] = {}
    for seed in seeds.values():
        if not seed.openalex_id or not seed.reference_ids:
            continue
        for ref_openalex_suffix in seed.reference_ids[:REFERENCE_LIMIT_PER_SEED]:
            item = fetch_openalex_work(client, ref_openalex_suffix, raw_dir)
            if not item:
                continue
            ref_paper = paper_from_openalex(item, seed.paper_id)
            if not ref_paper:
                continue
            if ref_paper.paper_id in seeds:
                seeds[ref_paper.paper_id].reference_source_ids = dedupe(
                    seeds[ref_paper.paper_id].reference_source_ids + [seed.paper_id]
                )
                continue
            if ref_paper.relevance_score < 10:
                continue
            if ref_paper.paper_id in references:
                references[ref_paper.paper_id].reference_source_ids = dedupe(
                    references[ref_paper.paper_id].reference_source_ids + [seed.paper_id]
                )
                continue
            references[ref_paper.paper_id] = ref_paper
    return references


def download_pdf(client: Client, paper: Paper, pdf_dir: Path) -> None:
    if not paper.pdf_url:
        paper.download_status = "missing_pdf_url"
        return
    filename = slugify(f"{paper.paper_id}-{paper.title}")[:160] + ".pdf"
    path = pdf_dir / filename
    if path.exists() and path.stat().st_size > 0:
        paper.local_pdf = str(path)
        paper.download_status = "exists"
        return
    try:
        response = client.get(paper.pdf_url)
    except requests.RequestException:
        paper.download_status = "download_failed"
        return
    content_type = response.headers.get("content-type", "")
    if "pdf" not in content_type and not response.content.startswith(b"%PDF"):
        paper.download_status = "not_pdf"
        return
    path.write_bytes(response.content)
    paper.local_pdf = str(path)
    paper.download_status = "downloaded"


def serialize(papers: dict[str, Paper]) -> list[dict[str, Any]]:
    ordered = sorted(
        papers.values(),
        key=lambda paper: (
            1 if paper.is_reference else 0,
            -paper.relevance_score,
            paper.month_bucket,
            paper.paper_id,
        ),
    )
    return [asdict(paper) for paper in ordered]


def main() -> int:
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("hf_papers_research/output")
    base_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = base_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    client = Client()

    all_candidates = search_openalex(client, base_dir)
    seed_papers = {paper_id: paper for paper_id, paper in all_candidates.items() if is_relevant(paper)}
    for paper in seed_papers.values():
        paper.about = build_about(paper)
        paper.key_features = build_features(paper)

    reference_papers = collect_references(client, seed_papers, base_dir)
    all_target_papers = {**seed_papers, **reference_papers}

    for paper in all_target_papers.values():
        download_pdf(client, paper, pdf_dir)

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "discovery_method": {
            "primary": "Fallback discovery via OpenAlex search over arXiv-indexed papers across 2025-11 to 2026-04 because Hugging Face month pages returned 429 rate limits",
            "months_scanned": [month for month, _, _ in MONTH_RANGES],
            "search_terms": [name for name, _ in SEARCH_QUERIES],
            "user_keywords": USER_KEYWORDS,
            "reference_strategy": "OpenAlex referenced works filtered for topic relevance and downloadable open-access PDFs",
        },
        "counts": {
            "candidate_papers_found": len(all_candidates),
            "seed_papers_selected": len(seed_papers),
            "reference_papers_selected": len(reference_papers),
            "total_records": len(all_target_papers),
            "successful_pdf_downloads": sum(1 for paper in all_target_papers.values() if paper.download_status in {"downloaded", "exists"}),
        },
        "papers": serialize(all_target_papers),
    }

    output_json = base_dir / "papers_index.json"
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(payload["counts"], indent=2))
    print(f"wrote {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
