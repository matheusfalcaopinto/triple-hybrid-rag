from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import scrape_hf_papers as base


MASTER_JSON = Path("hf_papers_research/output/papers_index.json")
PDF_DIR = Path("hf_papers_research/output/pdfs")
URL_RE = re.compile(r"(\d{4}\.\d{5})")


def parse_ids(items: list[str]) -> list[str]:
    ids: list[str] = []
    for item in items:
        match = URL_RE.search(item)
        if match:
            ids.append(match.group(1))
    return base.dedupe(ids)


def parse_arxiv_feed(xml_text: str) -> list[dict]:
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(xml_text)
    rows: list[dict] = []
    for entry in root.findall("atom:entry", ns):
        entry_id = entry.findtext("atom:id", default="", namespaces=ns)
        paper_id = entry_id.rsplit("/", 1)[-1].split("v", 1)[0]
        title = base.normalize_space(entry.findtext("atom:title", default="", namespaces=ns))
        abstract = base.normalize_space(entry.findtext("atom:summary", default="", namespaces=ns))
        published = entry.findtext("atom:published", default="", namespaces=ns)
        updated = entry.findtext("atom:updated", default="", namespaces=ns)
        authors = [
            base.normalize_space(author.findtext("atom:name", default="", namespaces=ns))
            for author in entry.findall("atom:author", ns)
        ]
        categories = [cat.get("term", "") for cat in entry.findall("atom:category", ns)]
        pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
        rows.append(
            {
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract,
                "published": published,
                "updated": updated,
                "authors": [author for author in authors if author],
                "categories": [category for category in categories if category],
                "pdf_url": pdf_url,
            }
        )
    return rows


def build_record(row: dict) -> dict:
    paper = base.Paper(
        paper_id=row["paper_id"],
        title=row["title"],
        abstract=row["abstract"],
        published=row["published"],
        updated=row["updated"],
        authors=row["authors"],
        categories=row["categories"],
        month_bucket=base.paper_month_bucket(row["published"]),
        source_queries=["manual_addition"],
        huggingface_url=f"{base.HF_BASE}/{row['paper_id']}",
        arxiv_abs_url=f"https://arxiv.org/abs/{row['paper_id']}",
        pdf_url=row["pdf_url"],
    )
    score, matched, context_hits = base.score_paper(paper)
    paper.relevance_score = score
    paper.matched_keywords = matched
    paper.ai_context_hits = context_hits
    paper.about = base.build_about(paper)
    paper.key_features = base.build_features(paper)
    return base.asdict(paper) | {"collection_source": "manual_addition"}


def enrich_with_openalex(client: base.Client, record: dict) -> None:
    params = {
        "filter": f"locations.landing_page_url:https://arxiv.org/abs/{record['paper_id']}",
        "per-page": 1,
    }
    try:
        data = client.get_json(base.OPENALEX_WORKS, params=params)
    except Exception:
        return
    results = data.get("results", [])
    if not results:
        return
    item = results[0]
    record["openalex_id"] = item.get("id")
    record["doi"] = item.get("doi")
    record["publication_year"] = item.get("publication_year")
    record["topics"] = [topic.get("display_name") for topic in item.get("topics", []) if topic.get("display_name")][:5]
    record["openalex_keywords"] = [kw.get("display_name") for kw in item.get("keywords", []) if kw.get("display_name")][:8]
    record["concepts"] = [concept.get("display_name") for concept in item.get("concepts", []) if concept.get("display_name")][:8]
    record["reference_ids"] = [ref.rsplit("/", 1)[-1] for ref in item.get("referenced_works", [])[: base.REFERENCE_LIMIT_PER_SEED]]


def main(argv: list[str]) -> int:
    ids = parse_ids(argv)
    if not ids:
        raise SystemExit("Provide at least one arXiv URL or ID")

    payload = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    existing_by_id = {paper["paper_id"]: paper for paper in payload["papers"]}

    duplicate_ids = [paper_id for paper_id in ids if paper_id in existing_by_id]
    new_ids = [paper_id for paper_id in ids if paper_id not in existing_by_id]

    client = base.Client()
    added_ids: list[str] = []
    unresolved_ids: list[str] = []
    if new_ids:
        xml_text = client.get_text(base.ARXIV_API, params={"id_list": ",".join(new_ids)})
        rows = parse_arxiv_feed(xml_text)
        parsed_ids = {row["paper_id"] for row in rows}
        missing = [paper_id for paper_id in new_ids if paper_id not in parsed_ids]
        for row in rows:
            record = build_record(row)
            enrich_with_openalex(client, record)
            existing_by_id[record["paper_id"]] = record
            added_ids.append(record["paper_id"])
        if missing:
            unresolved_ids.extend(missing)

    for paper_id in ids:
        record = existing_by_id.get(paper_id)
        if record:
            paper = base.Paper(
                paper_id=record["paper_id"],
                title=record["title"],
                abstract=record.get("abstract") or "",
                published=record.get("published") or "",
                updated=record.get("updated") or "",
                authors=record.get("authors") or [],
                categories=record.get("categories") or [],
                month_bucket=record.get("month_bucket") or "",
                source_queries=record.get("source_queries") or [],
                matched_keywords=record.get("matched_keywords") or [],
                relevance_score=record.get("relevance_score") or 0,
                ai_context_hits=record.get("ai_context_hits") or [],
                huggingface_url=record.get("huggingface_url"),
                arxiv_abs_url=record.get("arxiv_abs_url"),
                pdf_url=record.get("pdf_url"),
                openalex_id=record.get("openalex_id"),
                doi=record.get("doi"),
                publication_year=record.get("publication_year"),
                topics=record.get("topics") or [],
                openalex_keywords=record.get("openalex_keywords") or [],
                concepts=record.get("concepts") or [],
                about=record.get("about"),
                key_features=record.get("key_features") or [],
                reference_ids=record.get("reference_ids") or [],
                reference_source_ids=record.get("reference_source_ids") or [],
                is_reference=record.get("is_reference") or False,
                local_pdf=record.get("local_pdf"),
                download_status=record.get("download_status"),
            )
            base.download_pdf(client, paper, PDF_DIR)
            record["local_pdf"] = paper.local_pdf
            record["download_status"] = paper.download_status

    papers = sorted(existing_by_id.values(), key=lambda paper: (-paper.get("relevance_score", 0), paper["paper_id"]))
    payload["papers"] = papers
    payload["generated_at_utc"] = base.time.strftime("%Y-%m-%dT%H:%M:%SZ", base.time.gmtime())
    payload.setdefault("manual_additions", {})
    payload["manual_additions"].update(
        {
            "last_ingested_ids": ids,
            "new_ids_added": added_ids,
            "duplicate_ids_skipped": duplicate_ids,
            "unresolved_ids": unresolved_ids,
        }
    )
    payload["counts"]["total_records"] = len(papers)
    payload["counts"]["successful_pdf_downloads"] = sum(
        1 for paper in papers if paper.get("download_status") in {"downloaded", "exists"}
    )
    MASTER_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")

    print(
        json.dumps(
            {
                "requested_ids": ids,
                "new_ids_added": added_ids,
                "duplicate_ids_skipped": duplicate_ids,
                "unresolved_ids": unresolved_ids,
                "total_records": payload["counts"]["total_records"],
                "successful_pdf_downloads": payload["counts"]["successful_pdf_downloads"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
