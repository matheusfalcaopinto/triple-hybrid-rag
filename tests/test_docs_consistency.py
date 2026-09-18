# ruff: noqa: E402

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
README = ROOT / "README.md"
DASHBOARD_README = ROOT / "dashboard" / "README.md"
DASHBOARD_FRONTEND_README = ROOT / "dashboard" / "frontend" / "README.md"
ARCHITECTURE = DOCS / "ARCHITECTURE.md"
ENHANCEMENT_GUIDE = DOCS / "ENHANCEMENT_GUIDE.md"
DEPLOYMENT_PROFILES = DOCS / "DEPLOYMENT_PROFILES.md"
API_REFERENCE = DOCS / "api-reference.md"
DECISION_LEDGER = DOCS / "ARCHITECTURE_DECISION_LEDGER.md"
WEB_SERVER_LEDGER = DOCS / "WEB_SERVER_IMPLEMENTATION_LEDGER.md"
COMPOSE_FILE = ROOT / "docker-compose.yml"
KUBERNETES_BLUEPRINT = ROOT / "infrastructure" / "kubernetes" / "production-blueprint.yaml"
EXPORT_OPENAPI = ROOT / "scripts" / "export_openapi.py"
FRONTEND_TYPES = ROOT / "dashboard" / "frontend" / "src" / "types" / "index.ts"
USE_API = ROOT / "dashboard" / "frontend" / "src" / "hooks" / "useApi.ts"

REQUIRED_DOCS = (
    README,
    ARCHITECTURE,
    ENHANCEMENT_GUIDE,
    DEPLOYMENT_PROFILES,
    API_REFERENCE,
    DASHBOARD_README,
    DASHBOARD_FRONTEND_README,
    DECISION_LEDGER,
    WEB_SERVER_LEDGER,
)
REQUIRED_PRODUCTION_SERVICES = (
    "postgres",
    "minio",
    "api",
    "workers",
    "dashboard",
    "otel-collector",
)
OPTIONAL_PRODUCTION_SERVICES = (
    "redis",
    "qdrant",
    "weaviate",
    "neo4j",
    "temporal",
    "langfuse",
)
REQUIRED_OPERATIONAL_TOPICS = (
    "Provider Matrix",
    "Security Model",
    "Eval Gate",
    "Migration",
    "Backup Runbook",
    "Restore Runbook",
    "Reindex Runbook",
    "Reembed Runbook",
    "User-Decision Triggers",
    "Troubleshooting",
)
ADVANCED_FEATURES = (
    "HyDE",
    "query expansion",
    "SPLADE",
    "multi-stage rerank",
    "Self-RAG",
    "Corrective RAG",
    "Agentic RAG",
    "web search",
    "temporal memory",
    "multimodal retrieval",
)
SCAFFOLD_OR_OPTIONAL_PROVIDERS = (
    "Qdrant",
    "Weaviate",
    "Neo4j",
    "Graphiti",
    "Mem0",
    "Brave",
    "Exa",
    "Temporal",
    "Langfuse",
)
GOVERNANCE_COMMANDS = (
    "doctor",
    "lint",
    "graph-check",
    "provenance-check",
    "eval-gates",
    "export-wiki",
    "stale-claims",
)
GOVERNANCE_COMMON_FLAGS = (
    "--json",
    "--tenant",
    "--collection",
    "--strict",
    "--fail-on warning|error",
)
GOVERNANCE_DEFERRED_MUTATIONS = (
    "gc",
    "repair",
    "reindex",
    "push",
    "sync",
    "auto-fix",
    "provider config mutation",
    "ingestion mutation",
    "graph mutation",
    "review queue mutation",
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _all_current_docs() -> str:
    return "\n".join(_read(path) for path in REQUIRED_DOCS)


def _required_v1_paths() -> dict[str, set[str]]:
    sys.path.insert(0, str(ROOT))
    from scripts import export_openapi

    app = export_openapi._load_dashboard_main().app
    route_paths = export_openapi._v1_route_projection(app)
    required_paths = export_openapi.REQUIRED_V1_PATHS
    for path, methods in required_paths.items():
        assert path in route_paths
        assert methods <= route_paths[path]
    return required_paths


def test_required_operational_docs_exist_and_cover_topics() -> None:
    docs = _all_current_docs()

    for path in REQUIRED_DOCS:
        assert path.exists(), f"missing required doc: {path.relative_to(ROOT)}"

    for topic in REQUIRED_OPERATIONAL_TOPICS:
        assert topic in docs

    assert "tenant" in docs.lower()
    assert "provenance" in docs.lower()
    assert "citation" in docs.lower()
    assert "runtime budget" in docs.lower() or "Runtime Budgets" in docs


def test_docs_match_compose_and_kubernetes_profiles() -> None:
    compose = _read(COMPOSE_FILE)
    manifest = _read(KUBERNETES_BLUEPRINT)
    deployment_docs = _read(DEPLOYMENT_PROFILES)

    assert "/mnt/raid0" not in compose
    assert "/mnt/raid0" not in deployment_docs
    assert not re.search(r"^version:", compose, re.MULTILINE)
    assert "postgres-data:/var/lib/postgresql/data" in compose
    assert "triple-hybrid-rag-postgres-data" in compose
    assert "docker compose up -d postgres" in deployment_docs
    assert "local-bind" in compose
    assert "local-bind" in deployment_docs
    assert 'profiles: ["puppygraph"]' in compose

    for service in REQUIRED_PRODUCTION_SERVICES:
        assert re.search(
            rf"name: {service}\b[\s\S]*?triple-hybrid-rag.io/required: \"true\"", manifest
        )
        assert service in deployment_docs.lower()

    for service in OPTIONAL_PRODUCTION_SERVICES:
        assert re.search(
            rf"name: {service}\b[\s\S]*?triple-hybrid-rag.io/optional: \"true\"", manifest
        )
        assert service in deployment_docs.lower()


def test_docs_label_advanced_features_and_optional_providers_safely() -> None:
    docs = _all_current_docs()
    beta_docs = "\n".join(
        _read(path)
        for path in (
            README,
            DEPLOYMENT_PROFILES,
            API_REFERENCE,
            DASHBOARD_README,
            DASHBOARD_FRONTEND_README,
            WEB_SERVER_LEDGER,
        )
    )
    lower_docs = docs.lower()

    for feature in ADVANCED_FEATURES:
        assert feature.lower() in lower_docs
    for provider in SCAFFOLD_OR_OPTIONAL_PROVIDERS:
        assert provider.lower() in lower_docs

    assert "disabled by default" in lower_docs or "disabled-by-default" in lower_docs
    assert "scaffold-only" in lower_docs
    assert "eval gate" in lower_docs
    assert "passing" in lower_docs
    assert "PuppyGraph is not the active default" in beta_docs
    assert "PuppyGraph (or SQL fallback)" not in beta_docs
    assert "PuppyGraph provides zero-ETL" not in beta_docs
    assert "external providers are optional" in lower_docs or "external provider" in lower_docs
    assert "sensitive collections" in lower_docs

    for flag in (
        "RAG_HYDE_ENABLED",
        "RAG_QUERY_EXPANSION_ENABLED",
        "RAG_MULTISTAGE_RERANK_ENABLED",
        "RAG_DIVERSITY_ENABLED",
    ):
        assert f"| `{flag}` | `false`" in beta_docs

    research_matrix = _read(DOCS / "RESEARCH_ADOPTION_MATRIX.md")
    assert "`rag_multimodal_embedding_enabled=False` by default" in research_matrix


def test_api_reference_tracks_openapi_v1_contract() -> None:
    api_docs = _read(API_REFERENCE)
    dashboard_docs = _read(DASHBOARD_README)
    frontend_docs = _read(DASHBOARD_FRONTEND_README)
    required_paths = _required_v1_paths()

    for path, methods in required_paths.items():
        assert path in api_docs
        for method in methods:
            assert f"`{method.upper()}` | `{path}`" in api_docs

    for path in ("/v1/providers/config", "/v1/providers/readiness", "/v1/traces/{trace_id}"):
        assert path in api_docs
        assert path in dashboard_docs
        assert path in frontend_docs

    assert "/v1/analytics/centrality" in api_docs
    assert "/v1/analytics/tail-risk" in api_docs
    assert "/v1/analytics/network" not in api_docs
    assert "/v1/analytics/evt" not in api_docs

    for field in (
        "api_version",
        "search_results",
        "trace_id",
        "channels",
        "evidence",
        "citations",
        "rerank_scores",
        "graph_paths",
        "verification_status",
        "answer_status",
        "generation_status",
    ):
        assert f"`{field}`" in api_docs

    for compatibility_path in (
        "/api/config",
        "/api/info",
        "/api/ingest/upload",
        "/api/tenants",
    ):
        assert compatibility_path in api_docs
        assert compatibility_path in frontend_docs


def test_task24_dashboard_contract_docs_are_explicit() -> None:
    docs = "\n".join(
        (_read(API_REFERENCE), _read(DASHBOARD_README), _read(DASHBOARD_FRONTEND_README))
    )
    lower_docs = docs.lower()

    for condition in (
        "Configured",
        "PolicyAllowed",
        "EndpointSafe",
        "Reachable",
        "Authenticated",
        "ModelCompatible",
        "DimensionsCompatible",
        "Ready",
    ):
        assert condition in docs

    for answer_state in ("retrieval_only", "generated", "refused", "verification_failed"):
        assert f"`{answer_state}`" in docs

    assert "connection_attempted=false" in docs or "`connection_attempted: false`" in docs
    assert "fake" in lower_docs
    assert "test-only" in lower_docs
    assert "must not appear as production-ready runtime options" in lower_docs
    assert "live provider tests are opt in" in lower_docs
    assert "not live provider evidence" in lower_docs


def test_frontend_api_types_are_single_sourced() -> None:
    types_source = _read(FRONTEND_TYPES)
    hook_source = _read(USE_API)

    assert re.search(r'from [\'"]../types[\'"]', hook_source)
    assert "export type {" in hook_source
    for contract_name in (
        "AdminModelConfig",
        "AdminModelValidation",
        "ConfigAuditRecord",
        "ReviewQueueItem",
    ):
        assert f"export interface {contract_name}" in types_source
        assert f"export interface {contract_name}" not in hook_source


def test_governance_cli_docs_include_exit_codes() -> None:
    docs = "\n".join((_read(README), _read(API_REFERENCE), _read(DEPLOYMENT_PROFILES)))

    for command in GOVERNANCE_COMMANDS:
        assert f"`{command}`" in docs or f"thr {command}" in docs

    for flag in GOVERNANCE_COMMON_FLAGS:
        assert f"`{flag}`" in docs or flag in docs

    for code, meaning in (
        ("0", "Pass"),
        ("1", "findings"),
        ("2", "Invalid CLI usage"),
        ("3", "Dependency"),
        ("4", "Unexpected internal error"),
    ):
        assert f"`{code}`" in docs
        assert meaning.lower() in docs.lower()

    for schema_key in (
        "command",
        "status",
        "tenant",
        "collection",
        "summary",
        "findings",
        "dependencies",
        "metadata",
        "resource_type",
        "resource_id",
    ):
        assert f"`{schema_key}`" in docs

    assert "Governance <command>: <status>" in docs
    assert "thr lint` means governance/data-contract lint" in docs
    assert "doesn't replace `ruff`" in docs


def test_governance_cli_docs_cover_no_mutation_and_offline_defaults() -> None:
    docs = "\n".join(
        (_read(README), _read(API_REFERENCE), _read(DEPLOYMENT_PROFILES), _read(DASHBOARD_README))
    )
    lower_docs = docs.lower()

    assert "read-only reporting surface" in lower_docs
    assert "no live external api keys" in lower_docs
    assert "no openai/jina credentials" in lower_docs or "openai, jina" in lower_docs
    assert "tenant-scoped read-only transactions" in lower_docs
    assert "set tenant context" in lower_docs
    assert "redact secrets" in lower_docs or "redacts secrets" in lower_docs
    assert "raw absolute paths" in lower_docs
    assert "don't fix issues" in lower_docs
    assert "Without `--output`, it prints a dry-run summary to stdout" in docs
    assert "controlled export exception" in lower_docs
    assert "Feature D `WikiExportService`" in docs
    assert "refusing existing targets" in lower_docs or "refused" in lower_docs

    for mutation in GOVERNANCE_DEFERRED_MUTATIONS:
        assert mutation in lower_docs

    advertised_commands = re.findall(r"`thr ([a-z][a-z0-9-]*)`", docs)
    for mutation_command in ("gc", "repair", "reindex", "push", "sync", "auto-fix"):
        assert mutation_command not in advertised_commands


def test_claim_chain_docs_define_export_governance_and_status_semantics() -> None:
    docs = "\n".join((_read(API_REFERENCE), _read(README)))
    lower_docs = docs.lower()

    for phrase in (
        "supersedes",
        "contradicts",
        "invalidates",
        "review_action",
        "promotion_conflict",
        "manual_import_metadata",
        "invalidation_event",
        "deleted > invalidated > superseded > disputed > active",
        "stale_span",
        "source_event_id",
        "recommended_next_action",
        "non_authoritative",
        "review_required",
        "tenant-local",
        "depth 2",
    ):
        assert phrase in lower_docs

    assert "not globally false" in lower_docs
    assert "remain visible and auditable" in lower_docs
    assert "no automated contradiction inference" in lower_docs
    assert "no cross-tenant links" in lower_docs
    assert "claims/{claim_id}-{slug}.md" in docs
    assert "lifecycle_status" in docs
    assert "chain_summary" in docs


def test_docs_include_user_decision_and_migration_safety_contracts() -> None:
    docs = _all_current_docs()
    lower_docs = docs.lower()

    for phrase in (
        "license or provenance risk",
        "external provider use for sensitive",
        "destructive migrations",
        "tenant or provenance failure",
        "latency, cost, or security conflicts",
    ):
        assert phrase in lower_docs

    for preserved_identifier in (
        "thr",
        "thr-dashboard",
        "tenant IDs",
        "receipt IDs",
        "evidence IDs",
        "citation IDs",
        "trace IDs",
        "source spans",
    ):
        assert preserved_identifier in docs


REQUIRED_WEB_SERVER_LEDGER_SECTIONS = (
    "Classification labels",
    "runtime fake",
    "test fake",
    "placeholder backend",
    "placeholder frontend",
    "scaffold provider",
    "documentation drift",
    "intentional compatibility shim",
    "Canonical `/v1/*` contract",
    "`/api/*` compatibility status",
    "Provider minimum implementation contract",
    "Oracle review constraints",
    "Metis review constraints",
)

REQUIRED_WEB_SERVER_LEDGER_TERMS = (
    "/v1/documents",
    "/v1/query",
    "/v1/graphs",
    "/v1/providers",
    "/v1/providers/config",
    "/v1/providers/readiness",
    "/v1/evals",
    "/v1/traces",
    "/v1/traces/{trace_id}",
    "/v1/feedback",
    "/api/retrieve",
    "ingestion/service.py:191",
    "provenance.py:456",
    "provenance.py:521",
    "ingestion/ocr.py:917",
    "core/entity_extractor.py:156",
    "retrieval/service.py:404",
    "retrieval/service.py:729",
    "retrieval/service.py:745",
    "providers.py:65",
    "providers.py:1565",
    "providers.py:313-756",
    "providers.py:1029",
    "providers.py:1179",
    "QueryInterface.tsx:2",
    "GraphViewer.tsx:1272",
    "GraphViewer.tsx:1282",
    "RagStudio.tsx:76",
    "RagStudio.tsx:172",
    "RagStudio.tsx:188",
    "RagStudio.tsx:84",
    "RagStudio.tsx:225",
    "ProviderConfig.tsx:51",
    "DatabaseBrowser.tsx:652",
    "DatabaseBrowser.tsx:680",
    "FileUpload.tsx:383",
    "task34-dashboard-qa.spec.ts:145",
    "obsidian",
    "mcp",
    "review queue",
    "claim-level provenance",
    "wiki / index export",
    "dashboard ux",
    "code-aware ingestion",
    "governance cli",
    "contradiction / supersession",
    "config schema",
    "client creation",
    "readiness",
    "operations",
    "tenant isolation",
    "error mapping",
    "tests",
)


def test_web_server_implementation_ledger_exists_and_covers_contract_surface() -> None:
    ledger = _read(WEB_SERVER_LEDGER)
    lower_ledger = ledger.lower()

    assert "Web Server Implementation Ledger" in ledger
    for section in REQUIRED_WEB_SERVER_LEDGER_SECTIONS:
        assert section in ledger
    for term in REQUIRED_WEB_SERVER_LEDGER_TERMS:
        assert term.lower() in lower_ledger

    for label in (
        "runtime fake",
        "test fake",
        "placeholder backend",
        "placeholder frontend",
        "scaffold provider",
        "documentation drift",
        "intentional compatibility shim",
    ):
        assert label in lower_ledger

    for area in (
        "Backend findings",
        "Provider findings",
        "Frontend findings",
        "Adjacent surfaces",
        "Oracle review constraints",
        "Metis review constraints",
    ):
        assert area in ledger


# ═══════════════════════════════════════════════════════════════════════════════
# Waves 11-14 Docs Consistency (Task 14.8)
# ═══════════════════════════════════════════════════════════════════════════════

W14_DOCS_MODULES = (
    "vault_export",
    "vault_governance",
    "vault_lint",
    "index_log",
    "loop_manager",
    "capabilities",
    "mcp_adapter",
    "ipc",
    "backends",
    "claim_chains",
    "ontology_suggestions",
    "strategies",
    "feed_ingestion",
    "gdelt",
    "bluesky_jetstream",
    "prediction_markets",
    "docker_runtime",
    "config_governance",
    "eval_gates",
    "doctor",
    "stale_claims",
    "code_graph",
    "code_blast_radius",
    "code_source_scanner",
    "prometheus_metrics",
    "game_theory",
    "selective_forgetting",
    "zep_adapter",
    "project_oracle",
    "wiki",
    "wiki_contract",
    "observability",
)


def test_w14_api_reference_exists_and_mentions_all_modules() -> None:
    """docs/api-reference.md must mention all new waves 11-14 modules."""
    api_ref = DOCS / "api-reference.md"
    assert api_ref.is_file(), "docs/api-reference.md missing"
    content = api_ref.read_text(encoding="utf-8")

    for module_name in W14_DOCS_MODULES:
        assert module_name in content, (
            f"docs/api-reference.md missing mention of module: {module_name}"
        )


def test_w14_api_reference_has_all_expected_sections() -> None:
    """docs/api-reference.md must cover all major feature categories."""
    api_ref = DOCS / "api-reference.md"
    content = api_ref.read_text(encoding="utf-8")

    expected_sections = (
        "Core Services",
        "Retrieval & Search",
        "Embedding & Reranking",
        "Ingestion & Document Processing",
        "Code Tools",
        "Graph & Knowledge Representation",
        "Vault, Export & Knowledge Management",
        "Memory & State",
        "Web & External Data",
        "Analytics & Quantitative Layer",
        "Governance & Quality",
        "Infrastructure & Integration",
        "Dashboard API Contracts",
        "Compatibility Routes",
    )

    for section in expected_sections:
        assert section in content, f"api-reference.md missing section heading: {section}"


W14_README_FEATURES = (
    "Vault Export",
    "Blind Voting",
    "Monte Carlo",
    "GDELT",
    "Bluesky",
    "Flow Editor",
    "Bidirectional Chat",
    "HTMX",
    "File-Based IPC",
    "Docker Runtime",
    "Loop Manager",
    "Config Governance",
    "Graph Governance",
    "Capability Registry",
    "Pluggable Strategies",
    "Event-Sourced Graph",
)


def test_w14_readme_mentions_all_new_feature_categories() -> None:
    """README.md 'What's New' must reference each new wave 11-14 category."""
    readme = _read(README)

    for feature in W14_README_FEATURES:
        assert feature in readme, f"README.md missing mention of feature: {feature}"


def test_w14_feature_ledger_version_updated() -> None:
    """FEATURE_LEDGER.md version must be >= 2 (post waves 11-14)."""
    ledger = _read(ROOT / "docs" / "FEATURE_LEDGER.md")
    assert '"feature_ledger_version": 2' in ledger or '"feature_ledger_version":2' in ledger, (
        "FEATURE_LEDGER.md version should be 2 (updated for waves 11-14)"
    )


def test_w14_feature_ledger_done_count_minimum() -> None:
    """Beta ledger should keep a substantial DONE baseline without overpromoting gated work."""
    import json

    ledger = _read(ROOT / "docs" / "FEATURE_LEDGER.md")
    match = re.search(r"```yaml\s*\n(.*?)\n```", ledger, re.DOTALL)
    assert match is not None, "FEATURE_LEDGER.md: no JSON fenced block found"
    data = json.loads(match.group(1))

    statuses = {f.get("matrix_status") for f in data["features"]}
    done_count = sum(1 for f in data["features"] if f.get("matrix_status") == "DONE")
    assert done_count >= 60, f"Expected >= 60 DONE features in the Beta ledger, got {done_count}"
    assert {"GATED", "PARTIAL", "SCAFFOLD"} <= statuses


def test_w14_no_broken_internal_md_links_in_docs() -> None:
    """All internal .md links in docs/ must resolve (excluding known-broken)."""
    md_link_re = re.compile(r"\[(?P<text>[^\]]*)\]\((?P<url>[^)]+\.md[^)]*)\)")
    docs_dir = DOCS
    broken: list[str] = []

    for md_file in docs_dir.glob("**/*.md"):
        text = md_file.read_text(encoding="utf-8")
        for m in md_link_re.finditer(text):
            url = m.group("url")
            if url.startswith(("http://", "https://", "mailto:")):
                continue
            source_dir = md_file.parent
            if url.startswith("./") or url.startswith("../"):
                target = (source_dir / url).resolve()
            else:
                target = (ROOT / url).resolve()
            if not str(target).startswith(str(ROOT)):
                continue
            if not target.is_file():
                line = text[: m.start()].count("\n") + 1
                rel_src = md_file.relative_to(ROOT)
                rel_tgt = target.relative_to(ROOT) if target.exists() else url
                broken.append(f"{rel_src}:{line} -> {rel_tgt}")

    known_broken = {
        "docs/ENHANCEMENT_GUIDE.md:597",  # ../CONTRIBUTING.md
        "docs/legacy-implementation/PHASE4_INTEGRATION.md:595",  # docs/RAG2.0/README.md
    }

    unresolved = [b for b in broken if not any(k in b for k in known_broken)]

    assert not unresolved, "Broken internal links in docs/ (excluding known):\n" + "\n".join(
        unresolved
    )
