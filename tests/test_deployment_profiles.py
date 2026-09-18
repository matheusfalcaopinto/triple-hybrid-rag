from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "docker-compose.yml"
DEPLOYMENT_DOC = ROOT / "docs" / "DEPLOYMENT_PROFILES.md"
KUBERNETES_BLUEPRINT = ROOT / "infrastructure" / "kubernetes" / "production-blueprint.yaml"

REQUIRED_PRODUCTION_SERVICES = {
    "postgres",
    "minio",
    "api",
    "workers",
    "dashboard",
    "otel-collector",
}
OPTIONAL_PRODUCTION_SERVICES = {
    "redis",
    "qdrant",
    "weaviate",
    "neo4j",
    "temporal",
    "langfuse",
}
REQUIRED_ENVIRONMENT_VARIABLES = {
    "DATABASE_URL",
    "RAG_DEFAULT_TENANT_ID",
    "RAG_TENANT_ISOLATION_ENABLED",
    "RAG_REQUIRE_TENANT_CONTEXT",
    "RAG_PROVENANCE_ENABLED",
    "RAG_OBJECT_STORAGE_PROVIDER",
    "RAG_OBJECT_STORAGE_BUCKET",
    "S3_ENDPOINT_URL",
    "RAG_WORKFLOW_BACKEND",
    "RAG_METRICS_ENABLED",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "RAG_QUERY_TRACE_ENABLED",
    "RAG_REDACT_OBSERVABILITY",
}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _metadata_block_for_service(manifest: str, service_name: str) -> str:
    pattern = re.compile(
        rf"^metadata:\n  name: {re.escape(service_name)}\n(?P<body>.*?)(?=^---\n|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(manifest)
    assert match is not None, f"missing Kubernetes service blueprint for {service_name}"
    return match.group("body")


def test_local_compose_uses_named_volume_and_preserves_postgres_port() -> None:
    compose = _read(COMPOSE_FILE)

    assert "/mnt/raid0/triple-hybrid-rag/postgres" not in compose
    assert not re.search(r"^version:", compose, re.MULTILINE)
    assert "postgres-data:/var/lib/postgresql/data" in compose
    assert "postgres-data:" in compose
    assert "${POSTGRES_PORT:-54332}:5432" in compose
    assert "RAG_POSTGRES_DATA_DIR" in compose
    assert 'profiles: ["local-bind"]' in compose
    assert 'profiles: ["puppygraph"]' in compose


def test_production_blueprint_declares_required_and_optional_services() -> None:
    manifest = _read(KUBERNETES_BLUEPRINT)

    for service_name in REQUIRED_PRODUCTION_SERVICES:
        block = _metadata_block_for_service(manifest, service_name)
        assert 'triple-hybrid-rag.io/required: "true"' in block
        assert "triple-hybrid-rag.io/optional" not in block

    for service_name in OPTIONAL_PRODUCTION_SERVICES:
        block = _metadata_block_for_service(manifest, service_name)
        assert 'triple-hybrid-rag.io/optional: "true"' in block
        assert "triple-hybrid-rag.io/required" not in block


def test_production_blueprint_documents_tenant_provenance_observability_env() -> None:
    manifest = _read(KUBERNETES_BLUEPRINT)
    docs = _read(DEPLOYMENT_DOC)

    for variable in REQUIRED_ENVIRONMENT_VARIABLES:
        assert f"{variable}:" in manifest or f"{variable}: " in manifest
        assert f"`{variable}`" in docs

    assert "RAG_EMBEDDING_CACHE_BACKEND" in manifest
    assert "RAG_VECTOR_STORE_PROVIDER" in manifest
    assert "RAG_GRAPH_STORE_PROVIDER" in manifest
    assert "LANGFUSE_HOST" in docs


def test_docs_distinguish_local_and_production_profiles() -> None:
    docs = _read(DEPLOYMENT_DOC)

    assert "## Local Compose Profile" in docs
    assert "## Production Kubernetes Blueprint" in docs
    assert "Postgres + pgvector | Yes" in docs
    assert "Object storage / MinIO | Yes" in docs
    assert "OTel collector | Yes" in docs
    assert "Redis/cache | No" in docs
    assert "Qdrant | No" in docs
    assert "Weaviate | No" in docs
    assert "Neo4j | No" in docs
    assert "Temporal | No" in docs
    assert "Langfuse | No" in docs
    assert "docker compose config" in docs
