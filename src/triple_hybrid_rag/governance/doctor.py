"""Read-only doctor checks for governance CLI."""

from __future__ import annotations

import asyncio
import importlib.util
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import ValidationError

from triple_hybrid_rag.config import RAGConfig, should_verify_tls_for_url
from triple_hybrid_rag.governance.schema import GovernanceFinding, GovernanceReport, ReportStatus


@dataclass(frozen=True)
class DoctorOptions:
    """Options controlling infrastructure checks."""

    no_db: bool = False
    probe: bool = False


def run_doctor(
    *,
    tenant: str,
    collection: str | None,
    options: DoctorOptions | None = None,
) -> GovernanceReport:
    """Run deterministic dependency/config checks without mutating state."""

    resolved_options = options or DoctorOptions()
    findings: list[GovernanceFinding] = []
    dependencies: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "framework_version": "governance.v1",
        "read_only": True,
        "checks": ["config", "python_dependencies", "database"],
        "db_skipped": resolved_options.no_db,
        "probe_enabled": resolved_options.probe,
    }
    if resolved_options.probe:
        metadata["checks"].append("endpoint_probes")

    config: RAGConfig | None = None
    try:
        config = RAGConfig()
        dependencies.append(
            {
                "name": "config",
                "type": "settings",
                "available": True,
                "message": "RAGConfig loaded successfully",
            }
        )
        metadata["config"] = _config_summary(config)
    except ValidationError as exc:
        dependencies.append(
            {
                "name": "config",
                "type": "settings",
                "available": False,
                "error": _safe_error(exc),
            }
        )
        findings.append(
            GovernanceFinding(
                id="doctor.config.invalid",
                severity="error",
                code="DOCTOR_CONFIG_INVALID",
                message="Configuration validation failed",
                resource_type="config",
                resource_id="RAGConfig",
            )
        )
    except Exception as exc:
        dependencies.append(
            {
                "name": "config",
                "type": "settings",
                "available": False,
                "error": _safe_error(exc),
            }
        )
        findings.append(
            GovernanceFinding(
                id="doctor.config.unavailable",
                severity="error",
                code="DOCTOR_CONFIG_UNAVAILABLE",
                message="Configuration could not be loaded",
                resource_type="config",
                resource_id="RAGConfig",
            )
        )

    dependency_failures = _dependency_checks(dependencies)

    if config is not None:
        if resolved_options.no_db:
            dependencies.append(
                {
                    "name": "postgres",
                    "type": "database",
                    "available": None,
                    "skipped": True,
                    "message": "DB check skipped by --no-db",
                }
            )
        else:
            db_dependency = _run_database_check(config)
            dependencies.append(db_dependency)
            if not db_dependency["available"]:
                dependency_failures += 1
                findings.append(
                    GovernanceFinding(
                        id="doctor.db.unavailable",
                        severity="error",
                        code="DOCTOR_DB_UNAVAILABLE",
                        message="Required PostgreSQL dependency is unavailable",
                        resource_type="dependency",
                        resource_id="postgres",
                    )
                )

        if resolved_options.probe:
            probe_dependencies = _run_endpoint_probes(config)
            dependencies.extend(probe_dependencies)
            probe_failures = sum(
                1 for probe in probe_dependencies if probe.get("available") is False
            )
            dependency_failures += probe_failures
            for probe_dependency in probe_dependencies:
                if probe_dependency.get("available") is False:
                    findings.append(
                        GovernanceFinding(
                            id=f"doctor.probe.{probe_dependency['name']}.unavailable",
                            severity="error",
                            code="DOCTOR_ENDPOINT_PROBE_UNAVAILABLE",
                            message=f"Configured {probe_dependency['name']} endpoint probe failed",
                            resource_type="dependency",
                            resource_id=str(probe_dependency["name"]),
                        )
                    )

    if dependency_failures:
        status: ReportStatus = "unavailable"
        passed = False
        message = "doctor found unavailable required dependencies"
    elif findings:
        status = "invalid"
        passed = False
        message = "doctor found invalid configuration"
    else:
        status = "pass"
        passed = True
        message = "doctor checks passed"

    return GovernanceReport(
        command="doctor",
        status=status,
        tenant=tenant,
        collection=collection,
        summary={
            "passed": passed,
            "finding_count": len(findings),
            "dependency_count": len(dependencies),
            "message": message,
        },
        findings=findings,
        dependencies=dependencies,
        metadata=metadata,
    )


def _dependency_checks(dependencies: list[dict[str, Any]]) -> int:
    failures = 0
    for module_name in ("asyncpg", "pydantic", "pydantic_settings"):
        available = importlib.util.find_spec(module_name) is not None
        dependencies.append(
            {
                "name": module_name,
                "type": "python_module",
                "available": available,
            }
        )
        if not available:
            failures += 1
    return failures


def _run_database_check(config: RAGConfig) -> dict[str, Any]:
    try:
        return asyncio.run(_check_database(config))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_check_database(config))
        finally:
            loop.close()
    except Exception as exc:
        return {
            "name": "postgres",
            "type": "database",
            "available": False,
            "read_only": True,
            "error": _safe_error(exc),
        }


async def _check_database(config: RAGConfig) -> dict[str, Any]:
    try:
        import asyncpg
    except Exception as exc:
        return {
            "name": "postgres",
            "type": "database",
            "available": False,
            "read_only": True,
            "error": _safe_error(exc),
        }

    connection = None
    try:
        connection = await asyncpg.connect(config.database_url, timeout=2)
        value = await connection.fetchval("SELECT 1")
        return {
            "name": "postgres",
            "type": "database",
            "available": value == 1,
            "read_only": True,
            "statement": "SELECT 1",
        }
    except Exception as exc:
        return {
            "name": "postgres",
            "type": "database",
            "available": False,
            "read_only": True,
            "error": _safe_error(exc),
        }
    finally:
        if connection is not None:
            await connection.close()


def probe_chat_endpoint(url: str) -> dict[str, Any]:
    """Probe an OpenAI-compatible chat endpoint with a minimal safe payload."""

    return _post_probe(
        url,
        {
            "model": "doctor-readiness-probe",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "temperature": 0,
        },
    )


def probe_embed_endpoint(url: str) -> dict[str, Any]:
    """Probe an embedding endpoint with a minimal safe payload."""

    return _post_probe(url, {"model": "doctor-readiness-probe", "input": ["ping"]})


def probe_rerank_endpoint(url: str) -> dict[str, Any]:
    """Probe a rerank endpoint with a minimal safe payload."""

    return _post_probe(
        url,
        {
            "model": "doctor-readiness-probe",
            "query": "ping",
            "documents": ["pong"],
            "top_n": 1,
        },
    )


def probe_ocr_endpoint(url: str) -> dict[str, Any]:
    """Probe an OCR endpoint with a tiny placeholder payload."""

    return _post_probe(url, {"image": "", "mime_type": "image/png"})


def _run_endpoint_probes(config: RAGConfig) -> list[dict[str, Any]]:
    probe_specs = [
        (
            "chat",
            _endpoint_url(config.openai_base_url, "chat/completions"),
            config.rag_llm_provider or "unconfigured",
            config.openai_model,
            probe_chat_endpoint,
        ),
        (
            "embed",
            _embed_probe_url(config),
            config.rag_embed_provider,
            _embed_probe_model(config),
            probe_embed_endpoint,
        ),
        (
            "rerank",
            _rerank_probe_url(config),
            config.rag_rerank_provider,
            _rerank_probe_model(config),
            probe_rerank_endpoint,
        ),
        (
            "ocr",
            _endpoint_url(config.local_vrag_api_base, "ocr"),
            config.rag_ocr_provider,
            "ocr",
            probe_ocr_endpoint,
        ),
    ]

    dependencies: list[dict[str, Any]] = []
    for name, url, provider, model, probe_func in probe_specs:
        probe_result = probe_func(url)
        dependencies.append(
            {
                "name": name,
                "type": "endpoint_probe",
                "available": probe_result["status"] == "pass",
                "endpoint_url": probe_result["endpoint_url"],
                "probe_status": probe_result["status"],
                "latency_ms": probe_result["latency_ms"],
                "diagnostics": probe_result["diagnostics"],
                "provider": provider,
                "model": model,
                "read_only": True,
            }
        )
    return dependencies


def _post_probe(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    started_at = time.perf_counter()
    try:
        safe_url = _safe_probe_url(url)
        with httpx.Client(timeout=2.0, verify=should_verify_tls_for_url(safe_url)) as client:
            response = client.post(safe_url, json=payload)
        latency_ms = round((time.perf_counter() - started_at) * 1000, 3)
        return {
            "endpoint_url": safe_url,
            "status": "pass" if 200 <= response.status_code < 300 else "fail",
            "latency_ms": latency_ms,
            "diagnostics": {
                "http_status": response.status_code,
                "reason": "endpoint accepted readiness probe"
                if 200 <= response.status_code < 300
                else "endpoint returned non-success status",
            },
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started_at) * 1000, 3)
        return {
            "endpoint_url": _redacted_probe_url(url),
            "status": "fail",
            "latency_ms": latency_ms,
            "diagnostics": _safe_error(exc),
        }


def _safe_probe_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("endpoint probe URL must be absolute HTTP(S)")
    if parsed.username or parsed.password:
        raise ValueError("endpoint probe URL must not include credentials")
    return url


def _redacted_probe_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        host = parsed.hostname or "redacted-host"
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        return parsed._replace(netloc=netloc).geturl()
    return url


def _endpoint_url(base_url: str, suffix: str) -> str:
    if base_url.endswith(f"/{suffix}"):
        return base_url
    return urljoin(f"{base_url.rstrip('/')}/", suffix)


def _embed_probe_url(config: RAGConfig) -> str:
    if config.rag_embed_provider == "jina":
        return _endpoint_url(config.jina_api_base, "embeddings")
    return _endpoint_url(config.rag_embed_api_base, "embeddings")


def _embed_probe_model(config: RAGConfig) -> str:
    if config.rag_embed_provider == "jina":
        return config.jina_embed_model
    return config.rag_embed_model


def _rerank_probe_url(config: RAGConfig) -> str:
    if config.rag_rerank_provider == "jina":
        return _endpoint_url(config.jina_api_base, "rerank")
    return _endpoint_url(config.rag_rerank_api_base, "rerank")


def _rerank_probe_model(config: RAGConfig) -> str:
    if config.rag_rerank_provider == "jina":
        return config.jina_rerank_model
    return config.rag_rerank_model


def _config_summary(config: RAGConfig) -> dict[str, Any]:
    return {
        "field_count": len(type(config).model_fields),
        "default_tenant_configured": bool(config.default_tenant_id),
        "database_configured": bool(config.database_url),
        "providers": {
            "embed": config.rag_embed_provider,
            "rerank": config.rag_rerank_provider,
            "llm": config.rag_llm_provider or "unconfigured",
            "graph_store": config.rag_graph_store_provider,
            "vector_store": config.rag_vector_store_provider,
            "lexical_store": config.rag_lexical_store_provider,
        },
        "feature_flags": {
            "rag_enabled": config.rag_enabled,
            "rag_mcp_enabled": config.rag_mcp_enabled,
            "rag_code_ingestion_enabled": config.rag_code_ingestion_enabled,
            "rag_web_search_enabled": config.rag_web_search_enabled,
        },
    }


def _safe_error(exc: Exception) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "message": "dependency check failed without exposing raw provider or corpus details",
    }


__all__ = [
    "DoctorOptions",
    "probe_chat_endpoint",
    "probe_embed_endpoint",
    "probe_ocr_endpoint",
    "probe_rerank_endpoint",
    "run_doctor",
]
