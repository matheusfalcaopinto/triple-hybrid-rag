"""Governance/data-contract lint checks."""

from __future__ import annotations

from typing import Any

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityStatus, Maturity
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.governance.schema import FindingSeverity, GovernanceFinding, GovernanceReport


def run_lint(*, tenant: str, collection: str | None) -> GovernanceReport:
    """Run read-only governance lint checks without source-code tooling."""

    config = RAGConfig()
    findings: list[GovernanceFinding] = []
    findings.extend(_lint_capability_metadata())
    findings.extend(_lint_feature_gate_posture(config))
    findings.extend(_lint_config_contract(config))

    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    status = "fail" if error_count or warning_count else "pass"

    return GovernanceReport(
        command="lint",
        status=status,
        tenant=tenant,
        collection=collection,
        summary={
            "passed": not findings,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "message": "governance lint passed"
            if not findings
            else "governance lint found findings",
        },
        findings=findings,
        dependencies=[],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "lint_scope": "governance_data_contracts",
            "source_code_lint_invoked": False,
            "mutates_files": False,
            "capability_count": len(CAPABILITY_REGISTRY),
            "config_field_count": len(type(config).model_fields),
        },
    )


def _lint_capability_metadata() -> list[GovernanceFinding]:
    findings: list[GovernanceFinding] = []
    config_fields = set(RAGConfig.model_fields)
    required_metadata_fields = (
        "dependencies",
        "rollback_path",
        "owner_contract",
        "latency_cost_budget",
        "tenant_sensitivity",
    )
    for capability_id, capability in sorted(CAPABILITY_REGISTRY.items()):
        capability_dict = capability.to_dict()
        for field_name in required_metadata_fields:
            if not capability_dict.get(field_name):
                findings.append(
                    _finding(
                        capability_id,
                        "error",
                        "LINT_CAPABILITY_METADATA",
                        f"Capability metadata is missing {field_name}",
                    )
                )
        if (
            capability.config_flag
            and not capability.config_flag.startswith("feature.")
            and capability.config_flag not in config_fields
        ):
            findings.append(
                _finding(
                    capability_id,
                    "error",
                    "LINT_CAPABILITY_CONFIG_FLAG",
                    "Capability config_flag does not map to RAGConfig",
                    location={"config_flag": capability.config_flag},
                )
            )
        if capability.kind.value == "feature" and capability.maturity == Maturity.EXPERIMENTAL:
            if capability.default_enabled:
                findings.append(
                    _finding(
                        capability_id,
                        "error",
                        "LINT_EXPERIMENTAL_DEFAULT_ENABLED",
                        "Experimental features must be disabled by default",
                    )
                )
            if capability.eval_gate is None:
                findings.append(
                    _finding(
                        capability_id,
                        "warning",
                        "LINT_EXPERIMENTAL_GATE_MISSING",
                        "Experimental feature is missing an evaluation gate",
                    )
                )
        if capability.status == CapabilityStatus.SCAFFOLD_ONLY and capability.runtime_selectable:
            findings.append(
                _finding(
                    capability_id,
                    "error",
                    "LINT_SCAFFOLD_RUNTIME_SELECTABLE",
                    "Scaffold-only capabilities must not be runtime selectable",
                )
            )
    return findings


def _lint_feature_gate_posture(config: RAGConfig) -> list[GovernanceFinding]:
    checks = {
        "rag_mcp_enabled": config.rag_mcp_enabled is False,
        "rag_mcp_http_enabled": config.rag_mcp_http_enabled is False,
        "rag_code_ingestion_enabled": config.rag_code_ingestion_enabled is False,
        "rag_web_search_enabled": config.rag_web_search_enabled is False,
    }
    findings: list[GovernanceFinding] = []
    for field_name, is_safe in checks.items():
        if not is_safe:
            findings.append(
                GovernanceFinding(
                    id=f"lint.feature_gate.{field_name}",
                    severity="warning",
                    code="LINT_FEATURE_GATE_ENABLED",
                    message="Optional or scaffold feature gate is enabled in runtime config",
                    resource_type="config",
                    resource_id=field_name,
                )
            )
    if config.rag_code_ingestion_mode != "disabled" and not config.rag_code_ingestion_enabled:
        findings.append(
            GovernanceFinding(
                id="lint.feature_gate.rag_code_ingestion_mode",
                severity="warning",
                code="LINT_CODE_MODE_WITH_DISABLED_GATE",
                message="Code ingestion mode is not disabled while the feature flag is off",
                resource_type="config",
                resource_id="rag_code_ingestion_mode",
            )
        )
    return findings


def _lint_config_contract(config: RAGConfig) -> list[GovernanceFinding]:
    findings: list[GovernanceFinding] = []
    if config.rag_mcp_transport == "http" and not (
        config.rag_mcp_enabled and config.rag_mcp_http_enabled
    ):
        findings.append(
            GovernanceFinding(
                id="lint.config.mcp_http_transport",
                severity="warning",
                code="LINT_MCP_HTTP_POSTURE",
                message="HTTP MCP transport requires both MCP gates to be enabled explicitly",
                resource_type="config",
                resource_id="rag_mcp_transport",
            )
        )
    provider_fields = {
        "rag_graph_store_provider": config.rag_graph_store_provider,
        "rag_vector_store_provider": config.rag_vector_store_provider,
        "rag_lexical_store_provider": config.rag_lexical_store_provider,
        "rag_workflow_provider": config.rag_workflow_provider,
    }
    for field_name, value in provider_fields.items():
        if not value:
            findings.append(
                GovernanceFinding(
                    id=f"lint.config.{field_name}",
                    severity="error",
                    code="LINT_REQUIRED_PROVIDER_EMPTY",
                    message="Required baseline provider selection is empty",
                    resource_type="config",
                    resource_id=field_name,
                )
            )
    return findings


def _finding(
    capability_id: str,
    severity: FindingSeverity,
    code: str,
    message: str,
    *,
    location: Any | None = None,
) -> GovernanceFinding:
    return GovernanceFinding(
        id=f"lint.capability.{capability_id}.{code.lower()}",
        severity=severity,
        code=code,
        message=message,
        resource_type="capability",
        resource_id=capability_id,
        location=location,
    )


__all__ = ["run_lint"]
