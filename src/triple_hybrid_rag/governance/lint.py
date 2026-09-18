"""Governance/data-contract lint checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    feature_completion_records,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.governance.schema import GovernanceFinding, GovernanceReport, ReportStatus
from triple_hybrid_rag.tool_validator import (
    ToolValidationReport,
    discover_repository_tool_schemas,
    validate_tool_schemas,
)


def run_lint(*, tenant: str, collection: str | None) -> GovernanceReport:
    """Run read-only governance lint checks without source-code tooling."""

    config = RAGConfig()
    feature_records = feature_completion_records()
    findings: list[GovernanceFinding] = []
    findings.extend(_lint_feature_gate_posture(config))
    findings.extend(_lint_config_contract(config))
    findings.extend(_lint_capability_metadata_contract(feature_records))
    tool_validation_report = _validate_repository_tool_contracts()
    findings.extend(_lint_tool_validation_report(tool_validation_report))

    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    status: ReportStatus = "fail" if error_count or warning_count else "pass"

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
            "feature_completion_scope_count": len(feature_records),
            "feature_completion_missing_verified_module_evidence_count": sum(
                1 for record in feature_records if not record.get("actual_module_evidence")
            ),
            "feature_completion_candidate_code_reference_count": sum(
                len(record.get("candidate_code_references", ())) for record in feature_records
            ),
            "feature_completion_missing_verified_interface_evidence_count": sum(
                1 for record in feature_records if record.get("missing_interfaces")
            ),
            "feature_completion_pending_validation_count": sum(
                1 for record in feature_records if record.get("validation_state") == "pending"
            ),
            "config_field_count": len(type(config).model_fields),
            "tool_schema_checked_count": tool_validation_report.checked_count,
            "tool_schema_error_count": len(tool_validation_report.errors),
        },
    )


def _validate_repository_tool_contracts() -> ToolValidationReport:
    package_root = Path(__file__).resolve().parents[1]
    return validate_tool_schemas(discover_repository_tool_schemas(package_root))


def _lint_tool_validation_report(report: ToolValidationReport) -> list[GovernanceFinding]:
    findings: list[GovernanceFinding] = []
    if report.checked_count == 0:
        findings.append(
            GovernanceFinding(
                id="lint.tool_schema.none_discovered",
                severity="error",
                code="LINT_TOOL_SCHEMA_NOT_DISCOVERED",
                message="Governance lint did not discover any packaged tool schemas to validate",
                resource_type="tool_schema",
                resource_id="triple_hybrid_rag.mcp_contract",
                location={"checked_count": 0},
            )
        )
    for index, error in enumerate(report.errors, start=1):
        findings.append(
            GovernanceFinding(
                id=f"lint.tool_schema.{index}",
                severity="error",
                code="LINT_TOOL_SCHEMA_INVALID",
                message=error.format(),
                resource_type="tool_schema",
                resource_id=f"{error.provider}:{error.tool_name}",
                location={
                    "source": error.source.format(),
                    "schema_path": error.schema_path,
                },
            )
        )
    return findings


def _lint_capability_metadata_contract(records: list[dict[str, Any]]) -> list[GovernanceFinding]:
    findings: list[GovernanceFinding] = []
    if len(records) != 166:
        findings.append(
            GovernanceFinding(
                id="lint.capability_metadata.scope_count",
                severity="error",
                code="LINT_CAPABILITY_SCOPE_COUNT",
                message="Feature completion tracking must cover exactly 166 non-excluded ledger IDs",
                resource_type="capability_registry",
                resource_id="feature_completion_records",
                location={"actual_count": len(records), "expected_count": 166},
            )
        )

    valid_lifecycle_states = {state.value for state in CapabilityLifecycle}
    valid_validation_states = {"pending", "validated", "accepted"}
    seen_feature_ids: set[int] = set()
    for record in records:
        feature_id = int(record.get("feature_id", 0) or 0)
        resource_id = str(record.get("capability_id") or f"feature:{feature_id}")
        if feature_id in seen_feature_ids:
            findings.append(
                _capability_metadata_finding(
                    "duplicate_feature_id",
                    "LINT_CAPABILITY_DUPLICATE_FEATURE_ID",
                    "Feature completion tracking contains a duplicate feature ID",
                    resource_id,
                    feature_id,
                )
            )
        seen_feature_ids.add(feature_id)
        if feature_id in {74, 130}:
            findings.append(
                _capability_metadata_finding(
                    "excluded_feature_in_scope",
                    "LINT_CAPABILITY_EXCLUDED_FEATURE_IN_SCOPE",
                    "Excluded feature ID appears in non-excluded completion scope",
                    resource_id,
                    feature_id,
                )
            )
        if not record.get("declared_interfaces"):
            findings.append(
                _capability_metadata_finding(
                    "missing_declared_interfaces",
                    "LINT_CAPABILITY_MISSING_INTERFACES",
                    "Feature completion tracking is missing declared public interfaces",
                    resource_id,
                    feature_id,
                )
            )
        if not isinstance(record.get("actual_module_evidence"), list):
            findings.append(
                _capability_metadata_finding(
                    "invalid_actual_evidence",
                    "LINT_CAPABILITY_INVALID_EVIDENCE",
                    "Feature completion tracking evidence must be a list, even while pending",
                    resource_id,
                    feature_id,
                )
            )
        if not isinstance(record.get("verified_evidence", []), list):
            findings.append(
                _capability_metadata_finding(
                    "invalid_verified_evidence_items",
                    "LINT_CAPABILITY_INVALID_VERIFIED_EVIDENCE_ITEMS",
                    "Feature completion tracking verified evidence items must be a list",
                    resource_id,
                    feature_id,
                )
            )
        if not isinstance(record.get("candidate_code_references", []), list):
            findings.append(
                _capability_metadata_finding(
                    "invalid_candidate_references",
                    "LINT_CAPABILITY_INVALID_CANDIDATE_REFERENCES",
                    "Feature completion tracking candidate references must be a list",
                    resource_id,
                    feature_id,
                )
            )
        if not isinstance(record.get("candidate_evidence", []), list):
            findings.append(
                _capability_metadata_finding(
                    "invalid_candidate_evidence_items",
                    "LINT_CAPABILITY_INVALID_CANDIDATE_EVIDENCE_ITEMS",
                    "Feature completion tracking candidate evidence items must be a list",
                    resource_id,
                    feature_id,
                )
            )
        if record.get("implementation_state") not in valid_lifecycle_states:
            findings.append(
                _capability_metadata_finding(
                    "invalid_lifecycle",
                    "LINT_CAPABILITY_INVALID_LIFECYCLE",
                    "Feature completion tracking has an invalid implementation state",
                    resource_id,
                    feature_id,
                )
            )
        validation_state = record.get("validation_state")
        if validation_state not in valid_validation_states or (
            validation_state == "accepted" and not _has_bound_acceptance_evidence(record)
        ):
            findings.append(
                _capability_metadata_finding(
                    "invalid_validation",
                    "LINT_CAPABILITY_INVALID_VALIDATION_STATE",
                    "Feature completion tracking has an invalid validation state",
                    resource_id,
                    feature_id,
                )
            )
    return findings


def _has_bound_acceptance_evidence(record: Mapping[str, Any]) -> bool:
    acceptance = record.get("acceptance")
    if not isinstance(acceptance, Mapping):
        return False
    if acceptance.get("validation_state") != "accepted" or acceptance.get("accepted") is not True:
        return False
    blockers = acceptance.get("blockers")
    if blockers not in ([], ()):
        return False
    evidence = acceptance.get("evidence")
    if not isinstance(evidence, Mapping):
        return False
    capability_id = str(record.get("capability_id") or "")
    if not capability_id or evidence.get("capability_id") != capability_id:
        return False
    required_for = evidence.get("required_for")
    if not isinstance(required_for, Sequence) or isinstance(required_for, str | bytes | bytearray):
        return False
    if capability_id not in required_for:
        return False
    interfaces = evidence.get("interfaces")
    if not isinstance(interfaces, Sequence) or isinstance(interfaces, str | bytes | bytearray):
        return False
    if not interfaces:
        return False
    binding = evidence.get("binding")
    if not isinstance(binding, Mapping):
        return False
    required_binding_fields = {
        "tenant_id",
        "config_fingerprint",
        "model_fingerprint",
        "corpus_fingerprint",
        "schema_revision",
        "code_revision",
    }
    if set(binding) != required_binding_fields:
        return False
    return all(
        isinstance(evidence.get(field_name), str) and evidence[field_name].strip()
        for field_name in ("gate_id", "latest_run_id")
    ) and all(
        isinstance(binding[field_name], str) and binding[field_name].strip()
        for field_name in required_binding_fields
    )


def _capability_metadata_finding(
    finding_id: str,
    code: str,
    message: str,
    resource_id: str,
    feature_id: int,
) -> GovernanceFinding:
    return GovernanceFinding(
        id=f"lint.capability_metadata.{finding_id}.{feature_id}",
        severity="error",
        code=code,
        message=message,
        resource_type="capability_registry",
        resource_id=resource_id,
        location={"feature_id": feature_id},
    )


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


__all__ = ["run_lint"]
