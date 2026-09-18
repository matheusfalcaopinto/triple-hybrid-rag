"""Production import path for feature acceptance evidence manifests."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from triple_hybrid_rag.capabilities import feature_completion_records
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.feature_acceptance import (
    FeatureAcceptanceResult,
    load_feature_acceptance_payload,
    validate_feature_acceptance,
)
from triple_hybrid_rag.evaluation.gate_binding import (
    EvalGateBinding,
    _dashboard_resource_root,
    build_eval_gate_binding,
)
from triple_hybrid_rag.evaluation.harness import EvalGateRecord, persist_eval_gate_record
from triple_hybrid_rag.migrations import database_resources

_MANIFEST_VERSION = "feature-acceptance-manifest/v1"
_ACCEPTANCE_GATE_PREFIX = "feature-acceptance."
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]

FeatureRecordsLoader = Callable[..., list[dict[str, Any]]]


@dataclass(frozen=True)
class FeatureAcceptanceImportResult:
    """Validated import artifact for a feature acceptance manifest."""

    feature: dict[str, Any]
    binding: EvalGateBinding
    record: EvalGateRecord
    persisted_payload: dict[str, Any]
    acceptance: FeatureAcceptanceResult
    run_id: str | None = None
    readback: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "mode": "acceptance-import",
            "feature": self.feature["capability_id"],
            "feature_id": self.feature["feature_id"],
            "tenant": self.binding.tenant_id,
            "gate_id": self.record.gate_id,
            "persisted": self.run_id is not None,
            "pass": self.acceptance.accepted,
            "acceptance": self.acceptance.to_dict(),
            "metrics": dict(self.record.metrics),
        }
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        return payload


def import_acceptance_manifest(
    manifest_path: Path | str,
    *,
    artifact_root: Path | str,
    tenant_id: str,
    config: RAGConfig | None = None,
    feature_records_loader: FeatureRecordsLoader = feature_completion_records,
) -> FeatureAcceptanceImportResult:
    """Validate a feature acceptance manifest without writing database state."""

    manifest_file = _validated_non_runtime_path(manifest_path, label="acceptance manifest")
    artifact_root_path = _validated_non_runtime_path(artifact_root, label="artifact root")
    manifest = _load_manifest(manifest_file)
    feature = _resolve_feature(manifest, feature_records_loader=feature_records_loader)
    _validate_manifest_metric_contract(manifest, feature=feature)
    if _text(manifest.get("tenant_id")) and _text(manifest.get("tenant_id")) != tenant_id:
        raise ValueError("acceptance manifest tenant_id must match explicit tenant")
    corpus = _corpus_manifest(manifest)
    effective_config = config or RAGConfig()
    binding = build_eval_gate_binding(
        config=effective_config,
        tenant_id=tenant_id,
        corpus_id=corpus["id"],
        corpus_revision=corpus.get("revision"),
        corpus_dir=corpus.get("path"),
    )
    metrics = _metrics(manifest)
    coverage = _coverage(manifest)
    record = _acceptance_record(
        feature=feature,
        binding=binding,
        metrics=metrics,
        coverage=coverage,
        manifest=manifest,
    )
    persisted_payload = _persisted_payload(record, capability_id=str(feature["capability_id"]))
    acceptance = validate_feature_acceptance(
        feature=feature,
        binding=binding,
        persisted_payload=persisted_payload,
        artifact_root=artifact_root_path,
    )
    if not acceptance.accepted:
        blockers = ", ".join(acceptance.blockers)
        raise ValueError(f"feature acceptance evidence is not accepted: {blockers}")
    return FeatureAcceptanceImportResult(
        feature=feature,
        binding=binding,
        record=record,
        persisted_payload=persisted_payload,
        acceptance=acceptance,
    )


async def publish_acceptance_manifest(
    connection: Any,
    manifest_path: Path | str,
    *,
    artifact_root: Path | str,
    tenant_id: str,
    config: RAGConfig | None = None,
    feature_records_loader: FeatureRecordsLoader = feature_completion_records,
) -> FeatureAcceptanceImportResult:
    """Validate and persist one accepted feature acceptance manifest."""

    result = import_acceptance_manifest(
        manifest_path,
        artifact_root=artifact_root,
        tenant_id=tenant_id,
        config=config,
        feature_records_loader=feature_records_loader,
    )
    capability_id = str(result.feature["capability_id"])
    run_id = await persist_eval_gate_record(
        connection,
        result.record,
        tenant_id=tenant_id,
        required_for=(capability_id,),
    )
    readback = await load_feature_acceptance_payload(
        connection,
        tenant_id=tenant_id,
        capability_id=capability_id,
    )
    if readback is None:
        raise ValueError("persisted feature acceptance gate was not readable after publish")
    if _text(readback.get("gate_id")) != result.record.gate_id:
        raise ValueError("persisted feature acceptance readback returned a different gate_id")
    if _text(readback.get("latest_run_id")) != run_id:
        raise ValueError("persisted feature acceptance readback returned a different latest_run_id")
    readback_acceptance = validate_feature_acceptance(
        feature=result.feature,
        binding=result.binding,
        persisted_payload=readback,
        artifact_root=artifact_root,
    )
    if not readback_acceptance.accepted:
        blockers = ", ".join(readback_acceptance.blockers)
        raise ValueError(f"persisted feature acceptance readback is not accepted: {blockers}")
    return FeatureAcceptanceImportResult(
        feature=result.feature,
        binding=result.binding,
        record=result.record,
        persisted_payload=result.persisted_payload,
        acceptance=readback_acceptance,
        run_id=run_id,
        readback=readback,
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"acceptance manifest is not valid JSON: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("acceptance manifest must be a JSON object")
    manifest = dict(payload)
    version = _text(manifest.get("version"))
    if version and version != _MANIFEST_VERSION:
        raise ValueError(f"unsupported acceptance manifest version: {version}")
    return manifest


def _validate_manifest_metric_contract(
    manifest: Mapping[str, Any], *, feature: Mapping[str, Any]
) -> None:
    declared = _manifest_metric_contract(manifest)
    if declared is None:
        return
    expected = {
        "required_metrics": feature.get("required_metrics") or [],
        "threshold_version": feature.get("threshold_version") or "",
        "metric_thresholds": feature.get("metric_thresholds") or {},
    }
    if declared != expected:
        raise ValueError("acceptance manifest metric contract must match registry feature record")


def _manifest_metric_contract(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    sources: list[Mapping[str, Any]] = [manifest]
    for key in ("metadata", "gate_metadata", "run_metadata"):
        value = manifest.get(key)
        if isinstance(value, Mapping):
            sources.append(cast(Mapping[str, Any], value))
    declared: list[dict[str, Any]] = []
    for source in sources:
        if isinstance(source.get("metric_requirements"), Mapping):
            declared.append(
                _normalized_metric_contract(cast(Mapping[str, Any], source["metric_requirements"]))
            )
        elif any(
            key in source for key in ("required_metrics", "threshold_version", "metric_thresholds")
        ):
            declared.append(_normalized_metric_contract(source))
    if not declared:
        return None
    first = declared[0]
    if any(item != first for item in declared[1:]):
        raise ValueError("acceptance manifest metric contract declarations conflict")
    return first


def _normalized_metric_contract(source: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "required_metrics": list(source.get("required_metrics") or []),
        "threshold_version": _text(source.get("threshold_version")),
        "metric_thresholds": dict(source.get("metric_thresholds") or {}),
    }


def _resolve_feature(
    manifest: Mapping[str, Any], *, feature_records_loader: FeatureRecordsLoader
) -> dict[str, Any]:
    records = feature_records_loader()
    feature_id = manifest.get("feature_id")
    capability_id = _text(manifest.get("capability_id") or manifest.get("capability"))
    matches: list[dict[str, Any]] = []
    for record in records:
        if feature_id is not None and str(record.get("feature_id")) == str(feature_id):
            matches.append(record)
            continue
        if capability_id and str(record.get("capability_id")) == capability_id:
            matches.append(record)
    unique = {str(record.get("feature_id")): record for record in matches}
    if not unique:
        raise ValueError(
            "acceptance manifest feature does not match a non-excluded registry record"
        )
    if len(unique) > 1:
        raise ValueError(
            "acceptance manifest feature_id and capability_id refer to different records"
        )
    feature = dict(next(iter(unique.values())))
    if feature_id is not None and str(feature.get("feature_id")) != str(feature_id):
        raise ValueError("acceptance manifest feature_id does not match resolved capability")
    if capability_id and str(feature.get("capability_id")) != capability_id:
        raise ValueError("acceptance manifest capability_id does not match resolved feature")
    return feature


def _corpus_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    raw = manifest.get("corpus")
    corpus = dict(raw) if isinstance(raw, Mapping) else {}
    corpus_id = _text(corpus.get("id") or corpus.get("corpus_id") or manifest.get("corpus_id"))
    if not corpus_id:
        raise ValueError("acceptance manifest must include corpus.id")
    result: dict[str, Any] = {"id": corpus_id}
    revision = corpus.get("revision", manifest.get("corpus_revision"))
    if revision is not None:
        result["revision"] = revision
    path_value = corpus.get("path") or manifest.get("corpus_path")
    if path_value:
        result["path"] = _validated_non_runtime_path(path_value, label="corpus path")
    return result


def _metrics(manifest: Mapping[str, Any]) -> dict[str, Any]:
    metrics = manifest.get("metrics") or manifest.get("gate_metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("acceptance manifest must include metrics object")
    return dict(metrics)


def _coverage(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = manifest.get("coverage")
    if raw is None:
        raw_acceptance = manifest.get("feature_acceptance")
        if isinstance(raw_acceptance, Mapping):
            raw = raw_acceptance.get("coverage") or raw_acceptance.get("interface_coverage")
    if not isinstance(raw, Mapping):
        raise ValueError("acceptance manifest must include coverage object")
    return dict(raw)


def _acceptance_record(
    *,
    feature: Mapping[str, Any],
    binding: EvalGateBinding,
    metrics: Mapping[str, Any],
    coverage: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> EvalGateRecord:
    capability_id = str(feature["capability_id"])
    metadata = _metadata(
        feature=feature,
        binding=binding,
        coverage=coverage,
        manifest=manifest,
    )
    completed_at = _text(manifest.get("completed_at")) or datetime.now(UTC).isoformat()
    return EvalGateRecord(
        gate_id=f"{_ACCEPTANCE_GATE_PREFIX}{capability_id}",
        status="passing" if metrics.get("pass") is True else "failing",
        suite=_text(manifest.get("suite")) or "feature_acceptance_import",
        completed_at=completed_at,
        metrics=dict(metrics),
        evidence_path=_text(manifest.get("evidence_path")) or None,
        metadata=metadata,
    )


def _metadata(
    *,
    feature: Mapping[str, Any],
    binding: EvalGateBinding,
    coverage: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    capability_id = str(feature["capability_id"])
    metadata: dict[str, Any] = {
        "tenant_id": binding.tenant_id,
        "capability_id": capability_id,
        "eval_gate_binding": binding.to_dict(),
        "feature_acceptance": {
            "capability_id": capability_id,
            "coverage": dict(coverage),
        },
        "acceptance_import": {
            "manifest_version": _text(manifest.get("version")) or _MANIFEST_VERSION,
            "gate_kind": "feature_acceptance",
        },
    }
    for key in ("required_metrics", "threshold_version", "metric_thresholds"):
        value = feature.get(key)
        if _has_metric_contract_value(value):
            metadata[key] = value
    return metadata


def _persisted_payload(record: EvalGateRecord, *, capability_id: str) -> dict[str, Any]:
    run_id = f"acceptance-preview:{record.gate_id}:{record.completed_at}"
    record_dict = record.to_dict()
    return {
        "gate_id": record.gate_id,
        "name": record.gate_id,
        "status": record.status,
        "required_for": [capability_id],
        "latest_run_id": run_id,
        "metrics": dict(record.metrics),
        "metadata": dict(record.metadata),
        "last_run": {
            "run_id": run_id,
            "suite": record.suite,
            "status": record.status,
            "metrics": dict(record.metrics),
            "metadata": dict(record.metadata),
            "evidence_path": record_dict.get("evidence_path"),
        },
    }


def _has_metric_contract_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping | Sequence) and not isinstance(value, str | bytes | bytearray):
        return len(value) > 0
    return True


def _validated_non_runtime_path(value: Path | str, *, label: str) -> Path:
    path = Path(value).expanduser().resolve()
    for root in _runtime_roots():
        if path == root or path.is_relative_to(root):
            raise ValueError(f"{label} must not be inside packaged runtime resources")
    return path


def _runtime_roots() -> tuple[Path, ...]:
    roots = {
        _PACKAGE_ROOT.resolve(),
        database_resources_path(),
        _skill_resource_root(),
    }
    dashboard_root = _as_path(_dashboard_resource_root())
    if dashboard_root is not None:
        roots.add(dashboard_root)
    return tuple(sorted(roots, key=str))


def database_resources_path() -> Path:
    return Path(str(database_resources())).resolve()


def _skill_resource_root() -> Path:
    bundled = _PACKAGE_ROOT / "skills" / "triple-hybrid-rag"
    if bundled.exists():
        return bundled.resolve()
    return (_PACKAGE_ROOT.parent.parent / "skills" / "triple-hybrid-rag").resolve()


def _as_path(value: Any) -> Path | None:
    try:
        return Path(str(value)).resolve()
    except (TypeError, OSError, ValueError):
        return None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


__all__ = [
    "FeatureAcceptanceImportResult",
    "import_acceptance_manifest",
    "publish_acceptance_manifest",
    "_validated_non_runtime_path",
]
