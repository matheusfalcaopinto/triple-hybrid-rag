"""CLI surface for evaluation harness execution.

This module is intentionally standalone so ``cli.py`` can wire it with a small
parser/dispatch change while preserving the existing command implementations.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation import harness
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    CAPABILITY_ID as GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    METRIC_THRESHOLDS as GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    REQUIRED_METRICS as GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS,
)
from triple_hybrid_rag.evaluation.graph_write_runtime import GraphWriteRuntimeEvalContext
from triple_hybrid_rag.evaluation.runtime_runner import RuntimeFeatureEvalContext
from triple_hybrid_rag.providers import config_with_profile_overrides

_REQUIRED_METRICS = ("ndcg@5", "mrr", "recall@10")
_PROVIDER_KINDS = ("embedding", "llm", "ocr", "reranker")
_PROVIDER_FIELD_BY_KIND = {
    "embedding": "rag_embed_provider",
    "llm": "rag_llm_provider",
    "ocr": "rag_ocr_provider",
    "reranker": "rag_rerank_provider",
}
_MODEL_FIELD_BY_KIND_PROVIDER = {
    ("embedding", "jina"): "jina_embed_model",
    ("embedding", "local"): "rag_embed_model",
    ("embedding", "ollama"): "rag_ollama_embed_model",
    ("llm", "anthropic"): "openai_model",
    ("llm", "local_vrag"): "local_vrag_llm_model",
    ("llm", "ollama"): "rag_ollama_model",
    ("llm", "openai"): "openai_model",
    ("reranker", "jina"): "jina_rerank_model",
    ("reranker", "local"): "rag_rerank_model",
}


class EvalPayload(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class EvalCommandResult:
    """Structured result returned by ``thr eval``."""

    payload: dict[str, Any]
    exit_code: int


RuntimeContextFactory = Callable[
    [argparse.Namespace, Mapping[str, Any]],
    RuntimeFeatureEvalContext | GraphWriteRuntimeEvalContext,
]
_CLI_RUNTIME_EVAL_PAYLOAD_SEALS: dict[int, tuple[Mapping[str, Any], str]] = {}


def register_eval_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the public ``thr eval`` parser surface."""

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run evaluation harness suites or explicit runtime candidate evaluations",
    )
    eval_parser.add_argument(
        "--suite",
        default="smoke",
        help="Evaluation suite name for fixture/local harness runs",
    )
    eval_parser.add_argument(
        "--no-network",
        action="store_true",
        help="Require the selected suite to run without network/provider calls",
    )
    eval_parser.add_argument(
        "--feature",
        default=None,
        help="Capability id for an explicit runtime candidate evaluation",
    )
    eval_parser.add_argument(
        "--runtime-context-factory",
        default=None,
        metavar="MODULE:CALLABLE",
        help=(
            "Factory returning RuntimeFeatureEvalContext. Required for feature/runtime "
            "candidate evaluation."
        ),
    )
    eval_parser.add_argument("--tenant", default="default", help="Tenant identifier")
    eval_parser.add_argument("--collection", default=None, help="Collection name")
    eval_parser.add_argument(
        "--candidate-provider",
        default=None,
        help="Explicit provider under evaluation; written into config overrides only",
    )
    eval_parser.add_argument(
        "--provider-kind",
        choices=sorted(_PROVIDER_KINDS),
        default="embedding",
        help="Provider kind affected by --candidate-provider/--candidate-model",
    )
    eval_parser.add_argument(
        "--candidate-model",
        default=None,
        help="Explicit model variant under evaluation for the selected provider kind",
    )
    eval_parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        metavar="KEY=JSON_VALUE",
        help="Additional local RAGConfig override; never written to disk or env",
    )
    eval_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write evaluation JSON payload to this path",
    )
    eval_parser.add_argument(
        "--acceptance-manifest",
        type=Path,
        default=None,
        help="Validate a feature-acceptance manifest without running providers",
    )
    eval_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Allowlisted root for acceptance runner/JUnit artifacts",
    )
    eval_parser.add_argument(
        "--persist-acceptance",
        action="store_true",
        help="Persist accepted feature-acceptance evidence to the configured local database",
    )
    eval_parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")


def run_eval_command(
    args: argparse.Namespace,
    *,
    stdout: Any = None,
    stderr: Any = None,
    runtime_context_loader: Callable[[str], RuntimeContextFactory] | None = None,
) -> int:
    """Execute a parsed ``thr eval`` command and return its process exit code."""

    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    runtime_context_loader = runtime_context_loader or _load_runtime_context_factory
    try:
        result = evaluate_from_args(args, runtime_context_loader=runtime_context_loader)
        _write_payload(result.payload, output=getattr(args, "output", None))
    except (OSError, ValueError, TypeError, ImportError, AttributeError) as exc:
        print(f"Evaluation failed: {exc}", file=stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(result.payload, indent=2, sort_keys=True), file=stdout)
    else:
        _print_human_summary(result.payload, file=stdout)
    return result.exit_code


def evaluate_from_args(
    args: argparse.Namespace,
    *,
    runtime_context_loader: Callable[[str], RuntimeContextFactory] | None = None,
) -> EvalCommandResult:
    """Run the requested evaluation mode and validate the returned artifact."""

    runtime_context_loader = runtime_context_loader or _load_runtime_context_factory
    overrides = _parse_config_overrides(getattr(args, "config_override", ()) or ())
    provider_overrides = _provider_overrides(args)
    config_overrides = {**overrides, **provider_overrides}
    _validate_config_override_keys(config_overrides)
    acceptance_manifest = getattr(args, "acceptance_manifest", None)
    artifact_root_arg = getattr(args, "artifact_root", None)
    persist_acceptance = bool(getattr(args, "persist_acceptance", False))
    if acceptance_manifest is None and (artifact_root_arg is not None or persist_acceptance):
        raise ValueError("--artifact-root/--persist-acceptance require --acceptance-manifest")
    if acceptance_manifest is not None:
        if getattr(args, "feature", None):
            raise ValueError("--acceptance-manifest cannot be combined with --feature")
        if config_overrides:
            raise ValueError("--acceptance-manifest does not accept candidate/config overrides")
        artifact_root = artifact_root_arg
        if artifact_root is None:
            raise ValueError("--acceptance-manifest requires --artifact-root")
        from triple_hybrid_rag.evaluation.feature_acceptance_import import (
            _validated_non_runtime_path,
            import_acceptance_manifest,
            publish_acceptance_manifest,
        )

        output = getattr(args, "output", None)
        if output is not None:
            _validated_non_runtime_path(output, label="acceptance output")
        config = RAGConfig()
        tenant_id = str(getattr(args, "tenant", "default") or "default")
        if getattr(args, "persist_acceptance", False):
            result = asyncio.run(
                _publish_acceptance_manifest_from_config(
                    acceptance_manifest,
                    artifact_root=artifact_root,
                    tenant_id=tenant_id,
                    config=config,
                    publisher=publish_acceptance_manifest,
                )
            )
        else:
            result = import_acceptance_manifest(
                acceptance_manifest,
                artifact_root=artifact_root,
                tenant_id=tenant_id,
                config=config,
            )
        payload = result.to_dict()
        _validate_acceptance_import_payload(payload)
        return EvalCommandResult(payload=payload, exit_code=0)

    feature_id = getattr(args, "feature", None)
    context_factory_path = getattr(args, "runtime_context_factory", None)
    if feature_id:
        if not context_factory_path:
            raise ValueError(
                "--feature requires --runtime-context-factory; smoke is not promotion evidence"
            )
        factory = runtime_context_loader(str(context_factory_path))
        context = factory(args, config_overrides)
        if context.capability_id != feature_id:
            raise ValueError("runtime context capability_id must match --feature")
        metrics = harness.run_feature_eval(feature_id, config_overrides, runtime_context=context)
        payload = {
            "command": "eval",
            "mode": "feature",
            "feature": feature_id,
            "tenant": context.tenant_id,
            "collection": context.collection,
            "config_overrides": _safe_config_override_summary(config_overrides),
            "pass": bool(metrics.get("pass")),
            "metrics": dict(metrics),
            "canonical_metrics": _canonical_metrics_for_feature(feature_id, metrics),
            "validation_tier": metrics.get("validation_tier"),
            "gate_eligible": bool(metrics.get("promotion_eligible")),
            "gate_records": [record.to_dict() for record in harness.published_eval_gates()],
        }
        if feature_id == GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID:
            _register_graph_write_cli_runtime_payload(payload)
    else:
        if config_overrides:
            raise ValueError(
                "candidate provider/config overrides require --feature runtime evaluation"
            )
        suite = str(getattr(args, "suite", "smoke") or "smoke")
        no_network = bool(getattr(args, "no_network", False))
        result = harness.run_eval_suite(suite, no_network=no_network)
        suite_payload = cast(EvalPayload, result).to_dict()
        payload = {
            "command": "eval",
            "mode": "suite",
            "suite": suite_payload.get("suite", suite),
            "tenant": getattr(args, "tenant", "default"),
            "collection": getattr(args, "collection", None),
            "pass": bool(suite_payload.get("pass")),
            "metrics": dict(cast(Mapping[str, Any], suite_payload.get("metrics", {}))),
            "validation_tier": _suite_validation_tier(suite, suite_payload),
            "gate_eligible": False,
            "sections": dict(cast(Mapping[str, Any], suite_payload.get("sections", {}))),
            "gate_records": list(cast(Sequence[Any], suite_payload.get("gate_records", ()))),
            "no_network": bool(suite_payload.get("no_network", no_network)),
            "generated_at": suite_payload.get("generated_at"),
        }
    _validate_eval_payload(payload)
    return EvalCommandResult(payload=payload, exit_code=0 if payload["pass"] is True else 1)


def _payload_digest(payload: Mapping[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _register_graph_write_cli_runtime_payload(payload: Mapping[str, Any]) -> None:
    _CLI_RUNTIME_EVAL_PAYLOAD_SEALS[id(payload)] = (payload, _payload_digest(payload))


def _validate_graph_write_cli_runtime_payload(
    payload: Mapping[str, Any], *, required: bool = True
) -> None:
    seal = _CLI_RUNTIME_EVAL_PAYLOAD_SEALS.pop(id(payload), None)
    if seal is None:
        if required:
            raise ValueError(
                "Passing graph-write CLI evaluation requires runtime context execution"
            )
        return
    sealed_payload, sealed_digest = seal
    if sealed_payload is not payload:
        raise ValueError("Passing graph-write CLI evaluation proof identity mismatch")
    if sealed_digest != _payload_digest(payload):
        raise ValueError("Passing graph-write CLI evaluation payload changed after execution")


def _validate_eval_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("pass") is not True and payload.get("pass") is not False:
        raise ValueError("Evaluation artifact must include explicit boolean pass")
    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("Evaluation artifact must include metrics")
    _validate_finite_numeric_metrics(metrics)
    if payload.get("mode") == "suite":
        if not payload.get("validation_tier"):
            raise ValueError("Suite evaluation artifact must identify validation_tier")
        return

    feature = str(payload.get("feature") or "")
    if feature == GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID:
        _validate_graph_write_eval_payload(metrics)
        _validate_graph_write_cli_runtime_payload(
            payload,
            required=payload.get("pass") is True or metrics.get("promotion_eligible") is True,
        )
    else:
        normalized_metrics = _exact_required_metrics(metrics)
        missing = [metric for metric in _REQUIRED_METRICS if metric not in normalized_metrics]
        if missing:
            raise ValueError(f"Evaluation artifact missing required metrics: {', '.join(missing)}")
        for metric in _REQUIRED_METRICS:
            _validate_quality_metric(metric, normalized_metrics[metric])
    if payload.get("mode") == "feature":
        if metrics.get("evaluation_mode") != "candidate_runtime":
            raise ValueError("Feature evaluation must use candidate runtime mode")
        if metrics.get("controlled_degradation_detected") is not True:
            raise ValueError("Feature evaluation requires controlled degradation evidence")
        if metrics.get("feature_exercised") is not True:
            raise ValueError("Feature evaluation requires exercised feature traces")
        if metrics.get("promotion_eligible") is True:
            if metrics.get("real_provider_validation") is not True:
                raise ValueError(
                    "Promotion-eligible feature evaluation requires real provider validation"
                )
            expected_tier = (
                "candidate_runtime_real_postgresql"
                if feature == GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID
                else "candidate_runtime_real_provider"
            )
            if metrics.get("validation_tier") != expected_tier:
                raise ValueError(
                    "Promotion-eligible feature evaluation requires real-provider tier"
                )


def _validate_finite_numeric_metrics(metrics: Mapping[str, Any]) -> None:
    for metric, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if not math.isfinite(float(value)):
            raise ValueError(f"Evaluation metric must be finite: {metric}")


def _validate_quality_metric(metric: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Evaluation metric must be numeric: {metric}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"Evaluation metric must be between 0 and 1: {metric}")


def _canonical_metrics_for_feature(feature_id: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    if feature_id == GRAPH_WRITE_SERIALIZATION_CAPABILITY_ID:
        return {
            metric: metrics[metric]
            for metric in GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS
            if metric in metrics
        }
    return _exact_required_metrics(metrics)


def _validate_graph_write_eval_payload(metrics: Mapping[str, Any]) -> None:
    required = metrics.get("required_metrics")
    if not isinstance(required, Sequence) or isinstance(required, str | bytes):
        raise ValueError("Graph-write evaluation artifact must include required_metrics")
    if {str(item) for item in required} != set(GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS):
        raise ValueError("Graph-write evaluation required_metrics do not match ID45 contract")
    missing = [
        metric for metric in GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS if metric not in metrics
    ]
    if missing:
        raise ValueError(
            f"Graph-write evaluation artifact missing required metrics: {', '.join(missing)}"
        )
    for metric in GRAPH_WRITE_SERIALIZATION_REQUIRED_METRICS:
        value = metrics[metric]
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"Graph-write evaluation metric must be numeric: {metric}")
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(
                f"Graph-write evaluation metric must be finite and non-negative: {metric}"
            )
        if metric != "p95_latency_ms" and not float(value).is_integer():
            raise ValueError(f"Graph-write evaluation count metric must be integral: {metric}")
    if metrics.get("pass") is True:
        for metric, threshold in GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS.items():
            max_value = threshold.get("max")
            if isinstance(max_value, int | float) and float(metrics[metric]) > float(max_value):
                raise ValueError(
                    f"Passing graph-write evaluation metric exceeds threshold: {metric}"
                )
        if metrics.get("restart_recovery_verified") is not True:
            raise ValueError(
                "Passing graph-write evaluation requires restart recovery verification"
            )
        if metrics.get("controlled_degradation_detected") is not True:
            raise ValueError("Passing graph-write evaluation requires controlled degradation")
        if metrics.get("feature_exercised") is not True:
            raise ValueError("Passing graph-write evaluation requires exercised feature")
        if metrics.get("real_provider_validation") is not True:
            raise ValueError("Passing graph-write evaluation requires real PostgreSQL validation")
        if metrics.get("provider_calls_counted") is not True:
            raise ValueError(
                "Passing graph-write evaluation requires provider-call boundary counting"
            )
        if metrics.get("validation_tier") != "candidate_runtime_real_postgresql":
            raise ValueError("Passing graph-write evaluation requires real PostgreSQL tier")


def _exact_required_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    aliases = {
        "ndcg@5": ("ndcg@5", "ndcg_at_5"),
        "mrr": ("mrr",),
        "recall@10": ("recall@10", "recall_at_10"),
    }
    for canonical, names in aliases.items():
        for name in names:
            if name in metrics:
                normalized[canonical] = metrics[name]
                break
    return normalized


def _suite_validation_tier(suite: str, payload: Mapping[str, Any]) -> str:
    metrics = payload.get("metrics")
    if isinstance(metrics, Mapping) and isinstance(metrics.get("validation_tier"), str):
        return str(metrics["validation_tier"])
    if suite == "smoke":
        return "smoke_fixture"
    return "suite_fixture"


def _parse_config_overrides(values: Sequence[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"Invalid --config-override {raw!r}; expected KEY=JSON_VALUE")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("Config override key cannot be empty")
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    return overrides


def _provider_overrides(args: argparse.Namespace) -> dict[str, Any]:
    provider = getattr(args, "candidate_provider", None)
    model = getattr(args, "candidate_model", None)
    if not provider and not model:
        return {}
    if model and not provider:
        raise ValueError("--candidate-model requires --candidate-provider")
    provider_kind = str(getattr(args, "provider_kind", "embedding"))
    selected_provider = str(provider).strip().lower()
    provider_field = _PROVIDER_FIELD_BY_KIND[provider_kind]
    base_config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    resolved_profile = {
        "provider_kind": provider_kind,
        "provider_name": selected_provider,
    }
    if model:
        resolved_profile["model"] = str(model)
    materialized = config_with_profile_overrides(base_config, provider_kind, resolved_profile)
    if getattr(materialized, provider_field) != selected_provider:
        raise ValueError(
            f"Provider override is not supported for kind={provider_kind!r} "
            f"provider={selected_provider!r}"
        )
    overrides: dict[str, Any] = {provider_field: selected_provider}
    if model:
        model_field = _MODEL_FIELD_BY_KIND_PROVIDER.get((provider_kind, selected_provider))
        if model_field is None:
            raise ValueError(
                f"Candidate model is not supported for kind={provider_kind!r} "
                f"provider={selected_provider!r}"
            )
        overrides[model_field] = getattr(materialized, model_field)
    return overrides


def _validate_config_override_keys(overrides: Mapping[str, Any]) -> None:
    valid_fields = set(RAGConfig.model_fields)
    unknown = sorted(key for key in overrides if key not in valid_fields)
    if unknown:
        raise ValueError(
            "Unknown RAGConfig override field(s): "
            + ", ".join(unknown)
            + "; check the current RAGConfig model_fields"
        )


def _safe_config_override_summary(overrides: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in overrides.items():
        lower_key = key.lower()
        if any(marker in lower_key for marker in ("key", "token", "secret", "password")):
            summary[key] = "[redacted]"
        else:
            summary[key] = value
    return summary


def _load_runtime_context_factory(path: str) -> RuntimeContextFactory:
    module_name, separator, attr_name = path.partition(":")
    if not separator or not module_name or not attr_name:
        raise ValueError("runtime context factory must use MODULE:CALLABLE")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr_name)
    if not callable(factory):
        raise TypeError("runtime context factory is not callable")
    return cast(RuntimeContextFactory, factory)


def _write_payload(payload: Mapping[str, Any], *, output: Path | None) -> None:
    if output is None:
        return
    if payload.get("mode") == "acceptance-import":
        _reject_packaged_runtime_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


async def _publish_acceptance_manifest_from_config(
    acceptance_manifest: Path,
    *,
    artifact_root: Path,
    tenant_id: str,
    config: RAGConfig,
    publisher: Callable[..., Any],
) -> Any:
    database_url = str(getattr(config, "database_url", "") or "").strip()
    if not database_url:
        raise ValueError("--persist-acceptance requires configured database_url")
    try:
        import asyncpg
    except ImportError as exc:  # pragma: no cover - dependency is present in normal runtime
        raise ImportError("--persist-acceptance requires asyncpg") from exc
    connection = await asyncpg.connect(database_url, timeout=5)
    try:
        return await publisher(
            connection,
            acceptance_manifest,
            artifact_root=artifact_root,
            tenant_id=tenant_id,
            config=config,
        )
    finally:
        await connection.close()


def _reject_packaged_runtime_output(output: Path) -> None:
    from triple_hybrid_rag.evaluation.feature_acceptance_import import (
        _validated_non_runtime_path,
    )

    _validated_non_runtime_path(output, label="acceptance output")


def _validate_acceptance_import_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("mode") != "acceptance-import":
        raise ValueError("Acceptance import payload must identify mode")
    if payload.get("pass") is not True:
        raise ValueError("Acceptance import payload must pass validation")
    if not str(payload.get("gate_id") or "").startswith("feature-acceptance."):
        raise ValueError("Acceptance import must use a feature-acceptance gate id")


def _print_human_summary(payload: Mapping[str, Any], *, file: Any) -> None:
    metrics = cast(Mapping[str, Any], payload["metrics"])
    print(
        "Evaluation "
        f"{payload.get('mode')} "
        f"{payload.get('feature') or payload.get('suite')}: "
        f"{'pass' if payload['pass'] else 'fail'} "
        f"(tier={payload.get('validation_tier', 'unknown')}, "
        f"gate_eligible={bool(payload.get('gate_eligible', False))})",
        file=file,
    )
    canonical = _exact_required_metrics(metrics)
    if all(metric in canonical for metric in _REQUIRED_METRICS):
        print(
            "Metrics: "
            f"ndcg@5={float(canonical['ndcg@5']):.4f} "
            f"mrr={float(canonical['mrr']):.4f} "
            f"recall@10={float(canonical['recall@10']):.4f}",
            file=file,
        )
        return
    shown = ", ".join(
        f"{key}={value}"
        for key, value in metrics.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    )
    print(f"Metrics: {shown}", file=file)


__all__ = [
    "EvalCommandResult",
    "evaluate_from_args",
    "register_eval_command",
    "run_eval_command",
]
