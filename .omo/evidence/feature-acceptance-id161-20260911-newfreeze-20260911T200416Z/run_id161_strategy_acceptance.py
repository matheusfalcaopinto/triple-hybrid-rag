#!/usr/bin/env python3
"""Trusted local acceptance runner for feature 161: pluggable_strategy_pattern.

This runner exercises the public library contract only. It uses deterministic
custom strategy implementations to prove the registry/router protocol, runtime
strategy swapping, explicit error paths, SearchResult field preservation, and
separate strategy/router contexts with explicit tenant kwargs propagation. It does
not prove production auth/RLS and does not call models, providers, storage, or
external network services.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.capabilities import feature_completion_records
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import build_eval_gate_binding
from triple_hybrid_rag.retrieval.strategies import RAGStrategyRouter, StrategyRegistry
from triple_hybrid_rag.types import Modality, SearchChannel, SearchResult

CAPABILITY_ID = "pluggable_strategy_pattern"
FEATURE_ID = 161
MANIFEST_VERSION = "feature-acceptance-manifest/v1"
RUNNER_VERSION = "feature-acceptance/v1"
SUITE = "id161_pluggable_strategy_acceptance"
DEFAULT_TENANT_A = "resume-a-resume-51d768ac8845"
DEFAULT_TENANT_B = "resume-b-resume-51d768ac8845"
DEFAULT_FIXTURE_JSON = Path(
    "/mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json"
)
TENANT_A = DEFAULT_TENANT_A
TENANT_B = DEFAULT_TENANT_B
CORPUS_ID = "id161-pluggable-strategy-synthetic-corpus"
CORPUS_REVISION = "20260911-local-contract-v3-candidate-config"
UV_CACHE_DIR = "/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache"
DB_URL_ENV = "THR_ACCEPTANCE_DB_URL"
DB_SCOPE = "127.0.0.1:55439/thr_completion"
COMMAND = ""


class DeterministicStrategy:
    """Small local implementation of the RAGStrategy protocol for acceptance proof."""

    def __init__(self, *, strategy_name: str, tenant_id: str, prefix: str, score: float) -> None:
        self.strategy_name = strategy_name
        self.tenant_id = tenant_id
        self.prefix = prefix
        self.score = score
        self.calls: list[dict[str, Any]] = []

    async def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        requested_tenant = kwargs.get("tenant_id")
        if requested_tenant != self.tenant_id:
            raise AssertionError(
                f"strategy {self.strategy_name} expected tenant {self.tenant_id}, "
                f"got {requested_tenant!r}"
            )
        collection = str(kwargs.get("collection") or "default")
        self.calls.append({"query": query, "kwargs": dict(kwargs)})
        stable_seed = f"{self.tenant_id}:{self.strategy_name}:{collection}:{query}"
        return [
            SearchResult(
                chunk_id=uuid5(NAMESPACE_URL, stable_seed + ":chunk"),
                occurrence_id=uuid5(NAMESPACE_URL, stable_seed + ":occurrence"),
                parent_id=uuid5(NAMESPACE_URL, stable_seed + ":parent"),
                document_id=uuid5(NAMESPACE_URL, stable_seed + ":document"),
                text=f"{self.prefix} result for {query}",
                page=1,
                modality=Modality.TEXT,
                lexical_score=self.score / 10,
                semantic_score=self.score / 5,
                graph_score=self.score / 20,
                rrf_score=self.score / 30,
                rerank_score=self.score / 2,
                final_score=self.score,
                source_channel=SearchChannel.SEMANTIC,
                title=f"{self.prefix} synthetic title",
                collection=collection,
                metadata={
                    "strategy": self.strategy_name,
                    "tenant_id": self.tenant_id,
                    "collection": collection,
                    "custom_implementation": True,
                    "quality_claim": "protocol_only_no_model_quality",
                },
            )
        ]


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    return str(value)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")


def _load_fixture(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in fixture: {path}")
    return data


def _rel(path: Path) -> str:
    return str(path.relative_to(Path.cwd()))


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return "unavailable"
    return result.stdout.strip()


def _current_feature_record() -> dict[str, Any]:
    matches = [
        record for record in feature_completion_records() if record.get("feature_id") == FEATURE_ID
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly one feature record for {FEATURE_ID}, got {len(matches)}"
        )
    record = dict(matches[0])
    assert record["capability_id"] == CAPABILITY_ID
    assert record.get("declared_interfaces") == ["library"]
    assert record.get("config_flag") in (None, "")
    assert record.get("flag") in (None, "")
    assert record.get("runtime_flags") == []
    requirements = record.get("acceptance_requirements") or {}
    assert requirements.get("runtime_flags") == []
    assert record.get("dependencies") == []
    storage_impact = record.get("storage_impact") or {}
    assert storage_impact.get("yes") is False
    assert storage_impact.get("tables") == []
    return record


def _candidate_config() -> RAGConfig:
    config = RAGConfig()
    if config.rag_strategy != "alpha":
        raise RuntimeError("Run and import ID161 with RAG_STRATEGY=alpha")
    return config


def _router_config(strategy_name: str) -> RAGConfig:
    """Derive explicit test variants from the same bound candidate config."""

    return _candidate_config().model_copy(update={"rag_strategy": strategy_name})


def _set_router_strategy(config: RAGConfig, strategy_name: str) -> bool:
    """Mutate the public rag_strategy field when supported by RAGConfig."""

    try:
        config.rag_strategy = strategy_name
    except Exception:
        return False
    return config.rag_strategy == strategy_name


def _artifact_payload(
    *,
    testcase: str,
    binding: dict[str, str],
    checks: list[dict[str, Any]],
    notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "version": RUNNER_VERSION,
        "testcase": testcase,
        "command": COMMAND,
        "result": "pass",
        "execution_returncode": 0,
        "checks": checks,
        "context": {
            "tenant_id": TENANT_A,
            "capability_id": CAPABILITY_ID,
            "command": COMMAND,
            "eval_gate_binding": binding,
            "publication_status": "draft_hold_pending_root_freeze",
        },
        "notes": notes or {},
    }


def _coverage_entry(
    *,
    case: str,
    artifact_path: str,
    artifact_sha256: str,
    binding: dict[str, str],
) -> dict[str, Any]:
    return {
        "case": case,
        "result": "pass",
        "command": COMMAND,
        "testcase": f"{SUITE}::{case}",
        "artifact_path": artifact_path,
        "artifact_sha256": artifact_sha256,
        "capability_id": CAPABILITY_ID,
        "eval_gate_binding": binding,
    }


def _assert_result_fields(
    result: SearchResult, *, expected_strategy: str, expected_tenant: str
) -> None:
    assert result.chunk_id is not None
    assert result.occurrence_id is not None
    assert result.parent_id is not None
    assert result.document_id is not None
    assert result.text
    assert result.page == 1
    assert result.modality is Modality.TEXT
    assert result.source_channel is SearchChannel.SEMANTIC
    assert result.final_score > 0
    assert result.rerank_score is not None
    assert result.collection
    assert result.metadata["strategy"] == expected_strategy
    assert result.metadata["tenant_id"] == expected_tenant
    assert result.metadata["custom_implementation"] is True


async def _case_valid_input() -> list[dict[str, Any]]:
    alpha = DeterministicStrategy(
        strategy_name="alpha_strategy", tenant_id=TENANT_A, prefix="alpha", score=0.91
    )
    beta = DeterministicStrategy(
        strategy_name="beta_strategy", tenant_id=TENANT_A, prefix="beta", score=0.82
    )
    registry = StrategyRegistry()
    registry.register("alpha", alpha)
    registry.register("beta", beta)

    router_config = _router_config("alpha")
    router = RAGStrategyRouter(config=router_config, registry=registry)
    alpha_results = await router.retrieve(
        "strategy protocol", tenant_id=TENANT_A, collection="library-contract"
    )
    _assert_result_fields(
        alpha_results[0], expected_strategy="alpha_strategy", expected_tenant=TENANT_A
    )

    config_mutated = _set_router_strategy(router_config, "beta")
    if not config_mutated:
        router_config = _router_config("beta")
        router = RAGStrategyRouter(config=router_config, registry=registry)
    beta_results = await router.retrieve(
        "strategy protocol", tenant_id=TENANT_A, collection="library-contract"
    )
    _assert_result_fields(
        beta_results[0], expected_strategy="beta_strategy", expected_tenant=TENANT_A
    )

    assert router.current_strategy_name == "beta"
    assert registry.list_names() == ["alpha", "beta"]
    assert alpha_results[0].text != beta_results[0].text
    assert alpha.calls[0]["kwargs"]["collection"] == "library-contract"
    assert beta.calls[0]["kwargs"]["tenant_id"] == TENANT_A
    return [
        {"name": "registered_two_strategies", "passed": True, "observed": registry.list_names()},
        {"name": "selected_configured_strategy", "passed": True, "observed": "alpha"},
        {
            "name": "swapped_strategy_at_runtime",
            "passed": True,
            "observed": {
                "strategy": router.current_strategy_name,
                "public_config_mutated": config_mutated,
            },
        },
        {
            "name": "search_result_fields_preserved",
            "passed": True,
            "observed": asdict(beta_results[0]),
        },
        {"name": "kwargs_forwarded", "passed": True, "observed": beta.calls[0]["kwargs"]},
    ]


async def _case_invalid_input() -> list[dict[str, Any]]:
    registry = StrategyRegistry()
    registry.register(
        "alpha",
        DeterministicStrategy(
            strategy_name="alpha_strategy", tenant_id=TENANT_A, prefix="alpha", score=0.9
        ),
    )
    duplicate_error = ""
    unknown_error = ""
    try:
        registry.register(
            "alpha",
            DeterministicStrategy(
                strategy_name="duplicate_strategy", tenant_id=TENANT_A, prefix="dup", score=0.1
            ),
        )
    except ValueError as exc:
        duplicate_error = str(exc)
    router = RAGStrategyRouter(config=_router_config("missing"), registry=registry)
    try:
        await router.retrieve("missing strategy", tenant_id=TENANT_A)
    except KeyError as exc:
        unknown_error = str(exc)
    assert "already registered" in duplicate_error
    assert "not found" in unknown_error
    assert "alpha" in unknown_error
    return [
        {"name": "duplicate_strategy_rejected", "passed": True, "observed": duplicate_error},
        {"name": "unknown_strategy_rejected", "passed": True, "observed": unknown_error},
    ]


async def _case_tenant_a_b() -> list[dict[str, Any]]:
    registry_a = StrategyRegistry()
    registry_b = StrategyRegistry()
    strategy_a = DeterministicStrategy(
        strategy_name="tenant_a_strategy", tenant_id=TENANT_A, prefix="tenant-a", score=0.71
    )
    strategy_b = DeterministicStrategy(
        strategy_name="tenant_b_strategy", tenant_id=TENANT_B, prefix="tenant-b", score=0.72
    )
    registry_a.register("alpha", strategy_a)
    registry_b.register("alpha", strategy_b)
    router_a = RAGStrategyRouter(config=_router_config("alpha"), registry=registry_a)
    router_b = RAGStrategyRouter(config=_router_config("alpha"), registry=registry_b)

    result_a = (await router_a.retrieve("isolated query", tenant_id=TENANT_A, collection="a-only"))[
        0
    ]
    result_b = (await router_b.retrieve("isolated query", tenant_id=TENANT_B, collection="b-only"))[
        0
    ]
    _assert_result_fields(result_a, expected_strategy="tenant_a_strategy", expected_tenant=TENANT_A)
    _assert_result_fields(result_b, expected_strategy="tenant_b_strategy", expected_tenant=TENANT_B)
    assert result_a.document_id != result_b.document_id
    assert result_a.collection == "a-only"
    assert result_b.collection == "b-only"
    tenant_mismatch_error = ""
    try:
        await router_a.retrieve("wrong tenant", tenant_id=TENANT_B, collection="a-only")
    except AssertionError as exc:
        tenant_mismatch_error = str(exc)
    assert TENANT_A in tenant_mismatch_error and TENANT_B in tenant_mismatch_error
    return [
        {"name": "tenant_a_router_context_isolated", "passed": True, "observed": asdict(result_a)},
        {"name": "tenant_b_router_context_isolated", "passed": True, "observed": asdict(result_b)},
        {"name": "custom_strategy_tenant_guard_error_propagated", "passed": True, "observed": tenant_mismatch_error},
    ]


async def _run_cases() -> dict[str, list[dict[str, Any]]]:
    return {
        "valid_input": await _case_valid_input(),
        "invalid_input": await _case_invalid_input(),
        "tenant_a_b": await _case_tenant_a_b(),
    }


def _prepare_corpus(artifact_root: Path) -> Path:
    corpus_dir = artifact_root / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    (corpus_dir / "strategy-contract.txt").write_text(
        "Synthetic local corpus for ID161 pluggable strategy acceptance.\n"
        "No user data, providers, storage, or network services are used.\n",
        encoding="utf-8",
    )
    return corpus_dir


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--tenant-id", default="")
    parser.add_argument("--tenant-b", default="")
    parser.add_argument("--fixture-json", type=Path, default=DEFAULT_FIXTURE_JSON)
    parser.add_argument("--database-url-env", default=DB_URL_ENV)
    args = parser.parse_args()
    artifact_root = args.artifact_root.resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)

    fixture = _load_fixture(args.fixture_json)
    tenant_a = args.tenant_id or str(fixture.get("tenant_a") or DEFAULT_TENANT_A)
    tenant_b = args.tenant_b or str(fixture.get("tenant_b") or DEFAULT_TENANT_B)
    global TENANT_A, TENANT_B, COMMAND
    TENANT_A = tenant_a
    TENANT_B = tenant_b
    COMMAND = (
        f'DATABASE_URL="${args.database_url_env}" RAG_STRATEGY=alpha '
        f"UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync python "
        f"{_rel(Path(__file__).resolve())} --artifact-root {_rel(artifact_root)} "
        f"--tenant-id {tenant_a} --tenant-b {tenant_b} --fixture-json {args.fixture_json}"
    )

    feature = _current_feature_record()
    corpus_dir = _prepare_corpus(artifact_root)
    config = _candidate_config()
    binding = build_eval_gate_binding(
        config=config,
        tenant_id=TENANT_A,
        corpus_id=CORPUS_ID,
        corpus_revision=CORPUS_REVISION,
        corpus_dir=corpus_dir,
    ).to_dict()
    cases = await _run_cases()

    coverage: dict[str, list[dict[str, Any]]] = {"library": []}
    artifacts_dir = artifact_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for case_name, checks in cases.items():
        artifact_rel = f"artifacts/{case_name}.json"
        artifact_path = artifact_root / artifact_rel
        payload = _artifact_payload(
            testcase=f"{SUITE}::{case_name}",
            binding=binding,
            checks=checks,
            notes={
                "custom_strategy_implementations": True,
                "model_inference": False,
                "external_network": False,
                "storage": False,
                "production_auth_or_rls_proof": False,
                "bound_candidate_strategy": "alpha",
                "intentional_case_variants": {
                    "valid_input": "alpha then beta via public config mutation",
                    "invalid_input": "missing strategy for explicit error",
                    "tenant_a_b": "alpha in separate caller registries",
                },
            },
        )
        _write_json(artifact_path, payload)
        coverage["library"].append(
            _coverage_entry(
                case=case_name,
                artifact_path=artifact_rel,
                artifact_sha256=_sha256(artifact_path),
                binding=binding,
            )
        )

    completed_at = datetime.now(UTC).isoformat()
    manifest = {
        "version": MANIFEST_VERSION,
        "feature_id": FEATURE_ID,
        "capability_id": CAPABILITY_ID,
        "tenant_id": TENANT_A,
        "suite": SUITE,
        "completed_at": completed_at,
        "command": COMMAND,
        "metrics": {"pass": True},
        "corpus": {
            "id": CORPUS_ID,
            "revision": CORPUS_REVISION,
            "path": str(corpus_dir),
        },
        "coverage": coverage,
        "observed_binding": binding,
        "feature_record_snapshot": feature,
        "scope": {
            "library_only": True,
            "flags": [],
            "dependencies": [],
            "storage": False,
            "custom_implementations": "deterministic protocol test strategies",
            "tenant_case_claim": "strategy-context isolation, kwargs forwarding, and propagation of a custom tenant guard only; no production auth/RLS proof",
            "quality_claim": "strategy protocol acceptance only; no model/provider quality claimed",
        },
        "source_revision": {"git_head": _git_commit()},
        "metadata": {
            "database_scope_for_authorized_publication": DB_SCOPE,
            "database_url_env": args.database_url_env,
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "tenant_b": TENANT_B,
        },
    }
    manifest["draft_status"] = "hold_pending_root_freeze"
    manifest_path = artifact_root / "manifest.draft.json"
    manifest["evidence_path"] = str(manifest_path)
    _write_json(manifest_path, manifest)
    summary = {
        "status": "draft_prepared_without_publishing",
        "feature_id": FEATURE_ID,
        "capability_id": CAPABILITY_ID,
        "tenant_id": TENANT_A,
        "binding": binding,
        "manifest": str(manifest_path),
        "artifacts": sorted(
            str(path.relative_to(artifact_root)) for path in artifacts_dir.glob("*.json")
        ),
        "scope_note": (
            "Named production strategy wrappers are separate feature surfaces; "
            "this runner proves the custom RAGStrategy protocol, registry, router, "
            "runtime swapping, error handling, SearchResult preservation, and kwargs propagation only."
        ),
    }
    _write_json(artifact_root / "summary.json", summary)

    manifest_rel = _rel(manifest_path)
    root_rel = _rel(artifact_root)
    _write_json(
        artifact_root / "reexecution-command.json",
        {
            "status": "draft_hold_pending_root_freeze",
            "freeze_required_before_formal_reexecution": True,
            "publication_requires_explicit_root_authorization": True,
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "tenant_a": TENANT_A,
            "tenant_b": TENANT_B,
            "database_scope": DB_SCOPE,
            "database_url_env": args.database_url_env,
            "generate_manifest_draft": COMMAND,
            "validate_cli_dry_run_no_db_write": (
                f'RAG_STRATEGY=alpha DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} '
                f"uv run --no-sync thr eval --acceptance-manifest {manifest_rel} "
                f"--artifact-root {root_rel} --tenant {TENANT_A} --json "
                f"--output {root_rel}/import-validation.json"
            ),
            "publish_after_authorization": (
                f'RAG_STRATEGY=alpha DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} '
                f"uv run --no-sync thr eval --acceptance-manifest {manifest_rel} "
                f"--artifact-root {root_rel} --tenant {TENANT_A} --persist-acceptance --json "
                f"--output {root_rel}/publish-result.json"
            ),
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
