"""Command-line interface for Triple-Hybrid-RAG."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

from triple_hybrid_rag import RAG, get_settings
from triple_hybrid_rag.agents.bias_system import BiasTracker
from triple_hybrid_rag.agents.orchestration_loop import AutonomousOrchestrationLoop
from triple_hybrid_rag.code_source_scanner import scan_local_code_source
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.model_swap import (
    ModelPreflightError,
    ModelSwapDisabledError,
    ModelSwapManager,
)
from triple_hybrid_rag.governance import (
    GOVERNANCE_COMMANDS,
    GovernanceFinding,
    GovernanceReport,
    exit_code_for_report,
    render_governance_human,
    render_governance_json,
)
from triple_hybrid_rag.graph.investigation_queue import AsyncAuditInvestigationQueue
from triple_hybrid_rag.infrastructure.docker_runtime import (
    DockerRuntimeOperationError,
    get_docker_runtime_manager,
)
from triple_hybrid_rag.ingestion import service as ingestion_service
from triple_hybrid_rag.migrations import database_resources
from triple_hybrid_rag.policy import budget_report
from triple_hybrid_rag.rollback import RollbackManager, RollbackRejectedError

_interrupted = False
MIGRATION_BASELINE_SCHEMA_PATH = database_resources().joinpath("schema.sql")
_MIGRATION_BASELINE_REQUIRED_TABLES = (
    "rag_documents",
    "rag_parent_chunks",
    "rag_child_chunks",
    "rag_evidence_links",
    "rag_candidate_facts",
    "rag_claims",
    "rag_claim_links",
    "rag_claim_chains",
    "rag_query_traces",
    "rag_answer_citations",
    "rag_audit_events",
)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(cast(Any, value)) if not isinstance(value, type) else value
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value


def _first_present_score(*scores: float | None) -> float | None:
    for score in scores:
        if score is not None:
            return float(score)
    return None


def _build_parser() -> argparse.ArgumentParser:
    from triple_hybrid_rag.cli_dag import register_dag_commands
    from triple_hybrid_rag.cli_evaluation import register_eval_command
    from triple_hybrid_rag.cli_feedback import register_feedback_commands
    from triple_hybrid_rag.cli_graph import register_graph_commands
    from triple_hybrid_rag.cli_operations import register_operations_commands
    from triple_hybrid_rag.cli_quality import register_quality_commands
    from triple_hybrid_rag.cli_workflows import register_workflow_commands

    parser = argparse.ArgumentParser(description="Triple-Hybrid-RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_dag_commands(subparsers)
    register_eval_command(subparsers)
    register_feedback_commands(subparsers)
    register_graph_commands(subparsers)
    register_operations_commands(subparsers)
    register_quality_commands(subparsers)
    register_workflow_commands(subparsers)

    skill = subparsers.add_parser("skill", help="Print the bundled Hermes-compatible agent skill")
    skill.add_argument("--output", type=Path, help="Write a new SKILL.md file without overwriting")

    ingest = subparsers.add_parser("ingest", help="Ingest a document")
    ingest.add_argument("file", type=str, help="Path to a .txt or .md file")
    ingest.add_argument("--tenant", default="default", help="Tenant identifier")
    ingest.add_argument("--collection", default="general", help="Collection name")
    ingest.add_argument("--title", default=None, help="Document title")
    ingest.add_argument(
        "--ocr-mode",
        choices=["qwen", "deepseek", "off", "auto"],
        default=None,
        help="OCR mode: qwen (Qwen3-VL), deepseek (DeepSeek OCR), off (no OCR), auto (system decides)",
    )
    ingest.add_argument(
        "--ocr-backend",
        choices=["local_vrag", "lighton", "nemotron", "glm", "auto"],
        default=None,
        help="OCR backend using the configured OCR endpoint and model; --ocr-mode off disables OCR",
    )
    ingest.add_argument("--code-aware", action="store_true", help="Run local code-aware ingestion")
    from triple_hybrid_rag.cli_ingestion import add_table_aware_ingest_arguments

    add_table_aware_ingest_arguments(ingest)

    retrieve = subparsers.add_parser("retrieve", help="Run a retrieval query")
    retrieve.add_argument("query", type=str, help="User query")
    retrieve.add_argument("--tenant", default="default", help="Tenant identifier")
    retrieve.add_argument("--collection", default=None, help="Collection name")
    retrieve.add_argument("--top-k", type=int, default=None, help="Number of results")

    feed_ingest = subparsers.add_parser("feed-ingest", help="Ingest configured external feeds")
    feed_ingest.add_argument("--tenant", default="default", help="Tenant identifier")
    feed_ingest.add_argument(
        "--rss-url", action="append", default=[], help="RSS feed URL to ingest"
    )
    feed_ingest.add_argument("--gdelt-query", default="", help="GDELT query label for cursor scope")
    feed_ingest.add_argument(
        "--bluesky-topic", action="append", default=[], help="Bluesky topic filter"
    )
    feed_ingest.add_argument("--markets-query", default="", help="Prediction markets query")
    feed_ingest.add_argument(
        "--markets-source", default="all", help="Prediction markets source filter"
    )
    feed_ingest.add_argument(
        "--markets-limit", type=int, default=20, help="Prediction markets result limit"
    )
    feed_ingest.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    rollback = subparsers.add_parser("rollback", help="Compute disable-only feature rollback")
    rollback.add_argument("feature_id", type=str, help="Capability feature id to disable")
    rollback.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    db_migrate = subparsers.add_parser("db-migrate", help="Database migration utilities")
    migration_mode = db_migrate.add_mutually_exclusive_group()
    migration_mode.add_argument(
        "--check",
        action="store_true",
        help="Read-only migration baseline drift check",
    )
    migration_mode.add_argument(
        "--status", action="store_true", help="Read applied versions and checksums"
    )
    migration_mode.add_argument(
        "--apply", action="store_true", help="Explicitly apply pending migrations"
    )
    db_migrate.add_argument("--target", type=int, help="Highest migration version to apply")
    db_migrate.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    admin_bootstrap = subparsers.add_parser(
        "admin-bootstrap",
        help="Create the first admin user with an explicit identity-admin DSN",
    )
    admin_bootstrap.add_argument("--email", required=True, help="Admin email address")
    admin_bootstrap.add_argument("--display-name", default=None, help="Admin display name")
    admin_bootstrap.add_argument("--tenant", default="default", help="Initial tenant id")
    admin_bootstrap.add_argument(
        "--tenant-display-name",
        default=None,
        help="Initial tenant display name",
    )
    admin_bootstrap.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read the admin password from standard input instead of an interactive prompt",
    )
    admin_bootstrap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    for command in GOVERNANCE_COMMANDS:
        governance = subparsers.add_parser(
            command, help=f"Run read-only {command} governance check"
        )
        governance.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
        governance.add_argument("--tenant", default="default", help="Tenant identifier")
        governance.add_argument("--collection", default=None, help="Collection name")
        governance.add_argument("--strict", action="store_true", help="Fail on warnings")
        governance.add_argument(
            "--fail-on",
            choices=["warning", "error"],
            default="error",
            help="Minimum finding severity that exits non-zero",
        )
        if command == "doctor":
            governance.add_argument(
                "--no-db",
                action="store_true",
                help="Skip database readiness checks",
            )
            governance.add_argument(
                "--probe",
                action="store_true",
                help="Probe configured local provider endpoints",
            )
        if command == "export-wiki":
            governance.add_argument(
                "--format",
                choices=["markdown", "json", "zip"],
                default="markdown",
                help="Export bundle format",
            )
            governance.add_argument(
                "--output", default=None, help="Output directory or archive path"
            )

    agent_report = subparsers.add_parser(
        "agent-report", help="Show deterministic agent bias report"
    )
    agent_report.add_argument("agent_id", type=str)
    agent_report.add_argument("--json", action="store_true")

    budget = subparsers.add_parser("budget-report", help="Summarize budget audit snapshots")
    budget.add_argument("--audit-path", required=True)
    budget.add_argument("--limit", type=int, default=100)
    budget.add_argument("--json", action="store_true")

    workers = subparsers.add_parser("workers", help="Worker runtime controls")
    worker_subparsers = workers.add_subparsers(dest="worker_command", required=True)
    for command in ("status", "drain", "resume"):
        worker_command = worker_subparsers.add_parser(command)
        worker_command.add_argument("--role", default=None, help="Worker role to target")
        worker_command.add_argument("--json", action="store_true")

    model = subparsers.add_parser("model", help="Model variant status and gated swap controls")
    model_subparsers = model.add_subparsers(dest="model_command", required=True)
    model_status = model_subparsers.add_parser("status")
    model_status.add_argument("--json", action="store_true")
    model_swap = model_subparsers.add_parser("swap")
    model_swap.add_argument("target_model", nargs="?")
    model_swap.add_argument("--from-model", default=None)
    model_swap.add_argument("--to-model", default=None)
    model_swap.add_argument("--json", action="store_true")

    loop = subparsers.add_parser("loop", help="Autonomous loop status and bounded start")
    loop_subparsers = loop.add_subparsers(dest="loop_command", required=True)
    loop_status = loop_subparsers.add_parser("status")
    loop_status.add_argument("--json", action="store_true")
    loop_start = loop_subparsers.add_parser("start")
    loop_start.add_argument("--max-iterations", type=int, default=1)
    loop_start.add_argument("--json", action="store_true")

    investigate = subparsers.add_parser("investigate-next", help="Inspect next investigation item")
    investigate.add_argument("--tenant", default="default")
    investigate.add_argument("--json", action="store_true")

    investigate_legacy = subparsers.add_parser("investigate", help="Inspect investigation queue")
    investigate_legacy.add_argument("--next", action="store_true", dest="next_item")
    investigate_legacy.add_argument("--tenant", default="default")
    investigate_legacy.add_argument("--json", action="store_true")

    export = subparsers.add_parser("export", help="Export artifacts")
    export_subparsers = export.add_subparsers(dest="export_command", required=True)
    export_wiki = export_subparsers.add_parser("wiki", help="Export wiki bundle")
    export_wiki.add_argument("--tenant", default="default")
    export_wiki.add_argument("--collection", default=None)
    export_wiki.add_argument("--output", default=None)
    export_wiki.add_argument("--format", choices=["markdown", "json", "zip"], default="markdown")

    from triple_hybrid_rag.cli_vault import register_vault_commands

    register_vault_commands(subparsers, export_subparsers)

    for command in ("code-ingest", "ingest-code"):
        code_ingest = subparsers.add_parser(
            command, help="Scan local code source without persistence"
        )
        code_ingest.add_argument("path", type=str)
        code_ingest.add_argument("--source-root-id", default="repo")
        code_ingest.add_argument("--scan-only", action="store_true", default=True)
        code_ingest.add_argument("--json", action="store_true")

    return parser


async def _run_ingest(args: argparse.Namespace) -> None:
    from triple_hybrid_rag.cli_ingestion import table_aware_options_from_args

    settings = RAGConfig() if getattr(args, "code_aware", False) else get_settings()
    table_options = table_aware_options_from_args(args)
    overrides: dict[str, Any] = table_options.config_overrides()
    if args.ocr_mode:
        overrides["rag_ocr_mode"] = args.ocr_mode
    if getattr(args, "ocr_backend", None) is not None:
        overrides["rag_ocr_backend"] = args.ocr_backend
    settings = settings.model_copy(update=overrides)

    if getattr(args, "code_aware", False):
        _refuse_code_aware_unless_enabled(settings)
        from triple_hybrid_rag.ingestion.code_aware import (
            CodeAwareIngestionRequest,
            CodeAwareIngestor,
        )

        pool = None
        try:
            import asyncpg

            from triple_hybrid_rag.tenant import TenantScopedPool

            ingestor = CodeAwareIngestor(settings)
            code_result = ingestor.ingest_local(
                CodeAwareIngestionRequest(
                    source_path=args.file,
                    tenant_id=args.tenant,
                    source_root_id=args.collection,
                    config=settings,
                )
            )
            pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=2)
            persisted = await ingestor.persist_result(
                code_result,
                pool=TenantScopedPool(pool, args.tenant),
                tenant_id=args.tenant,
                collection=args.collection,
                source_root_id=args.collection,
            )
            print(
                "Code-aware ingestion complete "
                f"tenant={args.tenant} source_root_id={args.collection} "
                + json.dumps(
                    {**code_result.to_public_dict(), "persistence": persisted.to_public_dict()},
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"command": "ingest", "status": "failed", "error_type": type(exc).__name__}
                )
            )
            raise SystemExit(1) from None
        finally:
            if pool is not None:
                await pool.close()
        return

    service = ingestion_service.CanonicalIngestionService(
        tenant_id=args.tenant,
        collection=args.collection,
        config=settings,
    )
    try:
        service_result: ingestion_service.IngestionServiceResult = await service.ingest_file(
            ingestion_service.IngestionServiceRequest(
                file_path=Path(args.file).expanduser().resolve(),
                tenant_id=args.tenant,
                collection=args.collection,
                title=args.title,
                source_metadata=table_options.source_metadata(),
            )
        )
        print(json.dumps(_jsonable(service_result), default=str, indent=2))
        if not service_result.success:
            raise SystemExit(1)
    finally:
        await service.close()


async def _run_feed_ingest(args: argparse.Namespace) -> None:
    asyncpg_module = __import__("asyncpg")
    from triple_hybrid_rag.ingestion.feed_coordinator import FeedCoordinator
    from triple_hybrid_rag.tenant import TenantScopedPool

    settings = get_settings()
    pool = await asyncpg_module.create_pool(
        settings.database_url,
        min_size=1,
        max_size=max(1, int(getattr(settings, "database_pool_size", 1))),
    )
    coordinator: FeedCoordinator | None = None
    try:
        coordinator = FeedCoordinator(
            config=settings,
            feed_urls=list(getattr(args, "rss_url", []) or []),
            gdelt_query=args.gdelt_query,
            bluesky_topics=tuple(getattr(args, "bluesky_topic", []) or ()),
            markets_query=args.markets_query,
            markets_source=args.markets_source,
            markets_limit=args.markets_limit,
            tenant_id=args.tenant,
            pool=TenantScopedPool(pool, args.tenant),
        )
        results = await coordinator.ingest_all()
        errors = [result for result in results if result.status == "error" or result.items_failed]
        status = (
            "error"
            if errors
            else ("pass" if any(result.status == "success" for result in results) else "skipped")
        )
        payload = {
            "command": "feed-ingest",
            "status": status,
            "tenant_id": args.tenant,
            "state_repository": type(coordinator._state).__name__,
            "results": results,
        }
        _emit(payload, json_output=args.json)
        if errors:
            raise SystemExit(1)
    finally:
        try:
            if coordinator is not None:
                await coordinator.close()
        finally:
            await pool.close()


async def _run_retrieve(args: argparse.Namespace) -> None:
    rag = RAG(get_settings())
    try:
        result = await rag.retrieve(
            query=args.query,
            tenant_id=args.tenant,
            collection=args.collection,
            top_k=args.top_k,
        )
        payload = {
            "query": result.query,
            "results": [
                {
                    "id": str(r.chunk_id),
                    "document_id": str(r.document_id),
                    "occurrence_id": str(r.occurrence_id) if r.occurrence_id else None,
                    "parent_id": str(r.parent_id),
                    "score": _first_present_score(r.rerank_score, r.final_score, r.rrf_score),
                    "text": r.text,
                }
                for r in result.results
            ],
            "metadata": result.metadata,
        }
        print(json.dumps(payload, default=str, indent=2))
    finally:
        await rag.close()


def _run_rollback(args: argparse.Namespace) -> None:
    manager = RollbackManager(get_settings())
    try:
        result = manager.rollback_feature(args.feature_id)
    except RollbackRejectedError as exc:
        payload = {
            "command": "rollback",
            "status": "rejected",
            "feature_id": args.feature_id,
            "message": str(exc),
        }
        print(json.dumps(payload, default=str, indent=2))
        raise SystemExit(2) from exc

    payload = {
        "command": "rollback",
        "status": "pass",
        **result.to_dict(),
    }
    print(json.dumps(payload, default=str, indent=2))


def _run_db_migrate(args: argparse.Namespace) -> None:
    if getattr(args, "target", None) is not None and not getattr(args, "apply", False):
        raise SystemExit("--target requires --apply")
    if getattr(args, "status", False) or getattr(args, "apply", False):
        from triple_hybrid_rag.migrations import run_migrations

        try:
            migrations = asyncio.run(
                run_migrations(get_settings().database_url, apply=args.apply, target=args.target)
            )
        except Exception as exc:
            # Connection strings may contain credentials. Never print exception values.
            print(
                json.dumps(
                    {"command": "db-migrate", "status": "fail", "error_type": type(exc).__name__}
                )
            )
            raise SystemExit(1) from None
        print(
            json.dumps(
                {
                    "command": "db-migrate",
                    "status": "pass",
                    "read_only": not args.apply,
                    "migrations": migrations,
                },
                indent=2,
            )
        )
        return
    if not args.check:
        raise SystemExit(2)

    findings = _check_migration_baseline_schema(MIGRATION_BASELINE_SCHEMA_PATH)
    passed = not findings
    payload = {
        "command": "db-migrate",
        "status": "pass" if passed else "fail",
        "summary": {
            "passed": passed,
            "finding_count": len(findings),
        },
        "findings": findings,
        "metadata": {
            "read_only": True,
            "check_scope": "migration_baseline",
            "schema_path": str(MIGRATION_BASELINE_SCHEMA_PATH),
        },
    }
    print(json.dumps(payload, default=str, indent=2))
    raise SystemExit(0 if passed else 1)


async def _run_admin_bootstrap(args: argparse.Namespace) -> None:
    from triple_hybrid_rag.auth.bootstrap import (
        AdminBootstrapRequest,
        bootstrap_admin_user_from_dsn,
        bootstrap_result_to_dict,
        resolve_identity_database_url,
    )

    password = (
        sys.stdin.readline().rstrip("\n")
        if args.password_stdin
        else getpass.getpass("Admin password: ")
    )
    request = AdminBootstrapRequest(
        email=args.email,
        password=password,
        display_name=args.display_name,
        tenant_id=args.tenant,
        tenant_display_name=args.tenant_display_name,
    )
    try:
        result = await bootstrap_admin_user_from_dsn(resolve_identity_database_url(), request)
    except (RuntimeError, ValueError) as exc:
        print(f"admin-bootstrap failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    _emit(
        {"command": "admin-bootstrap", "status": "pass", **bootstrap_result_to_dict(result)},
        json_output=args.json,
    )


def _refuse_code_aware_unless_enabled(config: Any) -> None:
    from triple_hybrid_rag.ingestion.code_aware import is_code_aware_enabled

    if is_code_aware_enabled(config):
        return
    print(
        "Code-aware ingestion requires RAG_CODE_INGESTION_ENABLED=true and "
        "RAG_CODE_INGESTION_MODE=code.",
        file=sys.stderr,
    )
    raise SystemExit(2)


async def _run_export_wiki(args: argparse.Namespace) -> None:
    from triple_hybrid_rag.export import WikiExportService

    service = WikiExportService()
    bundle = await service.export(tenant_id=args.tenant, collection=args.collection)
    if args.output:
        output = Path(args.output)
        bundle.write_to_directory(output, format=args.format)
    print(
        json.dumps(
            {
                "tenant_id": bundle.tenant_id,
                "collection": bundle.collection,
                "generated_at": bundle.generated_at,
                "content_hash": bundle.content_hash,
                "manifest_hash": bundle.manifest_hash,
                "file_count": len(bundle.files),
            },
            default=str,
            indent=2,
        )
    )


def _run_governance(args: argparse.Namespace) -> None:
    import triple_hybrid_rag.governance as governance_module

    try:
        report = governance_module.run_governance_command(
            args.command,
            tenant=args.tenant,
            collection=args.collection,
            no_db=getattr(args, "no_db", False),
            probe=getattr(args, "probe", False),
            output=getattr(args, "output", None),
            format=getattr(args, "format", "markdown"),
        )
    except OSError as exc:
        report = GovernanceReport(
            command=args.command,
            status="unavailable",
            tenant=args.tenant,
            collection=args.collection,
            summary={"passed": False, "finding_count": 1, "message": "dependency unavailable"},
            findings=[
                GovernanceFinding(
                    id=f"{args.command}.dependency_unavailable",
                    severity="error",
                    code="GOVERNANCE_DEPENDENCY_UNAVAILABLE",
                    message=str(exc),
                    resource_type="dependency",
                    resource_id=args.command,
                )
            ],
            metadata={"framework_version": "governance.v1", "read_only": True},
        )
    except Exception as exc:  # noqa: BLE001
        report = GovernanceReport(
            command=args.command,
            status="error",
            tenant=args.tenant,
            collection=args.collection,
            summary={"passed": False, "finding_count": 1, "message": "unexpected governance error"},
            findings=[
                GovernanceFinding(
                    id=f"{args.command}.unexpected_error",
                    severity="error",
                    code="GOVERNANCE_UNEXPECTED_ERROR",
                    message=f"Unexpected {type(exc).__name__} while running governance command",
                    resource_type="command",
                    resource_id=args.command,
                )
            ],
            metadata={"framework_version": "governance.v1", "read_only": True},
        )

    rendered = render_governance_json(report) if args.json else render_governance_human(report)
    print(rendered, end="")
    raise SystemExit(int(exit_code_for_report(report, strict=args.strict, fail_on=args.fail_on)))


def _run_agent_report(args: argparse.Namespace) -> None:
    report = BiasTracker().report(args.agent_id)
    payload = {
        "command": "agent-report",
        "status": "pass",
        "agent_id": report.agent_id,
        "shown": report.shown,
        "contrarian": report.contrarian,
        "weights": _jsonable(report.weights),
        "monthly_evolution": _jsonable(report.monthly_evolution),
    }
    _emit(payload, json_output=args.json)


def _run_budget_report(args: argparse.Namespace) -> None:
    _emit(budget_report(args.audit_path, limit=args.limit), json_output=args.json)


def _run_workers(args: argparse.Namespace) -> None:
    manager = get_docker_runtime_manager()
    try:
        if args.worker_command == "drain":
            runtime = manager.drain(args.role)
        elif args.worker_command == "resume":
            runtime = manager.resume(args.role)
        else:
            runtime = manager.status()
    except DockerRuntimeOperationError as exc:
        payload: dict[str, Any] = {
            "command": f"workers {args.worker_command}",
            "status": "failed",
            "error": {
                "reason": "docker_runtime_operation_failed",
                "operation": exc.operation,
                "role": exc.role.value,
                "retryable": exc.retryable,
            },
        }
        _emit(payload, json_output=args.json)
        raise SystemExit(1) from exc
    payload = {
        "command": f"workers {args.worker_command}",
        "status": "pass" if runtime.docker_available else "unavailable",
        "docker_available": runtime.docker_available,
        "accepting_new_work": runtime.accepting_new_work,
        "workers": [_jsonable(worker) for worker in runtime.workers],
        "metadata": runtime.metadata,
    }
    _emit(payload, json_output=args.json)


def _run_model(args: argparse.Namespace) -> None:
    manager = ModelSwapManager(get_settings())
    if args.model_command == "status":
        payload = {"command": "model status", "status": "pass", "model": manager.status()}
        if args.json:
            _emit(payload, json_output=True)
        else:
            status = manager.status()
            print(f"Model swapping enabled: {str(status['enabled']).lower()}")
            print(f"Active model: {status['active_model']}")
        return

    try:
        from_model = args.from_model or manager.state.active_model
        to_model = args.to_model or args.target_model
        if not to_model:
            raise ModelPreflightError("target model is required")
        result = manager.swap_model(from_model, to_model)
    except ModelSwapDisabledError as exc:
        payload = {
            "command": "model swap",
            "status": "rejected",
            "reason": "disabled",
            "message": str(exc),
            "model": manager.status(),
        }
        if args.json:
            _emit(payload, json_output=True)
        else:
            print(f"Model swap rejected: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except ModelPreflightError as exc:
        payload = {
            "command": "model swap",
            "status": "rejected",
            "reason": "preflight_failed",
            "message": str(exc),
            "model": manager.status(),
        }
        if args.json:
            _emit(payload, json_output=True)
        else:
            print(f"Model swap rejected: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    payload = {"command": "model swap", "status": "pass", "result": result.to_dict()}
    _emit(payload, json_output=args.json)


def _run_loop(args: argparse.Namespace) -> None:
    loop = AutonomousOrchestrationLoop()
    if args.loop_command == "status":
        status = loop.status()
        payload = {
            "command": "loop status",
            "external_services_used": False,
            "loop": _jsonable(status),
            "status": status.state.value,
        }
        _emit(payload, json_output=args.json)
        return
    result = asyncio.run(loop.start(max_iterations=args.max_iterations))
    payload = {
        "command": "loop start",
        "status": "pass",
        "external_services_used": False,
        "reason": result.reason,
        "loop": _jsonable(result.status),
        "results": [_jsonable(item) for item in result.results],
    }
    _emit(payload, json_output=args.json)


def _run_graph_queue_status(args: argparse.Namespace) -> None:
    from triple_hybrid_rag.cli_graph import run_graph_command

    payload = run_graph_command(args)
    _emit(payload, json_output=args.json)
    if payload["status"] == "error":
        raise SystemExit(1)


def _run_graph_validate_granger(args: argparse.Namespace) -> None:
    from triple_hybrid_rag.cli_graph import run_graph_command

    payload = run_graph_command(args)
    _emit(payload, json_output=args.json)
    if payload["status"] != "pass":
        raise SystemExit(1)


async def _run_investigate_next(args: argparse.Namespace) -> None:
    command = "investigate --next" if args.command == "investigate" else "investigate-next"
    database_url = os.getenv("THR_CLI_DATABASE_URL")
    if not database_url and os.getenv("THR_CLI_USE_DATABASE") in {"1", "true", "TRUE", "yes"}:
        database_url = os.getenv("DATABASE_URL")
    if not database_url:
        payload = {
            "command": command,
            "status": "empty",
            "tenant_id": args.tenant,
            "state_repository": "InMemoryInvestigationQueue",
            "external_services_used": False,
            "item": None,
            "dispatch": None,
            "reason": "empty",
        }
        _emit(payload, json_output=args.json)
        return

    asyncpg_module = __import__("asyncpg")
    pool = await asyncpg_module.create_pool(database_url, min_size=1, max_size=2)
    try:
        queue = AsyncAuditInvestigationQueue(pool)
        result = await queue.pop_next(tenant_id=args.tenant)
        payload = {
            "command": command,
            "status": "leased" if result.has_item else "empty",
            "tenant_id": args.tenant,
            "state_repository": "AsyncAuditInvestigationQueue",
            "external_services_used": False,
            "item": result.item.to_record() if result.item is not None else None,
            "dispatch": result.dispatch.to_record() if result.dispatch is not None else None,
            "reason": result.reason,
        }
        _emit(payload, json_output=args.json)
    finally:
        await pool.close()


def _run_code_ingest(args: argparse.Namespace) -> None:
    manifest = scan_local_code_source(
        args.path,
        source_root_id=args.source_root_id,
        config=get_settings(),
    )
    payload = {
        "command": args.command,
        "status": "pass",
        "scan_only": True,
        "external_services_used": False,
        "manifest": manifest.to_public_dict(),
    }
    _emit(payload, json_output=args.json)


def _emit(payload: Any, *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(_jsonable(payload), default=str, indent=2))
    else:
        print(json.dumps(_jsonable(payload), default=str, indent=2))


def _check_migration_baseline_schema(schema_path: Path) -> list[dict[str, object]]:
    schema = schema_path.read_text(encoding="utf-8")
    findings: list[dict[str, object]] = []
    for table_name in _MIGRATION_BASELINE_REQUIRED_TABLES:
        if f"CREATE TABLE IF NOT EXISTS {table_name}" not in schema:
            findings.append(
                {
                    "code": "DB_MIGRATE_SCHEMA_DRIFT",
                    "severity": "error",
                    "resource_type": "table",
                    "resource_id": table_name,
                    "message": f"Missing migration baseline table: {table_name}",
                }
            )
    return findings


def main() -> None:
    from triple_hybrid_rag.cli_graph import GRAPH_COMMANDS, run_graph_command

    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "skill":
        from triple_hybrid_rag.agent_skill import export_agent_skill, read_agent_skill

        try:
            if args.output is None:
                print(read_agent_skill(), end="")
            else:
                print(export_agent_skill(args.output))
        except OSError as exc:
            parser.exit(1, f"Agent skill unavailable: {exc}\n")
    elif args.command == "feedback":
        from triple_hybrid_rag.cli_feedback import run_feedback_command

        raise SystemExit(run_feedback_command(args))
    elif args.command == "eval":
        from triple_hybrid_rag.cli_evaluation import run_eval_command

        raise SystemExit(run_eval_command(args))
    elif args.command == "quality":
        from triple_hybrid_rag.cli_quality import run_quality_command

        try:
            raise SystemExit(run_quality_command(args))
        except (OSError, ValueError, TypeError) as exc:
            parser.exit(1, f"Quality check failed: {exc}\n")
    elif args.command == "operations":
        from triple_hybrid_rag.cli_operations import run_operations_command

        raise SystemExit(run_operations_command(args))
    elif args.command == "workflows":
        from triple_hybrid_rag.cli_workflows import run_workflow_command

        raise SystemExit(run_workflow_command(args))
    elif args.command == "dag":
        from triple_hybrid_rag.cli_dag import run_dag_command

        raise SystemExit(run_dag_command(args))
    elif args.command == "ingest":
        asyncio.run(_run_ingest(args))
    elif args.command == "feed-ingest":
        asyncio.run(_run_feed_ingest(args))
    elif args.command == "retrieve":
        asyncio.run(_run_retrieve(args))
    elif args.command == "rollback":
        _run_rollback(args)
    elif args.command == "db-migrate":
        _run_db_migrate(args)
    elif args.command == "admin-bootstrap":
        asyncio.run(_run_admin_bootstrap(args))
    elif args.command in GOVERNANCE_COMMANDS:
        _run_governance(args)
    elif args.command == "agent-report":
        _run_agent_report(args)
    elif args.command == "budget-report":
        _run_budget_report(args)
    elif args.command == "workers":
        _run_workers(args)
    elif args.command == "model":
        _run_model(args)
    elif args.command == "loop":
        _run_loop(args)
    elif args.command == "graph-queue-status":
        _run_graph_queue_status(args)
    elif args.command == "graph-validate-granger":
        _run_graph_validate_granger(args)
    elif args.command in GRAPH_COMMANDS:
        try:
            graph_payload = run_graph_command(args)
        except (ValueError, TypeError, OSError) as exc:
            graph_payload = {
                "command": args.command,
                "status": "error",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        _emit(graph_payload, json_output=args.json)
        if graph_payload.get("status") not in {"pass", "ok"}:
            raise SystemExit(1)
    elif args.command == "investigate-next":
        asyncio.run(_run_investigate_next(args))
    elif args.command == "investigate":
        asyncio.run(_run_investigate_next(args))
    elif args.command in {"code-ingest", "ingest-code"}:
        _run_code_ingest(args)
    elif args.command == "export" and args.export_command == "wiki":
        asyncio.run(_run_export_wiki(args))
    elif args.command in {"vault-lint", "vault-governance"} or (
        args.command == "export" and args.export_command in {"vault", "answer"}
    ):
        from triple_hybrid_rag.cli_vault import (
            run_answer_export,
            run_vault_export,
            run_vault_governance,
            run_vault_lint,
        )

        try:
            if args.command == "vault-lint":
                raise SystemExit(run_vault_lint(args, get_settings()))
            if args.command == "vault-governance":
                result = asyncio.run(run_vault_governance(args, get_settings()))
                print(json.dumps(result, indent=2))
                if args.policy:
                    raise SystemExit(0)
                if not result.get("enabled"):
                    raise SystemExit(2)
                raise SystemExit(0 if result.get("report", {}).get("passed") is True else 1)
            handler = run_vault_export if args.export_command == "vault" else run_answer_export
            print(json.dumps(asyncio.run(handler(args, get_settings())), indent=2))
        except (OSError, ValueError) as exc:
            print(f"Vault operation failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
