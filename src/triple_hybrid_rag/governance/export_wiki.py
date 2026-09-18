# pyright: reportMissingImports=false

"""Governance wrapper for the deterministic wiki export service."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

from triple_hybrid_rag.governance.schema import GovernanceFinding, GovernanceReport

WikiExportFormat = Literal["markdown", "json", "zip"]

_SUPPORTED_FORMATS: tuple[str, ...] = ("markdown", "json", "zip")


async def run_export_wiki_async(
    *,
    tenant: str,
    collection: str | None,
    format: str = "markdown",
    output: str | None = None,
) -> GovernanceReport:
    """Run the Feature D wiki export service through the governance contract."""

    if format not in _SUPPORTED_FORMATS:
        return _invalid_report(
            tenant=tenant,
            collection=collection,
            message=f"unsupported wiki export format: {format}",
            metadata={"requested_format": format, "supported_formats": list(_SUPPORTED_FORMATS)},
        )

    output_path = Path(output).expanduser() if output is not None else None
    if output_path is not None and output_path.exists():
        return _invalid_report(
            tenant=tenant,
            collection=collection,
            message="wiki export output path already exists; refusing to overwrite",
            metadata={
                "requested_format": format,
                "output": str(output_path),
                "output_exists": True,
            },
        )

    try:
        from triple_hybrid_rag.export import WikiExportService
        from triple_hybrid_rag.export.wiki import exported_file_paths

        service = WikiExportService()
        bundle = await service.export(tenant_id=tenant, collection=collection)
    except (ImportError, ModuleNotFoundError) as exc:
        return _unavailable_report(
            tenant=tenant,
            collection=collection,
            message="wiki export dependency is unavailable",
            error=exc,
        )
    except (ConnectionError, OSError) as exc:
        return _unavailable_report(
            tenant=tenant,
            collection=collection,
            message="wiki export persistence dependency is unavailable",
            error=exc,
        )
    except ValueError as exc:
        return _invalid_report(
            tenant=tenant,
            collection=collection,
            message="wiki export configuration is invalid",
            metadata={"error_type": type(exc).__name__, "error": str(exc)},
        )
    except Exception as exc:  # noqa: BLE001
        if _is_dependency_exception(exc):
            return _unavailable_report(
                tenant=tenant,
                collection=collection,
                message="wiki export dependency is unavailable",
                error=exc,
            )
        return GovernanceReport(
            command="export-wiki",
            status="error",
            tenant=tenant,
            collection=collection,
            summary={
                "passed": False,
                "finding_count": 1,
                "message": "wiki export failed unexpectedly",
            },
            findings=[
                GovernanceFinding(
                    id="export-wiki-unexpected-error",
                    severity="error",
                    code="EXPORT_WIKI_UNEXPECTED_ERROR",
                    message=f"wiki export failed unexpectedly: {type(exc).__name__}",
                    resource_type="wiki_export",
                    resource_id=tenant,
                )
            ],
            dependencies=[_dependency_payload(False, exc)],
            metadata=_base_metadata(format=format, output=output_path, output_written=False),
        )

    written_path: Path | None = None
    try:
        if output_path is not None:
            written_path = bundle.write_to_directory(
                output_path,
                format=cast(WikiExportFormat, format),
            )
    except FileExistsError as exc:
        return _invalid_report(
            tenant=tenant,
            collection=collection,
            message="wiki export output path already exists; refusing to overwrite",
            metadata={"error_type": type(exc).__name__, "output": str(output_path)},
        )

    output_written = written_path is not None
    serialized_paths = exported_file_paths(bundle.files, format=format)
    written_paths = list(serialized_paths) if output_written else []
    summary: dict[str, Any] = {
        "passed": True,
        "finding_count": 0,
        "message": "wiki export completed" if output_written else "wiki export dry-run summary",
        "content_hash": bundle.content_hash,
        "file_count": len(bundle.files),
        "logical_paths": [file.path for file in bundle.files],
        "written_file_count": len(written_paths),
        "written_paths": written_paths,
        "output_written": output_written,
    }
    if output_written:
        summary["output"] = str(written_path)

    return GovernanceReport(
        command="export-wiki",
        status="pass",
        tenant=tenant,
        collection=collection,
        summary=summary,
        dependencies=[{"name": "wiki_export_service", "available": True}],
        metadata=_base_metadata(format=format, output=written_path, output_written=output_written),
    )


def _invalid_report(
    *, tenant: str, collection: str | None, message: str, metadata: dict[str, Any]
) -> GovernanceReport:
    return GovernanceReport(
        command="export-wiki",
        status="invalid",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "message": message,
            "output_written": False,
        },
        findings=[
            GovernanceFinding(
                id="export-wiki-invalid-config",
                severity="error",
                code="EXPORT_WIKI_INVALID_CONFIG",
                message=message,
                resource_type="wiki_export",
                resource_id=tenant,
            )
        ],
        dependencies=[{"name": "wiki_export_service", "available": True}],
        metadata={
            "framework_version": "governance.v1",
            "read_only": True,
            "feature_d_service_wrapper": True,
            "output_written": False,
            **metadata,
        },
    )


def _unavailable_report(
    *, tenant: str, collection: str | None, message: str, error: BaseException
) -> GovernanceReport:
    return GovernanceReport(
        command="export-wiki",
        status="unavailable",
        tenant=tenant,
        collection=collection,
        summary={
            "passed": False,
            "finding_count": 1,
            "message": message,
            "output_written": False,
        },
        findings=[
            GovernanceFinding(
                id="export-wiki-dependency-unavailable",
                severity="error",
                code="EXPORT_WIKI_DEPENDENCY_UNAVAILABLE",
                message=message,
                resource_type="wiki_export",
                resource_id=tenant,
            )
        ],
        dependencies=[_dependency_payload(False, error)],
        metadata=_base_metadata(format="markdown", output=None, output_written=False),
    )


def _dependency_payload(available: bool, error: BaseException) -> dict[str, Any]:
    return {
        "name": "wiki_export_service",
        "available": available,
        "error_type": type(error).__name__,
        "message": str(error),
    }


def _base_metadata(*, format: str, output: Path | None, output_written: bool) -> dict[str, Any]:
    return {
        "framework_version": "governance.v1",
        "read_only": output is None,
        "feature_d_service_wrapper": True,
        "format": format,
        "output": str(output) if output is not None else None,
        "output_written": output_written,
    }


def _is_dependency_exception(exc: BaseException) -> bool:
    module = type(exc).__module__.partition(".")[0]
    return module in {"asyncpg", "psycopg", "psycopg2"}


__all__ = ["WikiExportFormat", "run_export_wiki_async"]
