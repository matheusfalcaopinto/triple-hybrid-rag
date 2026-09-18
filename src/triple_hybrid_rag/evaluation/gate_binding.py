"""Shared eval-gate context binding for capability promotion checks."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from triple_hybrid_rag.migrations import MigrationError, database_resources, discover_migrations


@dataclass(frozen=True)
class EvalGateBinding:
    """Current tenant/runtime context that eval-gate evidence must match."""

    tenant_id: str
    config_fingerprint: str
    model_fingerprint: str
    corpus_fingerprint: str
    schema_revision: str
    code_revision: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def build_eval_gate_binding(
    *,
    config: Any,
    tenant_id: str,
    corpus_id: str,
    corpus_revision: str | int | None = None,
    corpus_dir: Path | str | None = None,
    applied_migrations: Sequence[str] | None = None,
) -> EvalGateBinding:
    """Compute the promotion context for the current runtime/evaluation corpus."""

    validated_tenant_id = _required_binding_input(tenant_id, "tenant_id", allow_int=False)
    validated_corpus_id = _required_binding_input(corpus_id, "corpus_id", allow_int=False)
    config_values = _config_values(config)
    return EvalGateBinding(
        tenant_id=validated_tenant_id,
        config_fingerprint=mapping_fingerprint(config_values),
        model_fingerprint=mapping_fingerprint(_model_payload(config_values)),
        corpus_fingerprint=corpus_fingerprint(
            corpus_id=validated_corpus_id,
            corpus_revision=corpus_revision,
            corpus_dir=Path(corpus_dir) if corpus_dir is not None else None,
        ),
        schema_revision=schema_revision(applied_migrations=applied_migrations),
        code_revision=code_revision(),
    )


def _required_binding_input(value: Any, field_name: str, *, allow_int: bool = False) -> str:
    valid_type = type(value) is str or (allow_int and type(value) is int)
    if not valid_type:
        raise ValueError(f"{field_name} must be a non-empty string")
    text = str(value).strip()
    if text.lower() in {"", "none", "null", "undefined"}:
        raise ValueError(f"{field_name} must be a non-empty string")
    return text


def mapping_fingerprint(values: Mapping[str, Any]) -> str:
    payload = json.dumps(values, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def corpus_fingerprint(
    *,
    corpus_id: str,
    corpus_revision: str | int | None = None,
    corpus_dir: Path | None = None,
) -> str:
    payload: dict[str, Any] = {"corpus_id": _required_binding_input(corpus_id, "corpus_id")}
    if corpus_revision is not None:
        payload["corpus_revision"] = _required_binding_input(
            corpus_revision, "corpus_revision", allow_int=True
        )
    if corpus_dir is not None:
        root = corpus_dir.resolve(strict=True)
        if not root.is_dir():
            raise FileNotFoundError(
                f"Required corpus fingerprint directory is missing: {corpus_dir}"
            )
        files: list[dict[str, str]] = []
        for path in sorted(root.rglob("*"), key=lambda item: str(item.relative_to(root))):
            resolved = path.resolve(strict=True)
            if resolved != root and not resolved.is_relative_to(root):
                raise FileNotFoundError(f"Corpus fingerprint path escapes corpus root: {path}")
            if not resolved.is_file():
                continue
            files.append(
                {
                    "path": str(resolved.relative_to(root)),
                    "sha256": file_sha256(resolved),
                }
            )
        payload["files"] = files
    return mapping_fingerprint(payload)


def file_sha256(path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Required fingerprint file is missing: {path}")
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


def schema_revision(*, applied_migrations: Sequence[str] | None = None) -> str:
    """Fingerprint the schema contract used by eval-gate evidence.

    The digest is based on the packaged database resources used by the migration
    runner, not on a source-checkout path. Missing baseline or migration
    resources fail closed so hidden ``missing`` digests cannot authorize stale
    evidence. A caller with a live database may pass applied migration
    identifiers/checksums; these are folded into the same content digest.
    """

    payload: dict[str, Any] = {"files": _database_resource_digests()}
    if applied_migrations is not None:
        payload["applied_migrations"] = [str(item) for item in applied_migrations]
    return mapping_fingerprint(payload)


def code_revision() -> str:
    """Fingerprint packaged runtime code and resources by file content.

    Git HEAD is intentionally not used as the proof value: it misses untracked
    files, can differ between checkout and wheel installs, and does not include
    package resources. ``THR_CODE_REVISION`` is retained only as an operator
    label folded into the digest, so it cannot mask the content fingerprint.
    """

    package_root = Path(__file__).resolve().parents[1]
    payload = {
        "files": _runtime_file_digests(package_root)
        + _database_resource_digests()
        + _dashboard_resource_digests()
        + _agent_skill_digest(),
        "operator_revision_label": os.environ.get("THR_CODE_REVISION") or "",
    }
    return mapping_fingerprint(payload)


def _runtime_file_digests(package_root: Path) -> list[dict[str, str]]:
    digests = _digest_files(
        _runtime_files(
            [package_root], excluded_roots={package_root / "database", package_root / "skills"}
        ),
        root=package_root,
        prefix="triple_hybrid_rag",
    )
    # Hatch places the checkout fixture in resources when building the wheel.
    # Use that same logical path in both layouts, including the corpus content.
    corpus = package_root.parents[1] / "tests" / "fixtures" / "retrieval_corpus"
    if not (package_root / "resources" / "retrieval_corpus").is_dir() and corpus.is_dir():
        digests.extend(
            _digest_files(
                _runtime_files([corpus]),
                root=corpus,
                prefix="triple_hybrid_rag/resources/retrieval_corpus",
            )
        )
    return sorted(digests, key=lambda item: item["path"])


def _agent_skill_digest() -> list[dict[str, str]]:
    from triple_hybrid_rag.agent_skill import read_agent_skill

    return [
        {
            "path": "skills/triple-hybrid-rag/SKILL.md",
            "sha256": hashlib.sha256(read_agent_skill().encode("utf-8")).hexdigest(),
        }
    ]


def _runtime_files(roots: Iterable[Path], *, excluded_roots: set[Path] | None = None) -> list[Path]:
    excluded = {path.resolve() for path in excluded_roots or set()}
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
            continue
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            # Installation ancestors (for example a virtualenv named ``venv``)
            # must not exclude the package itself from the content fingerprint.
            if not path.is_file() or _ignored_runtime_file(path.relative_to(root)):
                continue
            resolved = path.resolve()
            if any(
                resolved == excluded_root or resolved.is_relative_to(excluded_root)
                for excluded_root in excluded
            ):
                continue
            files.append(path)
    return sorted(set(files), key=lambda path: str(path))


def _ignored_runtime_file(path: Path) -> bool:
    parts = set(path.parts)
    if parts.intersection(
        {
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "node_modules",
            ".git",
            "venv",
            "certs",
        }
    ):
        return True
    if path.suffix in {".pyc", ".pyo", ".log", ".tmp", ".swp", ".pem", ".key"}:
        return True
    return False


def _database_resource_digests() -> list[dict[str, str]]:
    database_root = database_resources()
    baseline = database_root.joinpath("schema.sql")
    if not baseline.is_file():
        raise FileNotFoundError(
            "Required packaged database resource is missing: database/schema.sql"
        )

    migrations_dir = database_root.joinpath("migrations")
    if not migrations_dir.is_dir():
        raise FileNotFoundError(
            "Required packaged database resource is missing: database/migrations"
        )
    try:
        migrations = discover_migrations(migrations_dir)
    except MigrationError as exc:
        raise FileNotFoundError(f"Invalid packaged database migrations: {exc}") from exc
    if not migrations:
        raise FileNotFoundError(
            "Required packaged database migrations are missing: database/migrations/V*.sql"
        )

    payload = [
        {
            "path": "database/schema.sql",
            "sha256": _sha256_resource(baseline),
        }
    ]
    payload.extend(
        {"path": f"database/migrations/{migration.name}", "sha256": migration.checksum}
        for migration in migrations
    )
    return payload


_REQUIRED_DASHBOARD_BACKEND_FILES: tuple[str, ...] = (
    "__init__.py",
    "_bootstrap.py",
    "adversarial_runtime.py",
    "auth_middleware.py",
    "budget_runtime.py",
    "chat_runtime.py",
    "docker_runtime_api.py",
    "dual_platform_runtime.py",
    "fact_review_runtime.py",
    "graph_operations_runtime.py",
    "graph_runtime.py",
    "main.py",
    "operational_status.py",
    "orchestration_runtime.py",
    "provider_runtime.py",
    "session_store.py",
    "workflow_controls_runtime.py",
    "workforce_multimodal.py",
    "workforce_runtime.py",
    "workforce_visual_provider.py",
)


def _dashboard_resource_digests() -> list[dict[str, str]]:
    dashboard_root = _dashboard_resource_root()
    payload: list[dict[str, str]] = []
    payload.extend(_dashboard_backend_digests(dashboard_root.joinpath("backend")))
    payload.extend(
        _explicit_resource_digests(
            dashboard_root.joinpath("htmx"),
            prefix="dashboard/htmx",
            names=("__init__.py", "routes.py"),
        )
    )
    payload.extend(_dashboard_template_digests(dashboard_root))
    htmx_static = dashboard_root.joinpath("htmx", "static")
    for asset_name in ("htmx.min.js", "search.js"):
        if not htmx_static.joinpath(asset_name).is_file():
            raise FileNotFoundError(
                f"Required packaged dashboard resource is missing: dashboard/htmx/static/{asset_name}"
            )
    payload.extend(_digest_traversable_tree(htmx_static, prefix="dashboard/htmx/static"))
    payload.extend(_dashboard_frontend_dist_digests(dashboard_root))
    frontend_source = dashboard_root.joinpath("frontend", "src")
    if frontend_source.is_dir():
        payload.extend(_digest_traversable_tree(frontend_source, prefix="dashboard/frontend/src"))
    return sorted(payload, key=lambda item: item["path"])


def _dashboard_resource_root() -> Any:
    """Return dashboard resources aligned with the selected package source.

    Editable installs can leave an older forced-included ``dashboard`` package in
    site-packages. When this library is imported from ``src/`` and a sibling
    checkout dashboard exists, prefer that checkout unless ``resources.files``
    has been explicitly redirected by a test or an installed wheel is active.
    """

    packaged = resources.files("dashboard")
    package_root = Path(__file__).resolve().parents[1]
    source_parent = package_root.parent
    checkout_dashboard = source_parent.parent / "dashboard"
    if source_parent.name == "src" and checkout_dashboard.joinpath("backend", "main.py").is_file():
        packaged_path = Path(str(packaged)).resolve()
        checkout_path = checkout_dashboard.resolve()
        if packaged_path == checkout_path or "site-packages" in packaged_path.parts:
            return checkout_dashboard
    return packaged


def _dashboard_backend_digests(root: Any) -> list[dict[str, str]]:
    if not root.is_dir():
        raise FileNotFoundError(
            "Required packaged dashboard resource is missing: dashboard/backend"
        )
    payload: list[dict[str, str]] = []
    resources_by_name = {resource.name: resource for resource in root.iterdir()}
    for name in _REQUIRED_DASHBOARD_BACKEND_FILES:
        resource = resources_by_name.get(name)
        if resource is None or not resource.is_file():
            raise FileNotFoundError(
                f"Required packaged dashboard resource is missing: dashboard/backend/{name}"
            )
    for name, resource in sorted(resources_by_name.items()):
        if name.startswith(".") or not name.endswith(".py") or not resource.is_file():
            continue
        if _ignored_resource(resource):
            continue
        payload.append({"path": f"dashboard/backend/{name}", "sha256": _sha256_resource(resource)})
    return payload


def _explicit_resource_digests(
    root: Any, *, prefix: str, names: Sequence[str]
) -> list[dict[str, str]]:
    payload = []
    for name in names:
        resource = root.joinpath(name)
        if not resource.is_file():
            raise FileNotFoundError(
                f"Required packaged dashboard resource is missing: {prefix}/{name}"
            )
        payload.append({"path": f"{prefix}/{name}", "sha256": _sha256_resource(resource)})
    return payload


def _dashboard_template_digests(dashboard_root: Any) -> list[dict[str, str]]:
    root = dashboard_root.joinpath("htmx", "templates")
    if not root.is_dir():
        raise FileNotFoundError(
            "Required packaged dashboard resource is missing: dashboard/htmx/templates"
        )
    return _digest_traversable_tree(root, prefix="dashboard/htmx/templates")


def _dashboard_frontend_dist_digests(dashboard_root: Any) -> list[dict[str, str]]:
    try:
        root = dashboard_root.joinpath("frontend", "dist")
    except (ModuleNotFoundError, AttributeError):
        return []
    if not root.is_dir():
        return []
    return _digest_traversable_tree(root, prefix="dashboard/frontend/dist")


def _digest_traversable_tree(root: Any, *, prefix: str) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = []
    for resource in _walk_traversable(root):
        if not resource.is_file() or _ignored_resource(resource):
            continue
        relative = _traversable_relative_path(resource, root=root)
        payload.append({"path": f"{prefix}/{relative}", "sha256": _sha256_resource(resource)})
    return sorted(payload, key=lambda item: item["path"])


def _walk_traversable(root: Any) -> list[Any]:
    result: list[Any] = []
    if root.is_file():
        return [root]
    if not root.is_dir():
        return result
    for child in root.iterdir():
        if child.is_dir():
            result.extend(_walk_traversable(child))
        else:
            result.append(child)
    return result


def _ignored_resource(resource: Any) -> bool:
    name = resource.name
    if name == "__pycache__" or name.startswith("."):
        return True
    if name.endswith((".pyc", ".pyo", ".log", ".tmp", ".swp", ".pem", ".key")):
        return True
    return False


def _traversable_relative_path(resource: Any, *, root: Any) -> str:
    root_text = str(root).rstrip("/")
    resource_text = str(resource)
    if resource_text.startswith(root_text + "/"):
        return resource_text[len(root_text) + 1 :]
    return str(resource.name)


def _sha256_resource(resource: Any) -> str:
    if not resource.is_file():
        raise FileNotFoundError(f"Required fingerprint resource is missing: {resource}")
    return hashlib.sha256(resource.read_bytes()).hexdigest()


def _digest_files(paths: Iterable[Path], *, root: Path, prefix: str) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = []
    for path in sorted(set(paths), key=lambda item: str(item)):
        if not path.is_file():
            raise FileNotFoundError(f"Required fingerprint file is missing: {path}")
        payload.append(
            {
                "path": _display_path(path, root=root, prefix=prefix),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return payload


def _display_path(path: Path, *, root: Path, prefix: str) -> str:
    try:
        return f"{prefix}/{path.relative_to(root)}"
    except ValueError:
        return f"{prefix}/{path.name}"


def _config_values(config: Any) -> dict[str, Any]:
    dump = getattr(config, "model_dump", None)
    if callable(dump):
        values = dump()
        if isinstance(values, Mapping):
            return dict(values)
    if isinstance(config, Mapping):
        return dict(config)
    return dict(vars(config))


def _model_payload(config_values: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in config_values.items()
        if key.endswith(("_provider", "_model", "_model_revision", "_dimensions"))
        or key
        in {
            "rag_embed_dim_store",
            "rag_embed_dim_model",
            "rag_graph_backend",
            "rag_active_model_variant",
        }
    }


__all__ = [
    "EvalGateBinding",
    "build_eval_gate_binding",
    "code_revision",
    "corpus_fingerprint",
    "file_sha256",
    "mapping_fingerprint",
    "schema_revision",
]
