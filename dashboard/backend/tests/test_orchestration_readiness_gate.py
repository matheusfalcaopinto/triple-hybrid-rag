"""Dashboard orchestration authorization should preflight providers only for execution."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from fastapi import HTTPException

from triple_hybrid_rag.api.workforce import AuthorizedWorkforceContext
from triple_hybrid_rag.config import RAGConfig


def _load_dashboard_main() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "orchestration_readiness_contract_helpers",
        Path(__file__).with_name("test_api_contracts.py"),
    )
    assert spec is not None and spec.loader is not None
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return cast(ModuleType, helpers._load_dashboard_main())


def _workforce_context(
    *, tenant_id: str = "tenant-a", subject_id: str = "user-a"
) -> AuthorizedWorkforceContext:
    return AuthorizedWorkforceContext(
        config=RAGConfig.model_validate({}).model_copy(update={"rag_loop_enabled": True}),
        tenant_id=tenant_id,
        subject_id=subject_id,
        pool=object(),
        workflow_pool=object(),
        provider_metadata={"llm_provider_factory": object()},
    )


@pytest.mark.asyncio
async def test_dashboard_orchestration_auth_splits_membership_from_execution_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()
    readiness_flags: list[bool | None] = []

    async def authorize_workforce(
        _request: Any, *, require_provider_readiness: bool | None = None
    ) -> AuthorizedWorkforceContext:
        readiness_flags.append(require_provider_readiness)
        return _workforce_context()

    monkeypatch.setattr(main, "_authorize_workforce_request", authorize_workforce)

    base = await main._authorize_orchestration_request(cast(Any, object()))
    prepared = await main._prepare_orchestration_execution(cast(Any, object()), base)

    assert readiness_flags == [False, True]
    assert prepared.tenant_id == base.tenant_id == "tenant-a"
    assert prepared.subject_id == base.subject_id == "user-a"
    assert prepared.provider_factory is not None


@pytest.mark.asyncio
async def test_dashboard_orchestration_execution_preparer_preserves_route_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()
    base = main._orchestration_context_from_workforce(_workforce_context(), collection="docs")

    async def authorize_workforce(
        _request: Any, *, require_provider_readiness: bool | None = None
    ) -> AuthorizedWorkforceContext:
        assert require_provider_readiness is True
        return _workforce_context()

    monkeypatch.setattr(main, "_authorize_workforce_request", authorize_workforce)

    prepared = await main._prepare_orchestration_execution(cast(Any, object()), base)

    assert prepared.collection == "docs"
    assert prepared.tenant_id == base.tenant_id
    assert prepared.subject_id == base.subject_id


@pytest.mark.asyncio
async def test_dashboard_orchestration_execution_preparer_rejects_context_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_dashboard_main()
    base = main._orchestration_context_from_workforce(_workforce_context(), collection="docs")

    async def authorize_workforce(
        _request: Any, *, require_provider_readiness: bool | None = None
    ) -> AuthorizedWorkforceContext:
        assert require_provider_readiness is True
        return _workforce_context(tenant_id="tenant-b")

    monkeypatch.setattr(main, "_authorize_workforce_request", authorize_workforce)

    with pytest.raises(HTTPException) as exc_info:
        await main._prepare_orchestration_execution(cast(Any, object()), base)

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == "Orchestration execution context changed during preparation"
