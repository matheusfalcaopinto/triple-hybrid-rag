"""Tests for TenantService CRUD and config merging."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import Tenant, TenantService

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

NOW = datetime(2025, 1, 1, tzinfo=UTC)


def _make_record(
    tenant_id: str = "acme",
    display_name: str = "Acme Corp",
    config: Mapping[str, object] | None = None,
    is_active: bool = True,
) -> MagicMock:
    """Build a fake asyncpg.Record-like dict-access object."""
    data = {
        "id": tenant_id,
        "display_name": display_name,
        "config": json.dumps(config or {}),
        "is_active": is_active,
        "created_at": NOW,
        "updated_at": NOW,
    }
    rec = MagicMock()
    rec.__getitem__ = lambda self, key: data[key]
    return rec


def _make_pool() -> MagicMock:
    """Build a fake asyncpg.Pool with async methods."""
    pool = MagicMock()
    pool.fetchrow = AsyncMock()
    pool.fetch = AsyncMock()
    pool.execute = AsyncMock()
    return pool


def _base_config(**overrides: object) -> RAGConfig:
    """Return a RAGConfig with sensible test defaults."""
    return RAGConfig(default_tenant_id="default", **overrides)


# ═══════════════════════════════════════════════════════════════════════════════
# TENANT DATACLASS
# ═══════════════════════════════════════════════════════════════════════════════


class TestTenantDataclass:
    """Tests for the Tenant dataclass defaults and fields."""

    def test_defaults(self):
        """Tenant should have sane defaults for config, is_active, timestamps."""
        t = Tenant(id="x", display_name="X")
        assert t.id == "x"
        assert t.display_name == "X"
        assert t.config == {}
        assert t.is_active is True
        assert t.created_at is None
        assert t.updated_at is None


# ═══════════════════════════════════════════════════════════════════════════════
# GET TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetTenant:
    """Tests for TenantService.get_tenant."""

    async def test_returns_tenant_when_found(self):
        """get_tenant returns a Tenant when the row exists."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme Corp")
        svc = TenantService(pool, _base_config())

        tenant = await svc.get_tenant("acme")

        assert tenant is not None
        assert tenant.id == "acme"
        assert tenant.display_name == "Acme Corp"
        assert tenant.is_active is True
        pool.fetchrow.assert_awaited_once()

    async def test_returns_none_when_not_found(self):
        """get_tenant returns None for a nonexistent tenant."""
        pool = _make_pool()
        pool.fetchrow.return_value = None
        svc = TenantService(pool, _base_config())

        assert await svc.get_tenant("nope") is None


# ═══════════════════════════════════════════════════════════════════════════════
# CREATE TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestCreateTenant:
    """Tests for TenantService.create_tenant."""

    async def test_creates_tenant_with_defaults(self):
        """create_tenant inserts a row and returns the new Tenant."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("new", "New Tenant")
        svc = TenantService(pool, _base_config())

        tenant = await svc.create_tenant("new", "New Tenant")

        assert tenant.id == "new"
        assert tenant.display_name == "New Tenant"
        pool.fetchrow.assert_awaited_once()
        call_args = pool.fetchrow.call_args
        assert "INSERT INTO rag_tenants" in call_args[0][0]

    async def test_creates_tenant_with_config_overrides(self):
        """create_tenant persists JSONB config overrides."""
        pool = _make_pool()
        overrides = {"rag_lexical_weight": 0.9}
        pool.fetchrow.return_value = _make_record("cfg", "Cfg", config=overrides)
        svc = TenantService(pool, _base_config())

        tenant = await svc.create_tenant("cfg", "Cfg", config_overrides=overrides)

        assert tenant.config == overrides
        # verify JSON was passed to the query
        call_args = pool.fetchrow.call_args[0]
        assert json.loads(call_args[3]) == overrides


# ═══════════════════════════════════════════════════════════════════════════════
# UPDATE TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestUpdateTenant:
    """Tests for TenantService.update_tenant."""

    async def test_updates_display_name(self):
        """update_tenant can change the display name."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme v2")
        svc = TenantService(pool, _base_config())

        tenant = await svc.update_tenant("acme", display_name="Acme v2")

        assert tenant is not None
        assert tenant.display_name == "Acme v2"
        query = pool.fetchrow.call_args[0][0]
        assert "display_name" in query

    async def test_updates_config(self):
        """update_tenant can replace the config JSONB."""
        pool = _make_pool()
        new_cfg = {"rag_final_top_k": 10}
        pool.fetchrow.return_value = _make_record("acme", "Acme", config=new_cfg)
        svc = TenantService(pool, _base_config())
        # pre-populate cache so we can verify invalidation
        svc._config_cache["acme"] = _base_config()

        tenant = await svc.update_tenant("acme", config_overrides=new_cfg)

        assert tenant is not None
        assert tenant.config == new_cfg
        # cache must be invalidated
        assert "acme" not in svc._config_cache

    async def test_updates_is_active(self):
        """update_tenant can deactivate a tenant."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme", is_active=False)
        svc = TenantService(pool, _base_config())

        tenant = await svc.update_tenant("acme", is_active=False)

        assert tenant is not None
        assert tenant.is_active is False

    async def test_noop_update_returns_current(self):
        """update_tenant with no changes fetches and returns the tenant."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme")
        svc = TenantService(pool, _base_config())

        tenant = await svc.update_tenant("acme")

        assert tenant is not None
        # should call get_tenant (fetchrow) not an UPDATE
        query = pool.fetchrow.call_args[0][0]
        assert "SELECT" in query

    async def test_update_nonexistent_returns_none(self):
        """update_tenant returns None if the tenant does not exist."""
        pool = _make_pool()
        pool.fetchrow.return_value = None
        svc = TenantService(pool, _base_config())

        assert await svc.update_tenant("ghost", display_name="X") is None


# ═══════════════════════════════════════════════════════════════════════════════
# DELETE TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestDeleteTenant:
    """Tests for TenantService.delete_tenant."""

    async def test_deletes_existing_tenant(self):
        """delete_tenant removes the row and returns True."""
        pool = _make_pool()
        pool.execute.return_value = "DELETE 1"
        svc = TenantService(pool, _base_config())
        svc._config_cache["acme"] = _base_config()

        assert await svc.delete_tenant("acme") is True
        assert "acme" not in svc._config_cache

    async def test_delete_nonexistent_returns_false(self):
        """delete_tenant returns False if no row was deleted."""
        pool = _make_pool()
        pool.execute.return_value = "DELETE 0"
        svc = TenantService(pool, _base_config())

        assert await svc.delete_tenant("ghost") is False

    async def test_cannot_delete_default_tenant(self):
        """delete_tenant raises ValueError for the default tenant."""
        pool = _make_pool()
        svc = TenantService(pool, _base_config())

        with pytest.raises(ValueError, match="Cannot delete the default tenant"):
            await svc.delete_tenant("default")


# ═══════════════════════════════════════════════════════════════════════════════
# LIST TENANTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestListTenants:
    """Tests for TenantService.list_tenants."""

    async def test_list_active_only(self):
        """list_tenants with active_only=True filters inactive tenants."""
        pool = _make_pool()
        pool.fetch.return_value = [
            _make_record("a", "A"),
            _make_record("b", "B"),
        ]
        svc = TenantService(pool, _base_config())

        tenants = await svc.list_tenants(active_only=True)

        assert len(tenants) == 2
        query = pool.fetch.call_args[0][0]
        assert "is_active = TRUE" in query

    async def test_list_all(self):
        """list_tenants with active_only=False returns all tenants."""
        pool = _make_pool()
        pool.fetch.return_value = [
            _make_record("a", "A"),
            _make_record("b", "B", is_active=False),
        ]
        svc = TenantService(pool, _base_config())

        tenants = await svc.list_tenants(active_only=False)

        assert len(tenants) == 2
        query = pool.fetch.call_args[0][0]
        assert "is_active = TRUE" not in query


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG MERGING
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetEffectiveConfig:
    """Tests for TenantService.get_effective_config."""

    async def test_no_overrides_returns_base(self):
        """Tenant with empty config returns the base RAGConfig."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme", config={})
        base = _base_config(rag_final_top_k=5)
        svc = TenantService(pool, base)

        cfg = await svc.get_effective_config("acme")

        assert cfg.rag_final_top_k == 5
        assert cfg is base  # exact same object for empty overrides

    async def test_overrides_applied(self):
        """Tenant config overrides replace base values."""
        pool = _make_pool()
        overrides = {"rag_final_top_k": 10, "rag_lexical_weight": 0.5}
        pool.fetchrow.return_value = _make_record("acme", "Acme", config=overrides)
        base = _base_config(rag_final_top_k=5, rag_lexical_weight=0.7)
        svc = TenantService(pool, base)

        cfg = await svc.get_effective_config("acme")

        assert cfg.rag_final_top_k == 10
        assert cfg.rag_lexical_weight == pytest.approx(0.5)
        # base config is unchanged
        assert base.rag_final_top_k == 5

    async def test_cached_result(self):
        """get_effective_config uses cached result on second call."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme", config={})
        svc = TenantService(pool, _base_config())

        cfg1 = await svc.get_effective_config("acme")
        cfg2 = await svc.get_effective_config("acme")

        assert cfg1 is cfg2
        # fetchrow should only be called once (second call is cached)
        assert pool.fetchrow.await_count == 1

    async def test_unknown_keys_ignored(self):
        """Unknown keys in tenant config are ignored with a warning."""
        pool = _make_pool()
        overrides = {"totally_fake_key": 999}
        pool.fetchrow.return_value = _make_record("acme", "Acme", config=overrides)
        svc = TenantService(pool, _base_config())

        cfg = await svc.get_effective_config("acme")

        # should still produce a valid config (unknown key skipped)
        assert isinstance(cfg, RAGConfig)

    async def test_raises_for_nonexistent_tenant(self):
        """get_effective_config raises ValueError for a missing tenant."""
        pool = _make_pool()
        pool.fetchrow.return_value = None
        svc = TenantService(pool, _base_config())

        with pytest.raises(ValueError, match="not found"):
            await svc.get_effective_config("ghost")

    async def test_raises_for_inactive_tenant(self):
        """get_effective_config raises ValueError for an inactive tenant."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme", is_active=False)
        svc = TenantService(pool, _base_config())

        with pytest.raises(ValueError, match="inactive"):
            await svc.get_effective_config("acme")


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATE TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestValidateTenant:
    """Tests for TenantService.validate_tenant."""

    async def test_valid_tenant(self):
        """validate_tenant returns the Tenant when valid and active."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme")
        svc = TenantService(pool, _base_config())

        tenant = await svc.validate_tenant("acme")
        assert tenant.id == "acme"

    async def test_raises_for_missing(self):
        """validate_tenant raises ValueError if tenant not found."""
        pool = _make_pool()
        pool.fetchrow.return_value = None
        svc = TenantService(pool, _base_config())

        with pytest.raises(ValueError, match="not found"):
            await svc.validate_tenant("ghost")

    async def test_raises_for_inactive(self):
        """validate_tenant raises ValueError if tenant is inactive."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record("acme", "Acme", is_active=False)
        svc = TenantService(pool, _base_config())

        with pytest.raises(ValueError, match="inactive"):
            await svc.validate_tenant("acme")
