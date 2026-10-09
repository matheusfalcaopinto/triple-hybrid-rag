"""CRM adapter used by native runtime tools."""

from __future__ import annotations

import ipaddress
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast
from urllib.parse import urlparse

import httpx

from control_plane.config import settings

logger = logging.getLogger(__name__)


class CrmAdapterError(RuntimeError):
    """Public-safe CRM adapter error."""

    def __init__(self, code: str, message: str, *, uncertain: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.uncertain = uncertain


class CrmAdapter(Protocol):
    async def get_customer_by_phone(
        self, *, org_id: str, phone: str
    ) -> dict[str, object] | None: ...

    async def get_customer_by_id(
        self, *, org_id: str, customer_id: str
    ) -> dict[str, object] | None: ...

    async def create_customer(
        self, *, org_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]: ...

    async def update_customer(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]: ...

    async def list_customer_facts(
        self, *, org_id: str, customer_id: str
    ) -> list[dict[str, object]]: ...

    async def add_customer_fact(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]: ...

    async def list_pending_tasks(
        self, *, org_id: str, customer_id: str
    ) -> list[dict[str, object]]: ...

    async def create_task(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]: ...

    async def complete_task(self, *, org_id: str, task_id: str) -> dict[str, object]: ...

    async def get_call_history(
        self, *, org_id: str, customer_id: str
    ) -> list[dict[str, object]]: ...

    async def get_call_script(
        self, *, org_id: str, key: str | None = None
    ) -> dict[str, object] | None: ...

    async def search_knowledge_base(
        self, *, org_id: str, query: str
    ) -> list[dict[str, object]]: ...


@dataclass(slots=True)
class SupabaseCrmAdapter:
    """Supabase PostgREST adapter. Service-role credentials stay in the control plane."""

    supabase_url: str
    service_role_key: str
    timeout_seconds: float = 3.0
    transport: httpx.AsyncBaseTransport | None = None
    allow_unsafe_test_url: bool = False
    write_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        _validate_supabase_url(
            self.supabase_url,
            allow_unsafe_test_url=self.allow_unsafe_test_url,
        )

    async def get_customer_by_phone(self, *, org_id: str, phone: str) -> dict[str, object] | None:
        rows = await self._get(
            "customers", {"org_id": f"eq.{org_id}", "phone": f"eq.{phone}", "limit": "1"}
        )
        return rows[0] if rows else None

    async def get_customer_by_id(
        self, *, org_id: str, customer_id: str
    ) -> dict[str, object] | None:
        rows = await self._get(
            "customers", {"org_id": f"eq.{org_id}", "id": f"eq.{customer_id}", "limit": "1"}
        )
        return rows[0] if rows else None

    async def create_customer(
        self, *, org_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        phone = payload.get("phone")
        if not isinstance(phone, str) or not phone:
            raise CrmAdapterError("crm_invalid_payload", "customer phone is required")
        return await self._post_one_on_conflict(
            "customers",
            {**dict(payload), "org_id": org_id},
            conflict_columns="org_id,phone",
            lookup={"org_id": f"eq.{org_id}", "phone": f"eq.{phone}", "limit": "1"},
        )

    async def update_customer(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        return await self._patch_one(
            "customers",
            {"org_id": f"eq.{org_id}", "id": f"eq.{customer_id}"},
            payload,
        )

    async def list_customer_facts(
        self, *, org_id: str, customer_id: str
    ) -> list[dict[str, object]]:
        return await self._get(
            "customer_facts",
            {
                "org_id": f"eq.{org_id}",
                "customer_id": f"eq.{customer_id}",
                "order": "created_at.desc",
            },
        )

    async def add_customer_fact(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        key = payload.get("key")
        value = payload.get("value")
        idempotency_key = payload.get("idempotency_key")
        if not isinstance(key, str) or not key or not isinstance(value, str) or not value:
            raise CrmAdapterError("crm_invalid_payload", "fact key and value are required")
        row: dict[str, object] = {
            "org_id": org_id,
            "customer_id": customer_id,
            "fact_type": key,
            "content": value,
        }
        if isinstance(idempotency_key, str) and idempotency_key:
            row["idempotency_key"] = idempotency_key
            return await self._post_one_on_conflict(
                "customer_facts",
                row,
                conflict_columns="org_id,idempotency_key",
                lookup={
                    "org_id": f"eq.{org_id}",
                    "idempotency_key": f"eq.{idempotency_key}",
                    "limit": "1",
                },
            )
        return await self._post_one(
            "customer_facts",
            row,
        )

    async def list_pending_tasks(self, *, org_id: str, customer_id: str) -> list[dict[str, object]]:
        return await self._get(
            "action_items",
            {
                "org_id": f"eq.{org_id}",
                "customer_id": f"eq.{customer_id}",
                "status": "eq.pending",
                "order": "created_at.desc",
            },
        )

    async def create_task(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        title = payload.get("title")
        idempotency_key = payload.get("idempotency_key")
        if not isinstance(title, str) or not title:
            raise CrmAdapterError("crm_invalid_payload", "task title is required")
        row: dict[str, object] = {
            "org_id": org_id,
            "customer_id": customer_id,
            "description": title,
            "status": "pending",
        }
        due_at = payload.get("due_at")
        if isinstance(due_at, str) and due_at:
            row["due_date"] = due_at
        if isinstance(idempotency_key, str) and idempotency_key:
            row["idempotency_key"] = idempotency_key
            return await self._post_one_on_conflict(
                "action_items",
                row,
                conflict_columns="org_id,idempotency_key",
                lookup={
                    "org_id": f"eq.{org_id}",
                    "idempotency_key": f"eq.{idempotency_key}",
                    "limit": "1",
                },
            )
        return await self._post_one("action_items", row)

    async def complete_task(self, *, org_id: str, task_id: str) -> dict[str, object]:
        return await self._patch_one(
            "action_items",
            {"org_id": f"eq.{org_id}", "id": f"eq.{task_id}"},
            {"status": "completed"},
        )

    async def get_call_history(self, *, org_id: str, customer_id: str) -> list[dict[str, object]]:
        return await self._get(
            "calls",
            {
                "org_id": f"eq.{org_id}",
                "customer_id": f"eq.{customer_id}",
                "order": "call_date.desc",
                "limit": "10",
            },
        )

    async def get_call_script(
        self, *, org_id: str, key: str | None = None
    ) -> dict[str, object] | None:
        params = {"org_id": f"eq.{org_id}", "limit": "1"}
        if key:
            params["name"] = f"eq.{key}"
        rows = await self._get("call_scripts", params)
        return rows[0] if rows else None

    async def search_knowledge_base(self, *, org_id: str, query: str) -> list[dict[str, object]]:
        return await self._get(
            "knowledge_base",
            {"org_id": f"eq.{org_id}", "content": f"ilike.*{query}*", "limit": "5"},
        )

    async def _get(self, table: str, params: Mapping[str, str]) -> list[dict[str, object]]:
        response = await self._request("GET", table, params=params)
        data = response.json()
        if not isinstance(data, list):
            raise CrmAdapterError("crm_invalid_response", "CRM returned an invalid list response")
        return [cast(dict[str, object], item) for item in data if isinstance(item, dict)]

    async def _post_one(self, table: str, payload: Mapping[str, object]) -> dict[str, object]:
        response = await self._request(
            "POST", table, json=dict(payload), prefer="return=representation"
        )
        return _write_row(response)

    async def _post_one_on_conflict(
        self,
        table: str,
        payload: Mapping[str, object],
        *,
        conflict_columns: str,
        lookup: Mapping[str, str],
    ) -> dict[str, object]:
        """Create once at the CRM boundary and return the prior row on replay."""
        try:
            response = await self._request(
                "POST",
                table,
                params={"on_conflict": conflict_columns},
                json=dict(payload),
                prefer="resolution=ignore-duplicates,return=representation",
            )
        except CrmAdapterError as exc:
            if not exc.uncertain:
                raise
        else:
            try:
                data = response.json()
            except ValueError:
                data = None
            try:
                return _single_row(data)
            except CrmAdapterError:
                pass
        # Read back only the same tenant/key after a conflict or lost response.
        # Never retry POST: an empty read does not establish that it did not commit.
        try:
            rows = await self._get(table, lookup)
        except (CrmAdapterError, ValueError):
            raise _uncertain_write() from None
        try:
            return _single_row(rows)
        except CrmAdapterError:
            raise _uncertain_write() from None

    async def _patch_one(
        self, table: str, params: Mapping[str, str], payload: Mapping[str, object]
    ) -> dict[str, object]:
        response = await self._request(
            "PATCH",
            table,
            params=params,
            json=dict(payload),
            prefer="return=representation",
        )
        return _write_row(response)

    async def _request(
        self,
        method: str,
        table: str,
        *,
        params: Mapping[str, str] | None = None,
        json: Mapping[str, object] | None = None,
        prefer: str | None = None,
    ) -> httpx.Response:
        headers = {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
        }
        if prefer:
            headers["Prefer"] = prefer
        is_write = method != "GET"
        timeout = (
            self.write_timeout_seconds
            if is_write and self.write_timeout_seconds is not None
            else self.timeout_seconds
        )
        try:
            async with httpx.AsyncClient(
                base_url=f"{self.supabase_url.rstrip('/')}/rest/v1",
                timeout=timeout,
                headers=headers,
                transport=self.transport,
            ) as client:
                response = await client.request(method, f"/{table}", params=params, json=json)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            logger.exception(
                "CRM request failed with non-success status",
                extra={
                    "crm_method": method,
                    "crm_table": table,
                    "crm_status_code": exc.response.status_code,
                },
            )
            if is_write and (exc.response.status_code >= 500 or exc.response.status_code == 408):
                raise _uncertain_write() from None
            raise CrmAdapterError("crm_request_failed", "CRM request failed") from None
        except httpx.RequestError as exc:
            logger.exception(
                "CRM request failed before response",
                extra={"crm_method": method, "crm_table": table},
            )
            # Connect/pool failures precede sending the request. Other transport
            # failures cannot prove that a dispatched mutation was rolled back.
            if is_write and not isinstance(
                exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
            ):
                raise _uncertain_write() from None
            raise CrmAdapterError("crm_request_failed", "CRM request failed") from None


def crm_adapter_from_settings() -> CrmAdapter:
    key = settings.supabase_service_role_key
    if not settings.supabase_url or key is None or not key.get_secret_value():
        raise CrmAdapterError("crm_unconfigured", "Supabase CRM is not configured")
    return SupabaseCrmAdapter(
        supabase_url=settings.supabase_url,
        service_role_key=key.get_secret_value(),
        timeout_seconds=settings.tool_gateway_read_timeout_seconds,
        write_timeout_seconds=settings.tool_gateway_write_timeout_seconds,
    )


def _uncertain_write() -> CrmAdapterError:
    return CrmAdapterError(
        "crm_write_uncertain", "CRM write completion could not be confirmed", uncertain=True
    )


def _write_row(response: httpx.Response) -> dict[str, object]:
    try:
        return _single_row(response.json())
    except (ValueError, CrmAdapterError):
        raise _uncertain_write() from None


def _single_row(data: Any) -> dict[str, object]:
    if (
        isinstance(data, list)
        and data
        and isinstance(data[0], dict)
        and isinstance(data[0].get("id"), str)
        and data[0]["id"]
    ):
        return cast(dict[str, object], data[0])
    raise CrmAdapterError("crm_invalid_response", "CRM returned an invalid write response")


def _validate_supabase_url(url: str, *, allow_unsafe_test_url: bool = False) -> None:
    parsed = urlparse(url)
    hostname = parsed.hostname
    if allow_unsafe_test_url:
        return
    if parsed.scheme != "https" or not hostname:
        raise CrmAdapterError("crm_invalid_url", "Supabase URL must use https")
    normalized_host = hostname.rstrip(".").lower()
    if normalized_host in {"localhost", "localhost.localdomain"} or normalized_host.endswith(
        ".localhost"
    ):
        raise CrmAdapterError("crm_invalid_url", "Supabase URL host is not allowed")
    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError:
        return
    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
    ):
        raise CrmAdapterError("crm_invalid_url", "Supabase URL host is not allowed")
