"""Object storage contracts and SDK-lazy adapters.

The local adapter is the default durable implementation for tests and local
development.  The S3-compatible adapter is intentionally a thin scaffold that
accepts an injected client factory and imports no cloud SDK at module import
time.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import quote, unquote, urlparse

from triple_hybrid_rag.contracts import ProviderCapabilities, ProviderKind


@dataclass(frozen=True)
class ObjectPutResult:
    """Outcome metadata for a source-object write."""

    ref: str
    checksum: str
    size_bytes: int
    existed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class S3ClientProtocol(Protocol):
    """Minimal async/sync client surface used by the S3 scaffold."""

    def put_object(self, **kwargs: Any) -> Any: ...

    def get_object(self, **kwargs: Any) -> Any: ...


class LocalFileObjectStorage:
    """Tenant-scoped content-addressed object storage on the local filesystem."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.capabilities = ProviderCapabilities(
            provider_name="local-filesystem",
            provider_kind=ProviderKind.STORE,
            version="object-storage-v1",
            input_modalities=["bytes"],
            output_modalities=["object_ref"],
            requires_network=False,
        )

    async def put_object(self, content: bytes, *, tenant_id: str, name: str) -> str:
        """Persist bytes under a checksum-derived path without overwriting mismatches."""

        return (await self.put_object_with_result(content, tenant_id=tenant_id, name=name)).ref

    async def put_object_with_result(
        self, content: bytes, *, tenant_id: str, name: str
    ) -> ObjectPutResult:
        checksum = hashlib.sha256(content).hexdigest()
        safe_tenant = _safe_segment(tenant_id)
        safe_name = _safe_segment(name or "object.bin")
        relative_path = Path(safe_tenant) / checksum[:2] / checksum / safe_name
        object_path = self.root / relative_path
        existed = object_path.exists()

        if existed:
            existing = await asyncio.to_thread(object_path.read_bytes)
            if hashlib.sha256(existing).hexdigest() != checksum:
                raise FileExistsError(f"object ref collision for {object_path}")
        else:
            await asyncio.to_thread(_write_new_object, object_path, content)

        return ObjectPutResult(
            ref=_local_ref(relative_path),
            checksum=checksum,
            size_bytes=len(content),
            existed=existed,
            metadata={"path": str(object_path)},
        )

    async def get_object(self, ref: str) -> bytes:
        parsed = urlparse(ref)
        if parsed.scheme != "object" or parsed.netloc != "local":
            raise ValueError(f"Unsupported local object ref: {ref}")
        relative_path = Path(unquote(parsed.path.lstrip("/")))
        object_path = (self.root / relative_path).resolve()
        if not object_path.is_relative_to(self.root):
            raise ValueError("Object ref escapes storage root")
        return await asyncio.to_thread(object_path.read_bytes)

    async def close(self) -> None:
        return None


class S3CompatibleObjectStorage:
    """S3-compatible object storage scaffold with lazy, injected client activation."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        client_factory: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url
        self._client_factory = client_factory
        self._client: Any | None = None
        self.capabilities = ProviderCapabilities(
            provider_name="s3-compatible",
            provider_kind=ProviderKind.STORE,
            version="object-storage-v1",
            input_modalities=["bytes"],
            output_modalities=["object_ref"],
            requires_network=True,
            metadata={"bucket": bucket, "endpoint_url": endpoint_url},
        )

    async def put_object(self, content: bytes, *, tenant_id: str, name: str) -> str:
        checksum = hashlib.sha256(content).hexdigest()
        key = "/".join(
            part
            for part in (self.prefix, _safe_segment(tenant_id), checksum, _safe_segment(name))
            if part
        )
        client = self._get_client()
        await _maybe_await(client.put_object(Bucket=self.bucket, Key=key, Body=content))
        return f"s3://{self.bucket}/{quote(key)}"

    async def get_object(self, ref: str) -> bytes:
        parsed = urlparse(ref)
        if parsed.scheme != "s3" or parsed.netloc != self.bucket:
            raise ValueError(f"Unsupported S3 object ref: {ref}")
        key = unquote(parsed.path.lstrip("/"))
        response = await _maybe_await(self._get_client().get_object(Bucket=self.bucket, Key=key))
        body = response["Body"]
        data = body.read()
        return cast(bytes, await _maybe_await(data))

    async def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await _maybe_await(close())

    def _get_client(self) -> Any:
        if self._client is None:
            if self._client_factory is None:
                raise RuntimeError(
                    "S3 client factory is required before network object storage use"
                )
            self._client = self._client_factory()
        return self._client


def _write_new_object(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _local_ref(relative_path: Path) -> str:
    return "object://local/" + quote(relative_path.as_posix())


def _safe_segment(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_", "."} else "-" for char in value)
    return cleaned.strip(".-") or "object"


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


__all__ = [
    "LocalFileObjectStorage",
    "ObjectPutResult",
    "S3CompatibleObjectStorage",
]
