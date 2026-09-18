"""Object storage contracts and SDK-lazy adapters.

The local adapter is the default durable implementation for tests and local
development.  The S3-compatible adapter is intentionally a thin scaffold that
accepts an injected client factory and imports no cloud SDK at module import
time.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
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

    def __init__(self, root: str | Path, *, tenant_id: str | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.tenant_id = tenant_id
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
        _validate_bound_tenant(self.tenant_id, tenant_id)
        checksum = hashlib.sha256(content).hexdigest()
        safe_tenant = _tenant_segment(tenant_id)
        safe_name = _safe_segment(name or "object.bin")
        relative_path = Path(safe_tenant) / checksum[:2] / checksum / safe_name
        object_path = self.root / relative_path
        existed = await asyncio.to_thread(_write_new_object, self.root, relative_path, content)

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
        if relative_path.is_absolute() or not relative_path.parts or ".." in relative_path.parts:
            raise ValueError("Object ref escapes storage root")
        _validate_bound_ref_tenant(self.tenant_id, relative_path.parts[0])
        return await asyncio.to_thread(_read_object, self.root, relative_path)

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
        tenant_id: str | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url
        self._client_factory = client_factory
        self.tenant_id = tenant_id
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
        _validate_bound_tenant(self.tenant_id, tenant_id)
        checksum = hashlib.sha256(content).hexdigest()
        key = "/".join(
            part
            for part in (self.prefix, _tenant_segment(tenant_id), checksum, _safe_segment(name))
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
        _validate_s3_bound_ref_tenant(self.prefix, self.tenant_id, key)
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


@contextmanager
def _object_directory(root: Path, relative: Path, *, create: bool) -> Iterator[int]:
    """Pin each directory while traversing; never follow tenant-controlled symlinks."""
    if create:
        root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative.parent.parts:
            if part in {".", "..", ""}:
                raise ValueError("Invalid object directory")
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
            next_descriptor = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor
            )
            os.close(descriptor)
            descriptor = next_descriptor
        yield descriptor
    finally:
        os.close(descriptor)


def _read_from_directory(descriptor: int, name: str) -> bytes:
    file_descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor)
    with os.fdopen(file_descriptor, "rb") as source:
        return source.read()


def _read_object(root: Path, relative: Path) -> bytes:
    with _object_directory(root, relative, create=False) as descriptor:
        return _read_from_directory(descriptor, relative.name)


def _write_new_object(root: Path, relative: Path, content: bytes) -> bool:
    """Publish a fully flushed file exclusively; an existing ref is immutable."""
    with _object_directory(root, relative, create=True) as descriptor:
        temporary = f".pending-{uuid.uuid4().hex}"
        file_descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            mode=0o600,
            dir_fd=descriptor,
        )
        try:
            with os.fdopen(file_descriptor, "wb") as destination:
                destination.write(content)
                destination.flush()
                os.fsync(destination.fileno())
            try:
                os.link(temporary, relative.name, src_dir_fd=descriptor, dst_dir_fd=descriptor)
            except FileExistsError:
                if _read_from_directory(descriptor, relative.name) != content:
                    raise FileExistsError("Object ref collision") from None
                return True
            os.fsync(descriptor)
            return False
        finally:
            os.unlink(temporary, dir_fd=descriptor)


def _local_ref(relative_path: Path) -> str:
    return "object://local/" + quote(relative_path.as_posix())


def _safe_segment(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_", "."} else "-" for char in value)
    return cleaned.strip(".-") or "object"


def _tenant_segment(value: str) -> str:
    """Encode rather than normalize identity; old safe tenant paths stay unchanged."""
    if not value.strip():
        raise ValueError("tenant_id must be non-empty")
    if value in {".", ".."}:
        return "%2E" * len(value)
    return quote(value, safe="-_.")


def _validate_bound_tenant(bound_tenant_id: str | None, tenant_id: str) -> None:
    if bound_tenant_id is not None and tenant_id != bound_tenant_id:
        raise PermissionError("object storage tenant mismatch")


def _validate_bound_ref_tenant(bound_tenant_id: str | None, ref_tenant_segment: str) -> None:
    if bound_tenant_id is not None and ref_tenant_segment != _tenant_segment(bound_tenant_id):
        raise PermissionError("object storage tenant mismatch")


def _validate_s3_bound_ref_tenant(prefix: str, bound_tenant_id: str | None, key: str) -> None:
    if bound_tenant_id is None:
        return
    tenant_segment_start = 0
    if prefix:
        prefix_with_boundary = f"{prefix}/"
        if not key.startswith(prefix_with_boundary):
            raise PermissionError("object storage tenant mismatch")
        tenant_segment_start = len(prefix_with_boundary)
    tenant_segment_end = key.find("/", tenant_segment_start)
    if tenant_segment_end == -1:
        raise PermissionError("object storage tenant mismatch")
    _validate_bound_ref_tenant(bound_tenant_id, key[tenant_segment_start:tenant_segment_end])


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


__all__ = [
    "LocalFileObjectStorage",
    "ObjectPutResult",
    "S3CompatibleObjectStorage",
]
