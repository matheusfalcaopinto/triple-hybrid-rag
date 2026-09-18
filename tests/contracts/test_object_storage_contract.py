from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import cast
from urllib.parse import unquote, urlparse

import pytest

from triple_hybrid_rag.contracts import ObjectStorageProtocol
from triple_hybrid_rag.object_storage import LocalFileObjectStorage, S3CompatibleObjectStorage
from triple_hybrid_rag.providers import create_object_storage_provider


def _load_fake_providers_module() -> ModuleType:
    module_path = Path(__file__).parent / "fake_providers.py"
    spec = importlib.util.spec_from_file_location("test_object_storage_fakes", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


install_no_network_guard = _load_fake_providers_module().install_no_network_guard


@pytest.mark.asyncio
async def test_local_filesystem_object_storage_round_trips_bytes(tmp_path: Path) -> None:
    storage = LocalFileObjectStorage(tmp_path / "objects")

    ref = await storage.put_object(b"policy bytes", tenant_id="tenant-a", name="policy.txt")

    assert isinstance(storage, ObjectStorageProtocol)
    assert ref.startswith("object://local/")
    assert await storage.get_object(ref) == b"policy bytes"


@pytest.mark.asyncio
async def test_local_filesystem_object_storage_is_content_addressed(tmp_path: Path) -> None:
    storage = LocalFileObjectStorage(tmp_path / "objects")

    first = await storage.put_object_with_result(
        b"same bytes", tenant_id="tenant-a", name="doc.txt"
    )
    second = await storage.put_object_with_result(
        b"same bytes", tenant_id="tenant-a", name="doc.txt"
    )

    assert first.ref == second.ref
    assert not first.existed
    assert second.existed
    assert await storage.get_object(first.ref) == b"same bytes"


@pytest.mark.asyncio
async def test_local_objects_keep_distinct_tenant_names(tmp_path: Path) -> None:
    storage = LocalFileObjectStorage(tmp_path / "objects")
    tenants = ("tenant a", "tenant-a", "tenant/a", "tenant%2Fa", ".", "..")
    refs = [await storage.put_object(b"same", tenant_id=t, name="doc") for t in tenants]
    assert len(set(refs)) == len(tenants)
    assert await asyncio.gather(*(storage.get_object(ref) for ref in refs)) == [b"same"] * len(refs)


@pytest.mark.asyncio
@pytest.mark.parametrize("symlink_kind", ["directory", "file"])
async def test_local_objects_never_follow_symlinks(tmp_path: Path, symlink_kind: str) -> None:
    root = tmp_path / "objects"
    storage = LocalFileObjectStorage(root)
    content = b"secret source"
    checksum = hashlib.sha256(content).hexdigest()
    target = tmp_path / "outside"
    target.mkdir()
    object_parent = root / "tenant-a" / checksum[:2] / checksum
    if symlink_kind == "directory":
        root.mkdir()
        (root / "tenant-a").symlink_to(target, target_is_directory=True)
    else:
        object_parent.mkdir(parents=True)
        (target / "doc").write_bytes(b"untouched")
        (object_parent / "doc").symlink_to(target / "doc")
    with pytest.raises((OSError, ValueError)):
        await storage.put_object(content, tenant_id="tenant-a", name="doc")
    assert list(target.iterdir()) == ([] if symlink_kind == "directory" else [target / "doc"])
    if symlink_kind == "file":
        assert (target / "doc").read_bytes() == b"untouched"


@pytest.mark.asyncio
async def test_local_objects_publish_concurrent_writes_atomically(tmp_path: Path) -> None:
    storage = LocalFileObjectStorage(tmp_path / "objects")
    content = b"durable source" * 10000
    writes = await asyncio.gather(
        *(storage.put_object_with_result(content, tenant_id="a", name="doc") for _ in range(12))
    )
    assert len({row.ref for row in writes}) == 1
    assert sum(not row.existed for row in writes) == 1
    assert await storage.get_object(writes[0].ref) == content
    assert not list((tmp_path / "objects").rglob(".pending-*"))


def test_s3_compatible_adapter_is_import_safe_without_boto3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_no_network_guard(monkeypatch)
    sys.modules.pop("boto3", None)

    module = importlib.import_module("triple_hybrid_rag.object_storage")
    storage = module.S3CompatibleObjectStorage(bucket="rag-bucket")

    assert storage.capabilities.requires_network is True


def test_s3_factory_is_blocked_by_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    install_no_network_guard(monkeypatch)
    monkeypatch.setenv("NO_NETWORK", "1")

    with pytest.raises(ValueError, match="NO_NETWORK"):
        create_object_storage_provider(provider_name="s3", metadata={"bucket": "rag-bucket"})


@pytest.mark.asyncio
async def test_s3_scaffold_uses_injected_client_without_importing_sdk() -> None:
    class FakeBody:
        def __init__(self, content: bytes) -> None:
            self.content = content

        def read(self) -> bytes:
            return self.content

    class FakeS3Client:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {}

        def put_object(self, **kwargs: object) -> None:
            self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))] = cast(bytes, kwargs["Body"])

        def get_object(self, **kwargs: object) -> dict[str, FakeBody]:
            return {"Body": FakeBody(self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))])}

    client = FakeS3Client()
    storage = S3CompatibleObjectStorage(bucket="rag-bucket", client_factory=lambda: client)

    ref = await storage.put_object(b"bytes", tenant_id="tenant-a", name="source.pdf")

    assert ref.startswith("s3://rag-bucket/")
    assert await storage.get_object(ref) == b"bytes"


@pytest.mark.asyncio
async def test_bound_local_storage_rejects_cross_tenant_write_before_io(tmp_path: Path) -> None:
    root = tmp_path / "objects"
    storage = LocalFileObjectStorage(root, tenant_id="tenant-a")

    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.put_object(b"foreign", tenant_id="tenant-b", name="doc.txt")

    assert not root.exists()


@pytest.mark.asyncio
async def test_bound_local_storage_rejects_cross_tenant_ref_before_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_a = LocalFileObjectStorage(tmp_path / "objects", tenant_id="tenant-a")
    storage_b = LocalFileObjectStorage(tmp_path / "objects", tenant_id="tenant-b")
    ref = await storage_a.put_object(b"private", tenant_id="tenant-a", name="doc.txt")
    read_calls = 0

    def fail_read(*_args: object) -> bytes:
        nonlocal read_calls
        read_calls += 1
        raise AssertionError("cross-tenant get should be rejected before local read IO")

    module = importlib.import_module("triple_hybrid_rag.object_storage")
    monkeypatch.setattr(module, "_read_object", fail_read)

    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage_b.get_object(ref)

    assert read_calls == 0
    monkeypatch.undo()
    assert await storage_a.get_object(ref) == b"private"


@pytest.mark.asyncio
async def test_bound_local_storage_compares_encoded_tenant_segment_once(tmp_path: Path) -> None:
    tenant_id = "tenant/a %2F ."
    storage = LocalFileObjectStorage(tmp_path / "objects", tenant_id=tenant_id)

    ref = await storage.put_object(b"encoded", tenant_id=tenant_id, name="source name.txt")

    assert await storage.get_object(ref) == b"encoded"
    assert "%252F" in ref
    with pytest.raises(PermissionError, match="tenant mismatch"):
        await LocalFileObjectStorage(tmp_path / "objects", tenant_id="tenant/a").get_object(ref)


@pytest.mark.asyncio
async def test_unbound_local_storage_preserves_legacy_cross_tenant_reads(tmp_path: Path) -> None:
    storage = LocalFileObjectStorage(tmp_path / "objects")
    ref = await storage.put_object(b"legacy", tenant_id="tenant-a", name="doc.txt")

    assert await storage.get_object(ref) == b"legacy"


@pytest.mark.asyncio
async def test_local_object_storage_factory_binds_context_tenant(tmp_path: Path) -> None:
    storage = create_object_storage_provider(
        provider_name="local",
        tenant_id="tenant-a",
        metadata={"root": str(tmp_path / "objects")},
    )
    assert isinstance(storage, LocalFileObjectStorage)

    ref = await storage.put_object(b"owned", tenant_id="tenant-a", name="doc.txt")

    assert await storage.get_object(ref) == b"owned"
    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.put_object(b"foreign", tenant_id="tenant-b", name="doc.txt")


class CountingS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.put_calls = 0
        self.get_calls = 0

    def put_object(self, **kwargs: object) -> None:
        self.put_calls += 1
        self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))] = cast(bytes, kwargs["Body"])

    def get_object(self, **kwargs: object) -> dict[str, FakeS3Body]:
        self.get_calls += 1
        return {"Body": FakeS3Body(self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))])}


class FakeS3Body:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def read(self) -> bytes:
        return self.content


@pytest.mark.asyncio
async def test_bound_s3_storage_rejects_cross_tenant_write_and_get_before_sdk() -> None:
    client_created = False

    def client_factory() -> CountingS3Client:
        nonlocal client_created
        client_created = True
        return CountingS3Client()

    storage = S3CompatibleObjectStorage(
        bucket="rag-bucket",
        prefix="tenant/prefix",
        client_factory=client_factory,
        tenant_id="tenant-a",
    )

    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.put_object(b"foreign", tenant_id="tenant-b", name="doc.txt")
    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.get_object("s3://rag-bucket/tenant/prefix/tenant-b/checksum/doc.txt")
    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.get_object("s3://rag-bucket/tenant/prefix/tenant-a-extra/checksum/doc.txt")
    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.get_object("s3://rag-bucket/different/prefix/tenant-a/checksum/doc.txt")

    assert client_created is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "tenant_id"),
    [
        ("", "tenant-a"),
        ("tenant/prefix", "tenant/a"),
        ("one//two", "tenant%2Fa"),
        ("space prefix/%25literal", "tenant a"),
        ("dots", "."),
        ("dotdot", ".."),
    ],
)
async def test_bound_s3_storage_round_trips_exact_prefix_and_encoded_tenant_segments(
    prefix: str, tenant_id: str
) -> None:
    client = CountingS3Client()
    storage = S3CompatibleObjectStorage(
        bucket="rag-bucket",
        prefix=prefix,
        client_factory=lambda: client,
        tenant_id=tenant_id,
    )

    ref = await storage.put_object(b"bytes", tenant_id=tenant_id, name="source.pdf")

    assert ref.startswith("s3://rag-bucket/")
    key = unquote(urlparse(ref).path.lstrip("/"))
    expected_prefix = prefix.strip("/")
    expected_tenant_segment = quote_tenant_for_assertion(tenant_id)
    if expected_prefix:
        assert key.startswith(f"{expected_prefix}/{expected_tenant_segment}/")
    else:
        assert key.startswith(f"{expected_tenant_segment}/")
    assert await storage.get_object(ref) == b"bytes"
    assert client.put_calls == 1
    assert client.get_calls == 1


@pytest.mark.asyncio
async def test_s3_storage_factory_binds_context_tenant_and_preserves_ref_shape() -> None:
    client = CountingS3Client()
    storage = create_object_storage_provider(
        provider_name="s3",
        tenant_id="tenant/a",
        metadata={
            "bucket": "rag-bucket",
            "prefix": "tenant",
            "client_factory": lambda: client,
        },
    )
    assert isinstance(storage, S3CompatibleObjectStorage)

    ref = await storage.put_object(b"bytes", tenant_id="tenant/a", name="source.pdf")

    assert ref.startswith("s3://rag-bucket/")
    assert "%252F" in ref
    assert await storage.get_object(ref) == b"bytes"
    with pytest.raises(PermissionError, match="tenant mismatch"):
        await storage.get_object(ref.replace("tenant%252Fa", "tenant-a", 1))
    assert client.put_calls == 1
    assert client.get_calls == 1


def quote_tenant_for_assertion(tenant_id: str) -> str:
    module = importlib.import_module("triple_hybrid_rag.object_storage")
    return cast(str, module._tenant_segment(tenant_id))
