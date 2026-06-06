from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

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
