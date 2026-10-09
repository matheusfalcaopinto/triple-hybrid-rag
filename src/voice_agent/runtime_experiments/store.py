from __future__ import annotations

import fcntl
import hashlib
import os
import stat
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Final, assert_never, override

from pydantic import TypeAdapter, ValidationError

from .models import (
    SENSITIVE,
    ArtifactReceipt,
    AssessmentReceipt,
    EvidenceOrigin,
    PreparationReceipt,
    RunManifest,
    RunReport,
    RunStage,
    RunStatus,
)

ZERO_HASH: Final = "0" * 64
Receipt = PreparationReceipt | ArtifactReceipt | AssessmentReceipt
RECEIPT_ADAPTER: Final[TypeAdapter[Receipt]] = TypeAdapter(Receipt)


class ExperimentStoreError(Exception):
    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)

    @override
    def __str__(self) -> str:
        return f"runtime experiment: {self.reason}"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: RunManifest | Receipt) -> bytes:
    return value.model_dump_json(exclude_none=True).encode("utf-8") + b"\n"


def _read_private(path: Path) -> bytes:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ExperimentStoreError("non-regular run file")
        if os.fstat(handle.fileno()).st_mode & 0o077:
            raise ExperimentStoreError("run file is not private")
        return handle.read()


def _create_private(path: Path, content: bytes) -> None:
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb"
    ) as handle:
        _ = handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _safe_content(content: bytes) -> None:
    if SENSITIVE.search(content.decode("utf-8", errors="ignore")):
        raise ExperimentStoreError("sensitive content is not permitted")


class ExperimentStore:
    def __init__(self, run_dir: Path, manifest: RunManifest):
        self.run_dir: Path = run_dir
        self.manifest: RunManifest = manifest
        self.manifest_sha256: str = _digest(_json_bytes(manifest))

    @classmethod
    def prepare(
        cls, run_dir: Path, manifest: RunManifest, inputs: Mapping[str, bytes]
    ) -> ExperimentStore:
        expected = {item.name: item.sha256 for item in manifest.inputs}
        if not expected or set(inputs) != set(expected):
            raise ExperimentStoreError("input inventory is incomplete")
        for name, content in inputs.items():
            _safe_content(content)
            if not content or _digest(content) != expected[name]:
                raise ExperimentStoreError("input digest mismatch")
        run_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        (run_dir / "inputs").mkdir(mode=0o700)
        (run_dir / "artifacts").mkdir(mode=0o700)
        (run_dir / "seals").mkdir(mode=0o700)
        store = cls(run_dir, manifest)
        _create_private(run_dir / "manifest.json", _json_bytes(manifest))
        for name, content in inputs.items():
            _create_private(run_dir / "inputs" / name, content)
        first_receipt = _json_bytes(PreparationReceipt(
            run_id=manifest.run_id, manifest_sha256=store.manifest_sha256,
        ))
        _create_private(run_dir / "receipts.jsonl", first_receipt)
        _create_private(run_dir / "seals" / "0", _digest(first_receipt).encode("ascii"))
        return store

    @classmethod
    def open(cls, run_dir: Path, expected: RunManifest | None = None) -> ExperimentStore:
        if run_dir.is_symlink() or not run_dir.is_dir() or run_dir.stat().st_mode & 0o077:
            raise ExperimentStoreError("run directory is missing or not private")
        try:
            manifest = RunManifest.model_validate_json(_read_private(run_dir / "manifest.json"))
        except (ValidationError, ValueError) as exc:
            raise ExperimentStoreError("invalid manifest") from exc
        store = cls(run_dir, manifest)
        if expected is not None and manifest != expected:
            raise ExperimentStoreError("effective run identity changed")
        _ = store.report()
        return store

    @contextmanager
    def _locked(self, *, exclusive: bool = False) -> Iterator[BinaryIO]:
        with os.fdopen(
            os.open(self.run_dir / "receipts.jsonl", os.O_RDWR | os.O_NOFOLLOW), "r+b"
        ) as handle:
            if os.fstat(handle.fileno()).st_mode & 0o077:
                raise ExperimentStoreError("receipts are not private")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield handle
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _verified(self, handle: BinaryIO) -> tuple[list[Receipt], str]:
        directories = (
            self.run_dir,
            *(self.run_dir / name for name in ("inputs", "artifacts", "seals")),
        )
        for directory in directories:
            if directory.is_symlink() or directory.stat().st_mode & 0o077:
                raise ExperimentStoreError("run directory is not private")
        if _digest(_read_private(self.run_dir / "manifest.json")) != self.manifest_sha256:
            raise ExperimentStoreError("manifest content changed")
        for entry in self.manifest.inputs:
            if _digest(_read_private(self.run_dir / "inputs" / entry.name)) != entry.sha256:
                raise ExperimentStoreError("input content changed")
        _ = handle.seek(0)
        lines = handle.readlines()
        if not lines or any(not line.endswith(b"\n") for line in lines):
            raise ExperimentStoreError("receipt stream is incomplete")
        receipts: list[Receipt] = []
        previous = ZERO_HASH
        for index, line in enumerate(lines):
            if _read_private(self.run_dir / "seals" / str(index)) != _digest(line).encode("ascii"):
                raise ExperimentStoreError("receipt seal changed")
            try:
                receipt = RECEIPT_ADAPTER.validate_json(line)
            except ValidationError as exc:
                raise ExperimentStoreError("invalid receipt schema") from exc
            if (
                receipt.run_id != self.manifest.run_id
                or receipt.manifest_sha256 != self.manifest_sha256
                or receipt.sequence != index
                or receipt.previous_sha256 != previous
            ):
                raise ExperimentStoreError("receipt chain or run identity changed")
            match receipt:
                case PreparationReceipt():
                    if index != 0:
                        raise ExperimentStoreError("unexpected preparation receipt")
                case ArtifactReceipt():
                    content = _read_private(self.run_dir / receipt.path)
                    if len(content) != receipt.size or _digest(content) != receipt.sha256:
                        raise ExperimentStoreError("artifact content changed")
                case AssessmentReceipt():
                    if receipt.artifact_sequence >= index:
                        raise ExperimentStoreError("assessment lacks prior evidence")
                    artifact = receipts[receipt.artifact_sequence]
                    if (
                        not isinstance(artifact, ArtifactReceipt)
                        or artifact.origin != receipt.origin
                    ):
                        raise ExperimentStoreError("assessment provenance mismatch")
                    if (
                        receipt.status == RunStatus.PASS
                        and receipt.stage in {RunStage.PROVIDER_COMPARISON, RunStage.TEN_PERCENT}
                        and receipt.origin != EvidenceOrigin.REAL_PROVIDER
                    ):
                        raise ExperimentStoreError("provider PASS requires provider evidence")
                case _:
                    assert_never(receipt)
            receipts.append(receipt)
            previous = _digest(line)
        if not isinstance(receipts[0], PreparationReceipt):
            raise ExperimentStoreError("preparation receipt is missing")
        if {path.name for path in (self.run_dir / "seals").iterdir()} != {
            str(index) for index in range(len(receipts))
        }:
            raise ExperimentStoreError("receipt seal inventory changed")
        expected_files = {
            receipt.path for receipt in receipts if isinstance(receipt, ArtifactReceipt)
        }
        actual_files = {f"artifacts/{path.name}" for path in (self.run_dir / "artifacts").iterdir()}
        if actual_files != expected_files:
            raise ExperimentStoreError("unreceipted artifact exists")
        return receipts, previous

    def add_artifact(
        self, kind: str, content: bytes, origin: EvidenceOrigin
    ) -> ArtifactReceipt:
        if not content:
            raise ExperimentStoreError("empty evidence is not permitted")
        _safe_content(content)
        with self._locked(exclusive=True) as handle:
            receipts, previous = self._verified(handle)
            path = f"artifacts/{uuid.uuid4().hex}.bin"
            receipt = ArtifactReceipt(
                run_id=self.manifest.run_id, manifest_sha256=self.manifest_sha256,
                sequence=len(receipts), previous_sha256=previous, path=path,
                sha256=_digest(content), size=len(content), origin=origin, kind=kind,
            )
            _create_private(self.run_dir / path, content)
            _create_private(self.run_dir / "seals" / str(receipt.sequence),
                            _digest(_json_bytes(receipt)).encode("ascii"))
            _ = handle.seek(0, os.SEEK_END)
            _ = handle.write(_json_bytes(receipt))
            handle.flush()
            os.fsync(handle.fileno())
            return receipt

    def assess(
        self, stage: RunStage, status: RunStatus, artifact: ArtifactReceipt
    ) -> AssessmentReceipt:
        if status == RunStatus.NOT_RUN:
            raise ExperimentStoreError("NOT_RUN cannot be recorded as an assessment")
        with self._locked(exclusive=True) as handle:
            receipts, previous = self._verified(handle)
            if artifact.sequence >= len(receipts) or receipts[artifact.sequence] != artifact:
                raise ExperimentStoreError("evidence belongs to another run")
            if (
                status == RunStatus.PASS
                and stage in {RunStage.PROVIDER_COMPARISON, RunStage.TEN_PERCENT}
                and artifact.origin != EvidenceOrigin.REAL_PROVIDER
            ):
                raise ExperimentStoreError("provider PASS requires provider evidence")
            receipt = AssessmentReceipt(
                run_id=self.manifest.run_id, manifest_sha256=self.manifest_sha256,
                sequence=len(receipts), previous_sha256=previous, stage=stage,
                status=status, artifact_sequence=artifact.sequence, origin=artifact.origin,
            )
            _create_private(self.run_dir / "seals" / str(receipt.sequence),
                            _digest(_json_bytes(receipt)).encode("ascii"))
            _ = handle.seek(0, os.SEEK_END)
            _ = handle.write(_json_bytes(receipt))
            handle.flush()
            os.fsync(handle.fileno())
            return receipt

    def report(self) -> RunReport:
        with self._locked() as handle:
            receipts, _ = self._verified(handle)
        statuses: dict[str, RunStatus] = {}
        for receipt in receipts:
            if isinstance(receipt, AssessmentReceipt):
                statuses[receipt.stage.value] = receipt.status
        return RunReport(
            run_id=self.manifest.run_id, manifest_sha256=self.manifest_sha256,
            implementation=statuses.get("implementation", RunStatus.NOT_RUN),
            replay=statuses.get("replay", RunStatus.NOT_RUN),
            provider_comparison=statuses.get("provider_comparison", RunStatus.NOT_RUN),
            ten_percent_goal=statuses.get("ten_percent_goal", RunStatus.NOT_RUN),
        )
