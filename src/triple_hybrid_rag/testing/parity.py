from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Protocol, cast

JsonLike = None | bool | int | float | str | list["JsonLike"] | dict[str, "JsonLike"]
Implementation = Callable[[Any], object]
Normalizer = Callable[[object], object]
Migration = Callable[[dict[str, list[dict[str, object]]]], dict[str, list[dict[str, object]]]]


class SupportsRun(Protocol):
    def run(self) -> object: ...


@dataclass(frozen=True)
class ParityInput:
    name: str
    payload: object


@dataclass(frozen=True)
class ParityDifference:
    path: str
    old_value: object
    new_value: object
    message: str

    def format(self) -> str:
        return f"{self.path}: {self.message} (old={self.old_value!r}, new={self.new_value!r})"


@dataclass(frozen=True)
class ParityCaseResult:
    input_name: str
    old_output: object
    new_output: object
    differences: tuple[ParityDifference, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.differences

    def diagnostics(self) -> str:
        if self.passed:
            return f"{self.input_name}: parity preserved"
        details = "\n".join(difference.format() for difference in self.differences)
        return f"{self.input_name}: parity regression detected\n{details}"


@dataclass(frozen=True)
class ParityRunResult:
    name: str
    cases: tuple[ParityCaseResult, ...]

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    def diagnostics(self) -> str:
        if self.passed:
            return f"{self.name}: {len(self.cases)} parity case(s) passed"
        failed = [case.diagnostics() for case in self.cases if not case.passed]
        return f"{self.name}: {len(failed)} parity regression(s)\n" + "\n".join(failed)


class ParityTestRunner:
    def __init__(
        self,
        *,
        name: str,
        old_impl: Implementation,
        new_impl: Implementation,
        normalizer: Normalizer | None = None,
        ignored_paths: Sequence[str] = (),
        float_tolerance: float = 1e-6,
    ) -> None:
        self.name = name
        self.old_impl = old_impl
        self.new_impl = new_impl
        self.normalizer = normalizer or normalize_output
        self.ignored_paths = tuple(ignored_paths)
        self.float_tolerance = float_tolerance

    def run(self, inputs: Sequence[ParityInput]) -> ParityRunResult:
        cases: list[ParityCaseResult] = []
        for parity_input in inputs:
            old_output = self.normalizer(self.old_impl(parity_input.payload))
            new_output = self.normalizer(self.new_impl(parity_input.payload))
            differences = tuple(
                _compare_outputs(
                    old_output,
                    new_output,
                    path="$",
                    ignored_paths=self.ignored_paths,
                    float_tolerance=self.float_tolerance,
                )
            )
            cases.append(
                ParityCaseResult(
                    input_name=parity_input.name,
                    old_output=old_output,
                    new_output=new_output,
                    differences=differences,
                )
            )
        return ParityRunResult(name=self.name, cases=tuple(cases))


@dataclass(frozen=True)
class SchemaMigrationResult:
    name: str
    before: dict[str, list[dict[str, object]]]
    after: dict[str, list[dict[str, object]]]
    differences: tuple[ParityDifference, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.differences

    def diagnostics(self) -> str:
        if self.passed:
            return f"{self.name}: migration preserved data integrity"
        details = "\n".join(difference.format() for difference in self.differences)
        return f"{self.name}: migration integrity regression detected\n{details}"


class SchemaMigrationTest:
    def __init__(
        self,
        *,
        name: str,
        before: Mapping[str, Sequence[Mapping[str, object]]],
        migrate: Migration,
        identity_keys: Mapping[str, Sequence[str]],
        allowed_changed_fields: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.name = name
        self.before = _copy_snapshot(before)
        self.migrate = migrate
        self.identity_keys = {table: tuple(keys) for table, keys in identity_keys.items()}
        self.allowed_changed_fields = {
            table: tuple(fields) for table, fields in (allowed_changed_fields or {}).items()
        }

    def run(self) -> SchemaMigrationResult:
        before = _copy_snapshot(self.before)
        after = _copy_snapshot(self.migrate(_copy_snapshot(before)))
        differences = tuple(self._compare_snapshots(before, after))
        return SchemaMigrationResult(
            name=self.name,
            before=before,
            after=after,
            differences=differences,
        )

    def _compare_snapshots(
        self,
        before: Mapping[str, Sequence[Mapping[str, object]]],
        after: Mapping[str, Sequence[Mapping[str, object]]],
    ) -> list[ParityDifference]:
        differences: list[ParityDifference] = []
        for table, before_rows in before.items():
            if table not in after:
                differences.append(
                    ParityDifference(
                        f"$.{table}", before_rows, None, "table missing after migration"
                    )
                )
                continue

            identity_keys = self.identity_keys.get(table)
            if not identity_keys:
                raise ValueError(f"missing identity keys for table {table!r}")

            after_index = _index_rows(table, after[table], identity_keys)
            for before_row in before_rows:
                row_key = _row_identity(before_row, identity_keys)
                row_path = f"$.{table}[{row_key}]"
                after_row = after_index.get(row_key)
                if after_row is None:
                    differences.append(
                        ParityDifference(row_path, before_row, None, "row missing after migration")
                    )
                    continue
                differences.extend(self._compare_row(table, row_path, before_row, after_row))
        return differences

    def _compare_row(
        self,
        table: str,
        row_path: str,
        before_row: Mapping[str, object],
        after_row: Mapping[str, object],
    ) -> list[ParityDifference]:
        differences: list[ParityDifference] = []
        allowed_fields = set(self.allowed_changed_fields.get(table, ()))
        for field_name, before_value in before_row.items():
            if field_name in allowed_fields:
                continue
            if field_name not in after_row:
                differences.append(
                    ParityDifference(
                        f"{row_path}.{field_name}",
                        before_value,
                        None,
                        "field missing after migration",
                    )
                )
                continue
            after_value = after_row[field_name]
            differences.extend(
                _compare_outputs(
                    normalize_output(before_value),
                    normalize_output(after_value),
                    path=f"{row_path}.{field_name}",
                    ignored_paths=(),
                    float_tolerance=0.0,
                )
            )
        return differences


class BehaviorParityTest:
    def __init__(
        self,
        *,
        name: str,
        old_impl: Implementation,
        new_impl: Implementation,
        float_tolerance: float = 1e-6,
    ) -> None:
        self.runner = ParityTestRunner(
            name=name,
            old_impl=old_impl,
            new_impl=new_impl,
            normalizer=normalize_retrieval_payload,
            float_tolerance=float_tolerance,
        )

    def run(self, inputs: Sequence[ParityInput]) -> ParityRunResult:
        return self.runner.run(inputs)


def normalize_output(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return normalize_output(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): normalize_output(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, tuple | list):
        return [normalize_output(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def normalize_retrieval_payload(value: object) -> object:
    normalized = normalize_output(value)
    if isinstance(normalized, Mapping) and "results" in normalized:
        payload = dict(normalized)
        results = cast(object, payload["results"])
        payload["results"] = _normalize_retrieval_results(results)
        return payload
    return {"results": _normalize_retrieval_results(normalized)}


def _normalize_retrieval_results(value: object) -> list[dict[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise TypeError("retrieval payload must be a sequence of result mappings")

    results: list[dict[str, object]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(f"retrieval result at index {index} is not a mapping")
        result = cast(Mapping[str, object], item)
        result_id = result.get("id", result.get("chunk_id", result.get("document_id")))
        if result_id is None:
            raise ValueError(f"retrieval result at index {index} has no stable id")
        raw_score = result.get("score", 0.0)
        if not isinstance(raw_score, int | float | str):
            raise TypeError(f"retrieval result at index {index} has a non-numeric score")
        normalized_result: dict[str, object] = {
            "id": str(result_id),
            "score": round(float(raw_score), 6),
        }
        for field_name in ("document_id", "chunk_id", "channel", "text", "metadata"):
            if field_name in result:
                normalized_result[field_name] = normalize_output(result[field_name])
        results.append(normalized_result)
    return results


def _compare_outputs(
    old_value: object,
    new_value: object,
    *,
    path: str,
    ignored_paths: Sequence[str],
    float_tolerance: float,
) -> list[ParityDifference]:
    if _is_ignored(path, ignored_paths):
        return []
    if isinstance(old_value, Mapping) and isinstance(new_value, Mapping):
        return _compare_mappings(old_value, new_value, path, ignored_paths, float_tolerance)
    if _is_sequence(old_value) and _is_sequence(new_value):
        return _compare_sequences(
            cast(Sequence[object], old_value),
            cast(Sequence[object], new_value),
            path,
            ignored_paths,
            float_tolerance,
        )
    if isinstance(old_value, float | int) and isinstance(new_value, float | int):
        if abs(float(old_value) - float(new_value)) <= float_tolerance:
            return []
        return [ParityDifference(path, old_value, new_value, "numeric value changed")]
    if old_value != new_value:
        return [ParityDifference(path, old_value, new_value, "value changed")]
    return []


def _compare_mappings(
    old_value: Mapping[object, object],
    new_value: Mapping[object, object],
    path: str,
    ignored_paths: Sequence[str],
    float_tolerance: float,
) -> list[ParityDifference]:
    differences: list[ParityDifference] = []
    old_keys = {str(key): key for key in old_value}
    new_keys = {str(key): key for key in new_value}
    for key in sorted(old_keys.keys() - new_keys.keys()):
        key_path = f"{path}.{key}"
        if not _is_ignored(key_path, ignored_paths):
            differences.append(
                ParityDifference(key_path, old_value[old_keys[key]], None, "key missing")
            )
    for key in sorted(new_keys.keys() - old_keys.keys()):
        key_path = f"{path}.{key}"
        if not _is_ignored(key_path, ignored_paths):
            differences.append(
                ParityDifference(key_path, None, new_value[new_keys[key]], "unexpected key")
            )
    for key in sorted(old_keys.keys() & new_keys.keys()):
        differences.extend(
            _compare_outputs(
                old_value[old_keys[key]],
                new_value[new_keys[key]],
                path=f"{path}.{key}",
                ignored_paths=ignored_paths,
                float_tolerance=float_tolerance,
            )
        )
    return differences


def _compare_sequences(
    old_value: Sequence[object],
    new_value: Sequence[object],
    path: str,
    ignored_paths: Sequence[str],
    float_tolerance: float,
) -> list[ParityDifference]:
    differences: list[ParityDifference] = []
    if len(old_value) != len(new_value):
        differences.append(ParityDifference(path, len(old_value), len(new_value), "length changed"))
    for index, (old_item, new_item) in enumerate(zip(old_value, new_value, strict=False)):
        differences.extend(
            _compare_outputs(
                old_item,
                new_item,
                path=f"{path}[{index}]",
                ignored_paths=ignored_paths,
                float_tolerance=float_tolerance,
            )
        )
    return differences


def _copy_snapshot(
    snapshot: Mapping[str, Sequence[Mapping[str, object]]],
) -> dict[str, list[dict[str, object]]]:
    return {
        table: [cast(dict[str, object], normalize_output(row)) for row in rows]
        for table, rows in snapshot.items()
    }


def _index_rows(
    table: str,
    rows: Sequence[Mapping[str, object]],
    identity_keys: Sequence[str],
) -> dict[str, Mapping[str, object]]:
    index: dict[str, Mapping[str, object]] = {}
    for row in rows:
        row_key = _row_identity(row, identity_keys)
        if row_key in index:
            raise ValueError(f"duplicate identity {row_key!r} in table {table!r}")
        index[row_key] = row
    return index


def _row_identity(row: Mapping[str, object], identity_keys: Sequence[str]) -> str:
    missing = [key for key in identity_keys if key not in row]
    if missing:
        raise ValueError(f"row missing identity keys: {', '.join(missing)}")
    return "|".join(f"{key}={row[key]!r}" for key in identity_keys)


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray)


def _is_ignored(path: str, ignored_paths: Sequence[str]) -> bool:
    return any(
        path == ignored_path or path.startswith(f"{ignored_path}.")
        for ignored_path in ignored_paths
    )
