"""CLI hooks for packaged quality workflows."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from triple_hybrid_rag.testing.cassettes import add_cassette_arguments, run_cassette_command
from triple_hybrid_rag.testing.parity import (
    BehaviorParityTest,
    ParityCaseResult,
    ParityInput,
    ParityRunResult,
    SchemaMigrationTest,
)

CommandRunner = Callable[[Sequence[str] | argparse.Namespace | None], int]


def register_quality_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register quality commands on an existing ``thr`` parser."""

    quality = subparsers.add_parser("quality", help="Run packaged quality contract checks")
    quality_subcommands = quality.add_subparsers(dest="quality_command", required=True)
    cassette = quality_subcommands.add_parser(
        "cassette", help="Validate/replay provider cassette contracts"
    )
    add_cassette_arguments(cassette)

    parity = quality_subcommands.add_parser(
        "parity",
        help="Run a parity contract from a JSON artifact",
    )
    parity.add_argument("artifact", type=Path, help="Path to a parity artifact JSON file")
    parity.add_argument("--json", action="store_true", help="Emit machine-readable result JSON")


def run_quality_command(
    args: argparse.Namespace | Sequence[str] | None = None,
    *,
    runners: Mapping[str, CommandRunner] | None = None,
) -> int:
    """Run a quality subcommand either from parsed args or a direct argv sequence."""

    if isinstance(args, argparse.Namespace):
        command = str(getattr(args, "quality_command", ""))
        if command == "cassette":
            runner = (runners or {}).get("cassette", run_cassette_command)
            return runner(args)
        if command == "parity":
            result = run_parity_artifact(Path(args.artifact))
            if getattr(args, "json", False):
                print(json.dumps(_parity_result_payload(result), sort_keys=True))
            else:
                print(result.diagnostics())
            return 0 if result.passed else 1
        raise ValueError(f"unknown quality command: {command}")

    parser = _build_standalone_parser()
    parsed = parser.parse_args(args)
    if parsed.quality_command == "cassette":
        runner = (runners or {}).get("cassette", run_cassette_command)
        return runner(parsed)
    if parsed.quality_command == "parity":
        result = run_parity_artifact(parsed.artifact)
        if parsed.json:
            print(json.dumps(_parity_result_payload(result), sort_keys=True))
        else:
            print(result.diagnostics())
        return 0 if result.passed else 1
    parser.error("missing quality command")
    return 2


def run_parity_artifact(artifact_path: Path) -> ParityRunResult:
    """Run a packaged parity check from a JSON artifact.

    Supported artifact kinds are deliberately constrained to reusable runtime
    contracts: ``behavior`` compares named output payloads and
    ``schema_migration`` checks row identity/field preservation. The artifact is
    data-only and cannot import arbitrary callables.
    """

    payload = _load_json_object(artifact_path)
    artifact_type = str(payload.get("type") or "behavior")
    if artifact_type == "behavior":
        return _run_behavior_artifact(payload)
    if artifact_type == "schema_migration":
        return _schema_migration_result_as_parity(_run_schema_migration_artifact(payload))
    raise ValueError("parity artifact type must be 'behavior' or 'schema_migration'")


def _run_behavior_artifact(payload: Mapping[str, object]) -> ParityRunResult:
    name = str(payload.get("name") or "artifact parity")
    mode = str(payload.get("mode") or "")
    if mode != "retrieval":
        raise ValueError("behavior parity artifacts must set mode='retrieval'")
    cases_raw = payload.get("cases")
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ValueError("behavior parity artifact requires non-empty cases")
    inputs: list[ParityInput] = []
    old_outputs: dict[str, object] = {}
    new_outputs: dict[str, object] = {}
    seen_names: set[str] = set()
    for index, item in enumerate(cases_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"case {index} must be an object")
        case_name = str(item.get("name") or f"case-{index + 1}")
        if case_name in seen_names:
            raise ValueError(f"duplicate behavior parity case name: {case_name}")
        seen_names.add(case_name)
        if "old_output" not in item or "new_output" not in item:
            raise ValueError(f"case {case_name!r} requires old_output and new_output")
        _validate_retrieval_output_shape(item["old_output"], case_name=case_name, side="old_output")
        _validate_retrieval_output_shape(item["new_output"], case_name=case_name, side="new_output")
        inputs.append(ParityInput(name=case_name, payload=case_name))
        old_outputs[case_name] = item["old_output"]
        new_outputs[case_name] = item["new_output"]

    runner = BehaviorParityTest(
        name=name,
        old_impl=lambda case_name: old_outputs[str(case_name)],
        new_impl=lambda case_name: new_outputs[str(case_name)],
    )
    return runner.run(inputs)


def _validate_retrieval_output_shape(output: object, *, case_name: str, side: str) -> None:
    if not isinstance(output, list):
        raise ValueError(f"case {case_name!r} {side} must be a list of retrieval results")
    for index, item in enumerate(output):
        if not isinstance(item, Mapping):
            raise ValueError(f"case {case_name!r} {side}[{index}] must be an object")
        if "id" not in item and "document_id" not in item and "chunk_id" not in item:
            raise ValueError(
                f"case {case_name!r} {side}[{index}] must include id, document_id, or chunk_id"
            )
        if "score" in item:
            score = item["score"]
            if not isinstance(score, int | float) or isinstance(score, bool):
                raise ValueError(f"case {case_name!r} {side}[{index}].score must be numeric")


def _run_schema_migration_artifact(payload: Mapping[str, object]):
    name = str(payload.get("name") or "schema migration parity")
    before = payload.get("before")
    after = payload.get("after")
    identity_keys = payload.get("identity_keys")
    allowed_changed_fields = payload.get("allowed_changed_fields") or {}
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        raise ValueError("schema_migration artifact requires before and after objects")
    if not isinstance(identity_keys, Mapping):
        raise ValueError("schema_migration artifact requires identity_keys object")
    migration = SchemaMigrationTest(
        name=name,
        before=cast(Mapping[str, Sequence[Mapping[str, object]]], before),
        migrate=lambda _snapshot: cast(dict[str, list[dict[str, object]]], after),
        identity_keys=cast(Mapping[str, Sequence[str]], identity_keys),
        allowed_changed_fields=cast(Mapping[str, Sequence[str]], allowed_changed_fields),
    )
    return migration.run()


def _schema_migration_result_as_parity(result: Any) -> ParityRunResult:
    return ParityRunResult(
        name=result.name,
        cases=(
            ParityCaseResult(
                input_name=result.name,
                old_output=result.before,
                new_output=result.after,
                differences=result.differences,
            ),
        ),
    )


def _parity_result_payload(result: ParityRunResult) -> dict[str, object]:
    return {
        "name": result.name,
        "passed": result.passed,
        "diagnostics": result.diagnostics(),
        "cases": [
            {
                "name": case.input_name,
                "passed": case.passed,
                "differences": [difference.format() for difference in case.differences],
            }
            for case in result.cases
        ],
    }


def _load_json_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("parity artifact must be a JSON object")
    return cast(dict[str, object], payload)


def _build_standalone_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run packaged quality contract checks")
    subcommands = parser.add_subparsers(dest="quality_command", required=True)
    cassette = subcommands.add_parser(
        "cassette", help="Validate/replay provider cassette contracts"
    )
    add_cassette_arguments(cassette)
    parity = subcommands.add_parser("parity", help="Run a parity contract JSON artifact")
    parity.add_argument("artifact", type=Path)
    parity.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run_quality_command(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
