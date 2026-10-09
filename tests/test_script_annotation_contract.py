from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPT_CONTRACTS = {
    "scripts/manual_token_harness.py": {
        "source_sha256": "44c7d73579aa9aa962118395080a099eddfb0badd6fd14d228ee0b952d9f0d64",
        "normalized_ast_sha256": "cc0126b980287e7b1061e091f16e8d1a38bbf22707fa0421635dfa4a24810dcd",
    },
    "tool_tests/harness/scenarios.py": {
        "source_sha256": "4e570d31a6d1e16864b836c7c1562d8f47f21ceae902aa6ab2878654d3b697fa",
        "normalized_ast_sha256": "7c3a7d2aa7a14f686a1ec3208322eb4d5f5ac511e9d825c7049d9fad0a6d7139",
    },
    "tool_tests/harness/executor.py": {
        # C09D intentionally adds partial-start rollback and owned-table restoration.
        # The pre-change C09A contract is preserved in .omx/context/c09d-before-20260911.
        "source_sha256": "01f2b777db47d30850f769441fc162aacc013cee80ec2884234f30963110035a",
        "normalized_ast_sha256": "03d72b8ba61f1224ba749204bbd7d4e39b03f8f2c9fe3aaf64f8bfdf26208634",
    },
}

# Deliberate behavior changes need review and a conscious snapshot update.


class _ExecutableAstNormalizer(ast.NodeTransformer):
    """Strip only the annotation-only surface approved for C09A."""

    def _clear_signature_annotations[
        FunctionNode: (ast.FunctionDef, ast.AsyncFunctionDef)
    ](self, node: FunctionNode) -> FunctionNode:
        self.generic_visit(node)
        node.returns = None
        args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        for arg in args:
            arg.annotation = None
        if node.args.vararg is not None:
            node.args.vararg.annotation = None
        if node.args.kwarg is not None:
            node.args.kwarg.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._clear_signature_annotations(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._clear_signature_annotations(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.Assign | ast.Pass:
        self.generic_visit(node)
        if node.value is None:
            return ast.copy_location(ast.Pass(), node)
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def _stable_ast_payload(value: object) -> object:
    if isinstance(value, ast.AST):
        return {
            "node": value.__class__.__name__,
            "fields": [
                [field_name, _stable_ast_payload(getattr(value, field_name))]
                for field_name in value._fields
            ],
        }
    if isinstance(value, list | tuple):
        return [_stable_ast_payload(item) for item in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    if isinstance(value, bytes):
        return {"bytes": list(value)}
    raise TypeError(f"Unsupported AST payload value: {type(value).__name__}")


def _normalized_executable_ast_sha256(source: str, filename: str) -> str:
    tree = ast.parse(source, filename=filename)
    normalized = _ExecutableAstNormalizer().visit(tree)
    if filename == "tool_tests/harness/executor.py":
        normalized.body = _without_single_approved_traceback_import(normalized.body)
    ast.fix_missing_locations(normalized)
    payload = json.dumps(
        _stable_ast_payload(normalized),
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _without_single_approved_traceback_import(
    body: list[ast.stmt],
) -> list[ast.stmt]:
    skipped = False
    normalized_body = []
    for stmt in body:
        if (
            not skipped
            and isinstance(stmt, ast.ImportFrom)
            and stmt.level == 0
            and stmt.module == "types"
            and len(stmt.names) == 1
            and stmt.names[0].name == "TracebackType"
            and stmt.names[0].asname is None
        ):
            skipped = True
            continue
        normalized_body.append(stmt)
    return normalized_body


def _source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _replace_once(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1
    return source.replace(old, new, 1)


@pytest.mark.parametrize("path", SCRIPT_CONTRACTS)
def test_current_source_matches_annotation_normalized_executable_contract(path: str) -> None:
    expected = SCRIPT_CONTRACTS[path]["normalized_ast_sha256"]

    assert _normalized_executable_ast_sha256(_source(path), path) == expected


def test_normalizer_ignores_only_planned_annotation_surface() -> None:
    before = (
        "from __future__ import annotations\n"
        "\n"
        "email_error_tokens = ('smtp', 'stub')\n"
        "async def call_tool(self, frames, exc_type, exc, tb, *, marker=None):\n"
        "    return send(frames, exc_type, exc, tb, marker)\n"
    )
    after = (
        "from __future__ import annotations\n"
        "from types import TracebackType\n"
        "\n"
        "email_error_tokens: tuple[str, ...] = ('smtp', 'stub')\n"
        "async def call_tool(\n"
        "    self,\n"
        "    frames: object,\n"
        "    exc_type: type[BaseException] | None,\n"
        "    exc: BaseException | None,\n"
        "    tb: TracebackType | None,\n"
        "    *,\n"
        "    marker: str | None = None,\n"
        ") -> None:\n"
        "    return send(frames, exc_type, exc, tb, marker)\n"
    )

    assert _normalized_executable_ast_sha256(
        before, "tool_tests/harness/executor.py"
    ) == _normalized_executable_ast_sha256(after, "tool_tests/harness/executor.py")


def test_contract_detects_body_mutation() -> None:
    path = "scripts/manual_token_harness.py"
    mutated_source = _replace_once(
        _source(path),
        "            return \"/quit\"\n",
        "            return \"/exit\"\n",
    )

    assert (
        _normalized_executable_ast_sha256(mutated_source, path)
        != SCRIPT_CONTRACTS[path]["normalized_ast_sha256"]
    )


def test_contract_detects_call_argument_mutation() -> None:
    path = "scripts/manual_token_harness.py"
    mutated_source = _replace_once(
        _source(path),
        "    load_dotenv(dotenv_path=str(env_path), override=False)\n",
        "    load_dotenv(dotenv_path=str(env_path), override=True)\n",
    )

    assert (
        _normalized_executable_ast_sha256(mutated_source, path)
        != SCRIPT_CONTRACTS[path]["normalized_ast_sha256"]
    )


def test_contract_detects_default_value_mutation() -> None:
    path = "scripts/manual_token_harness.py"
    mutated_source = _replace_once(
        _source(path),
        "    def __init__(self, *, show_marks: bool = False) -> None:\n",
        "    def __init__(self, *, show_marks: bool = True) -> None:\n",
    )

    assert (
        _normalized_executable_ast_sha256(mutated_source, path)
        != SCRIPT_CONTRACTS[path]["normalized_ast_sha256"]
    )


def test_contract_detects_runtime_import_mutation() -> None:
    path = "scripts/manual_token_harness.py"
    mutated_source = _replace_once(
        _source(path),
        "import uuid\n",
        "import uuid\nimport webbrowser\n",
    )

    assert (
        _normalized_executable_ast_sha256(mutated_source, path)
        != SCRIPT_CONTRACTS[path]["normalized_ast_sha256"]
    )


def test_contract_detects_decorator_mutation() -> None:
    path = "scripts/manual_token_harness.py"
    mutated_source = _replace_once(
        _source(path),
        "    async def send(self, payload: bytes) -> None:\n",
        "    @staticmethod\n    async def send(self, payload: bytes) -> None:\n",
    )

    assert (
        _normalized_executable_ast_sha256(mutated_source, path)
        != SCRIPT_CONTRACTS[path]["normalized_ast_sha256"]
    )
