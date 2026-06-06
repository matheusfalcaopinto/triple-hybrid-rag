from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol, cast


class _TestsConftestModule(Protocol):
    def pytest_addoption(self, parser: object) -> None: ...


class _FakeGroup:
    def __init__(self) -> None:
        self.options: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def addoption(self, *args: str, **kwargs: object) -> None:
        self.options.append((args, kwargs))


class _FakeParser:
    def __init__(self) -> None:
        self.group: _FakeGroup = _FakeGroup()

    def getgroup(self, _name: str) -> _FakeGroup:
        return self.group


def _load_tests_conftest() -> _TestsConftestModule:
    module_path = Path(__file__).with_name("conftest.py")
    spec = importlib.util.spec_from_file_location("tests_root_conftest", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(_TestsConftestModule, cast(object, module))


def test_pytest_addoption_registers_vcr_compat_options() -> None:
    module = _load_tests_conftest()
    parser = _FakeParser()

    module.pytest_addoption(parser)

    option_names = [args[0] for args, _kwargs in parser.group.options]
    assert "--record-mode" in option_names
    assert "--block-network" in option_names
