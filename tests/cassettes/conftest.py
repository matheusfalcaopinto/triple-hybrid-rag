"""Pytest VCR configuration for repository-local cassettes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest


class _CassettePolicyModule(Protocol):
    def build_vcr_config(self, cassette_dir: Path | None = None) -> dict[str, object]: ...


def _load_cassette_policy() -> ModuleType:
    module_path = Path(__file__).with_name("cassette_policy.py")
    spec = importlib.util.spec_from_file_location("tests_cassette_policy", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cassette_policy = cast(_CassettePolicyModule, cast(object, _load_cassette_policy()))


@pytest.fixture(scope="session")
def vcr_config() -> dict[str, object]:
    return _cassette_policy.build_vcr_config()
