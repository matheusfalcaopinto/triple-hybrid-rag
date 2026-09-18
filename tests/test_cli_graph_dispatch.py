from __future__ import annotations

import json
import sys

import pytest

from triple_hybrid_rag import cli


def test_graph_provenance_command_reaches_runtime_from_public_cli(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thr",
            "graph-provenance-url-health",
            "--tenant",
            "scope-a",
            "--url",
            "https://example.org/source",
            "--json",
        ],
    )
    cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "graph-provenance-url-health"
    assert payload["tenant_id"] == "scope-a"


def test_graph_command_errors_cannot_exit_successfully(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thr",
            "graph-importance-score",
            "--tenant",
            "scope-a",
            "--fact-json",
            "invalid",
            "--json",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
