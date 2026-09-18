from __future__ import annotations

from pathlib import Path

import pytest

from triple_hybrid_rag import agent_skill
from triple_hybrid_rag.cli import main


def test_skill_library_and_cli_work_from_unrelated_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    content = agent_skill.read_agent_skill()
    assert content.startswith("---\nname: triple-hybrid-rag\n")
    assert "occurrence_id" in content
    assert "<file_or_dir>" not in content
    monkeypatch.setattr("sys.argv", ["thr", "skill"])
    main()
    assert capsys.readouterr().out == content


def test_skill_export_preserves_existing_file_and_symlink_target(tmp_path: Path) -> None:
    destination = tmp_path / "SKILL.md"
    assert agent_skill.export_agent_skill(destination) == destination
    assert destination.read_text() == agent_skill.read_agent_skill()
    destination.write_text("user customization")
    with pytest.raises(FileExistsError):
        agent_skill.export_agent_skill(destination)
    link = tmp_path / "alias.md"
    link.symlink_to(destination)
    with pytest.raises(FileExistsError):
        agent_skill.export_agent_skill(link)
    assert destination.read_text() == "user customization"


def test_skill_cli_reports_unwritable_destination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["thr", "skill", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 1
    assert "Agent skill unavailable" in capsys.readouterr().err


def test_installed_skill_resource_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    resource = tmp_path / "skills" / "triple-hybrid-rag" / "SKILL.md"
    resource.parent.mkdir(parents=True)
    resource.write_text("installed resource")
    monkeypatch.setattr(agent_skill, "files", lambda _package: tmp_path)
    assert agent_skill.read_agent_skill() == "installed resource"
