"""Candidate orchestration contracts, not evidence of a hosted all-gate run."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import ci_candidate

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_FILES = (
    "pyproject.toml", "uv.lock", "backend/pyproject.toml", "backend/uv.lock",
    "frontend/frontend-mookup/package.json",
    "frontend/frontend-mookup/package-lock.json", "scripts/verify_p0_p1.sh",
)


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1",
             "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "CI fixture",
             "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
             "GIT_COMMITTER_NAME": "CI fixture",
             "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}, timeout=10,
    )
    return result.stdout.strip()


def commit_fixture(root: Path, files: tuple[str, ...]) -> str:
    root.mkdir()
    git(root, "init", "-q")
    for relative in files:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-qm", "Create isolated candidate fixture")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def candidate(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    root, engine = tmp_path / "product", tmp_path / "engine"
    product_sha = commit_fixture(root, PRODUCT_FILES)
    engine_sha = commit_fixture(engine, ("pyproject.toml", "uv.lock"))
    env = {
        "PATH": os.environ["PATH"], "CI_PRODUCT_SHA": product_sha,
        "CI_ENGINE_SHA": engine_sha, "CI_ENGINE_REPOSITORY": "reviewed/engine",
        "CI_PLAYWRIGHT_VERSION": "1.58.2", "OPENCALL_ROOT": str(engine),
    }
    executable = tmp_path / "tool"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    for key in ("VOICE_AGENT_PYTHON", "BACKEND_PYTHON", "OPENCALL_PYTHON",
                "CHROME_EXECUTABLE_PATH"):
        env[key] = str(executable)
    browser_module = tmp_path / "playwright"
    browser_module.mkdir()
    (browser_module / "index.mjs").write_text("export {};\n", encoding="utf-8")
    env["PLAYWRIGHT_MODULE_PATH"] = str(browser_module)
    return root, engine, env


@pytest.mark.parametrize(("key", "value"), [
    ("CI_ENGINE_REPOSITORY", ""), ("CI_ENGINE_REPOSITORY", "https://host/owner/repo"),
    ("CI_ENGINE_REPOSITORY", "owner/repo/extra"), ("CI_ENGINE_REPOSITORY", "-o/repo"),
    ("CI_ENGINE_REPOSITORY", "owner/$(touch bad)"),
    ("CI_ENGINE_SHA", "main"), ("CI_ENGINE_SHA", "a" * 39),
    ("CI_ENGINE_SHA", "a" * 40 + "\n"), ("CI_ENGINE_SHA", "G" * 40),
    ("CI_PLAYWRIGHT_VERSION", "latest"), ("CI_PLAYWRIGHT_VERSION", "^1.58.2"),
    ("CI_PLAYWRIGHT_VERSION", "1.58.2 --ignore-scripts"),
])
def test_dispatch_input_rejected_before_checkout(
    candidate: tuple[Path, Path, dict[str, str]], key: str, value: str,
) -> None:
    _, _, env = candidate
    env[key] = value
    with pytest.raises(ValueError):
        ci_candidate.validate_inputs(env)


def test_clean_committed_snapshot_passes(candidate: tuple[Path, Path, dict[str, str]]) -> None:
    root, engine, env = candidate
    ci_candidate.validate_inputs(env)
    ci_candidate.validate_snapshot(root, engine, env)


def test_inputs_cli_does_not_need_a_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "environ", {
        "CI_ENGINE_REPOSITORY": "reviewed/engine", "CI_ENGINE_SHA": "a" * 40,
        "CI_PLAYWRIGHT_VERSION": "1.58.2",
    })
    assert ci_candidate.main(["inputs"]) == 0


def test_venv_executable_symlink_keeps_environment_identity(
    candidate: tuple[Path, Path, dict[str, str]], tmp_path: Path,
) -> None:
    root, engine, env = candidate
    venv_python = tmp_path / "environment/bin/python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(env["VOICE_AGENT_PYTHON"])
    env["VOICE_AGENT_PYTHON"] = str(venv_python)
    result = ci_candidate.candidate_environment(root, engine, env)
    assert result["VOICE_AGENT_PYTHON"] == str(venv_python)


def test_snapshot_git_context_cannot_be_redirected_by_inherited_environment(
    candidate: tuple[Path, Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, engine, env = candidate
    monkeypatch.setenv("GIT_DIR", str(engine / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(engine))
    ci_candidate.validate_snapshot(root, engine, env)


@pytest.mark.parametrize("key", ["CI_PRODUCT_SHA", "CI_ENGINE_SHA"])
def test_wrong_commit_rejected(candidate: tuple[Path, Path, dict[str, str]], key: str) -> None:
    root, engine, env = candidate
    env[key] = "0" * 40
    with pytest.raises(ValueError):
        ci_candidate.validate_snapshot(root, engine, env)


@pytest.mark.parametrize("side", ["product", "engine"])
@pytest.mark.parametrize("kind", ["modified", "untracked", "ignored_lock", "dotenv"])
def test_incomplete_snapshot_rejected(
    candidate: tuple[Path, Path, dict[str, str]], side: str, kind: str,
) -> None:
    root, engine, env = candidate
    target = root if side == "product" else engine
    if kind == "modified":
        (target / "pyproject.toml").write_text("changed\n", encoding="utf-8")
    elif kind == "untracked":
        (target / "untracked.txt").write_text("new\n", encoding="utf-8")
    else:
        (target / ".gitignore").write_text("uv.lock\n.env*\n", encoding="utf-8")
        if kind == "ignored_lock":
            git(target, "rm", "--cached", "uv.lock")
        git(target, "add", ".gitignore")
        git(target, "commit", "-qm", "Configure isolated ignore fixture")
        env["CI_PRODUCT_SHA" if side == "product" else "CI_ENGINE_SHA"] = git(
            target, "rev-parse", "HEAD",
        )
        if kind == "dotenv":
            (target / ".env.local").write_text("INERT_FIXTURE=1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ci_candidate.validate_snapshot(root, engine, env)


def test_nested_engine_is_not_an_independent_checkout(
    candidate: tuple[Path, Path, dict[str, str]],
) -> None:
    root, _, env = candidate
    with pytest.raises(ValueError):
        ci_candidate.validate_snapshot(root, root / "backend", env)


def test_ignored_frontend_dotenv_is_rejected_before_vite(
    candidate: tuple[Path, Path, dict[str, str]],
) -> None:
    root, engine, env = candidate
    (root / ".gitignore").write_text(".env*\n", encoding="utf-8")
    git(root, "add", ".gitignore")
    git(root, "commit", "-qm", "Ignore inert Vite environment fixture")
    env["CI_PRODUCT_SHA"] = git(root, "rev-parse", "HEAD")
    (root / "frontend/frontend-mookup/.env.production.local").write_text(
        "VITE_API_BASE_URL=https://inert.invalid\n", encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ci_candidate.validate_snapshot(root, engine, env)


@pytest.mark.parametrize("value", ["python", "/missing-ci-executable", ""])
def test_unusable_executable_is_rejected(
    candidate: tuple[Path, Path, dict[str, str]], value: str,
) -> None:
    root, engine, env = candidate
    env["VOICE_AGENT_PYTHON"] = value
    with pytest.raises(ValueError):
        ci_candidate.candidate_environment(root, engine, env)


def test_unusable_browser_package_is_rejected(
    candidate: tuple[Path, Path, dict[str, str]],
) -> None:
    root, engine, env = candidate
    (Path(env["PLAYWRIGHT_MODULE_PATH"]) / "index.mjs").unlink()
    with pytest.raises(ValueError):
        ci_candidate.candidate_environment(root, engine, env)


@pytest.mark.parametrize("key", [
    "VOICE_AGENT_PYTHON", "BACKEND_PYTHON", "OPENCALL_PYTHON",
    "CHROME_EXECUTABLE_PATH", "PLAYWRIGHT_MODULE_PATH",
])
def test_missing_runtime_is_not_skipped(
    candidate: tuple[Path, Path, dict[str, str]], key: str,
) -> None:
    root, engine, env = candidate
    env.pop(key)
    with pytest.raises(ValueError):
        ci_candidate.candidate_environment(root, engine, env)


def test_gate_environment_excludes_credentials_and_bypass_flags(
    candidate: tuple[Path, Path, dict[str, str]],
) -> None:
    root, engine, env = candidate
    poisoned = {
        "OPENAI_API_KEY": "inert-secret", "SUPABASE_KEY": "inert-secret",
        "DATABASE_URL": "postgresql://forbidden", "GH_TOKEN": "inert-secret",
        "GITHUB_TOKEN": "inert-secret", "PYTEST_ADDOPTS": "--ignore=tests",
        "PYTHONPATH": "/forbidden", "RUN_REMOTE_TOOLS": "1",
        "CONVERSATION_AGENT_PROVIDER": "openai", "PIPECAT_ENABLED": "true",
        "NGROK_ENABLED": "true", "RYUK_DISABLED": "true",
    }
    result = ci_candidate.candidate_environment(root, engine, {**env, **poisoned})
    for key in poisoned.keys() - {
        "CONVERSATION_AGENT_PROVIDER", "PIPECAT_ENABLED", "NGROK_ENABLED",
    }:
        assert key not in result
    assert result["OPENCALL_ROOT"] == str(engine)
    assert result["CONVERSATION_AGENT_PROVIDER"] == "local"
    assert result["PIPECAT_ENABLED"] == result["NGROK_ENABLED"] == "false"
    assert result["CHROME_EXECUTABLE_PATH"] == env["CHROME_EXECUTABLE_PATH"]


def test_run_invokes_existing_all_and_preserves_failure(
    candidate: tuple[Path, Path, dict[str, str]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, engine, env = candidate
    output = tmp_path / "invocation.txt"
    fence = root / "scripts/verify_p0_p1.sh"
    fence.write_text(
        f'#!/bin/bash\nprintf "%s|%s|%s|%s" "$1" "$PWD" '
        f'"${{OPENAI_API_KEY:-absent}}" "$CONVERSATION_AGENT_PROVIDER" > "{output}"\n'
        'exit 37\n', encoding="utf-8",
    )
    git(root, "add", "scripts/verify_p0_p1.sh")
    git(root, "commit", "-qm", "Install inert verification fence")
    env["CI_PRODUCT_SHA"] = git(root, "rev-parse", "HEAD")
    env["OPENAI_API_KEY"] = "inert-secret"
    monkeypatch.setattr(os, "environ", env)
    assert ci_candidate.main(["run", "--root", str(root), "--engine-root", str(engine)]) == 37
    assert output.read_text(encoding="utf-8") == f"all|{root}|absent|local"


def test_snapshot_cli_fails_before_running_gate(
    candidate: tuple[Path, Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, engine, env = candidate
    env["CI_ENGINE_SHA"] = "0" * 40
    monkeypatch.setattr(os, "environ", env)
    assert ci_candidate.main(["run", "--root", str(root), "--engine-root", str(engine)]) == 1


def test_workflow_is_manual_readonly_pinned_and_has_no_publication() -> None:
    path = ROOT / ".github/workflows/verify-candidate.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"engine_repository", "engine_commit", "playwright_version"}
    assert all(item["required"] and item["type"] == "string" for item in inputs.values())
    job = workflow["jobs"]["verify"]
    assert job["runs-on"] == "ubuntu-24.04"
    assert 0 < job["timeout-minutes"] <= 90
    steps = job["steps"]
    checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]
    assert len(checkouts) == 2
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", step["uses"])
        assert "${{ inputs." not in step.get("run", "")
        assert not step.get("continue-on-error", False)
    raw = path.read_text(encoding="utf-8")
    assert "secrets." not in raw and "upload-artifact" not in raw
    assert "docker push" not in raw and "git push" not in raw
    commands = [step.get("run", "") for step in steps]
    input_index = next(
        i for i, command in enumerate(commands) if "ci_candidate.py inputs" in command
    )
    snapshot_index = next(
        i for i, command in enumerate(commands) if "ci_candidate.py snapshot" in command
    )
    install_index = next(i for i, command in enumerate(commands) if "uv sync" in command)
    engine_index = steps.index(checkouts[1])
    assert input_index < engine_index < snapshot_index < install_index
    assert "ci_candidate.py run" in commands[-1]
    assert "--locked" in commands[install_index]
