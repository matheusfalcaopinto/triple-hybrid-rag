"""Non-network release input checks and locked-image recipe regressions."""

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts/release_inputs.py"


@pytest.fixture
def release_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "candidate"
    frontend = root / "frontend/frontend-mookup"
    frontend.mkdir(parents=True)
    (root / "backend").mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for directory in (root, root / "backend"):
        (directory / "pyproject.toml").write_text('[project]\nname = "fixture"\n')
        (directory / "uv.lock").write_text('version = 1\n')
    metadata = {"dependencies": {"react": "^18.3.1"}, "devDependencies": {"vite": "^8"}}
    (frontend / "package.json").write_text(json.dumps(metadata))
    (frontend / "package-lock.json").write_text(json.dumps({
        "lockfileVersion": 3, "packages": {"": metadata},
    }))
    calls = tmp_path / "uv-calls.jsonl"
    uv = tmp_path / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "with open(os.environ['RELEASE_CHECK_LOG'], 'a') as log:\n"
        "    log.write(json.dumps({'cwd': str(pathlib.Path.cwd()), 'args': sys.argv[1:]})"
        " + '\\n')\n"
        "if pathlib.Path.cwd().name == os.environ.get('RELEASE_FAIL_DIRECTORY'):\n"
        "    print('private diagnostic sentinel', file=sys.stderr)\n"
        "    sys.exit(17)\n"
    )
    uv.chmod(0o755)
    return root, uv, calls


def run_check(tree: tuple[Path, Path, Path], **env: str) -> subprocess.CompletedProcess[str]:
    root, uv, calls = tree
    return subprocess.run(
        [sys.executable, str(CHECK), "--root", str(root), "--uv", str(uv)],
        env={**os.environ, "RELEASE_CHECK_LOG": str(calls), **env},
        capture_output=True, text=True, check=False,
    )


def test_valid_inputs_check_both_python_locks_without_network_or_sync(release_tree) -> None:
    root, _, calls = release_tree
    before = {path: path.read_bytes() for path in root.rglob("*lock*") if path.is_file()}
    result = run_check(release_tree)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in calls.read_text().splitlines()] == [
        {"cwd": str(directory), "args": ["lock", "--check", "--offline"]}
        for directory in (root, root / "backend")
    ]
    assert before == {path: path.read_bytes() for path in before}
    assert "not a release certification" in result.stdout


@pytest.mark.parametrize(
    "relative", ["uv.lock", "backend/uv.lock", "frontend/frontend-mookup/package-lock.json"]
)
def test_missing_lock_fails_before_running_uv(release_tree, relative: str) -> None:
    root, _, calls = release_tree
    (root / relative).unlink()
    result = run_check(release_tree)
    assert result.returncode != 0
    assert relative in result.stderr
    assert not calls.exists()


def test_ignored_lock_cannot_silently_disappear_from_release(release_tree) -> None:
    root, _, calls = release_tree
    (root / "backend/.gitignore").write_text("uv.lock\n")
    result = run_check(release_tree)
    assert result.returncode != 0
    assert "backend/uv.lock" in result.stderr and "ignored" in result.stderr
    assert not calls.exists()


def test_stale_backend_lock_fails_without_echoing_private_diagnostics(release_tree) -> None:
    result = run_check(release_tree, RELEASE_FAIL_DIRECTORY="backend")
    assert result.returncode != 0
    assert "backend" in result.stderr and "17" in result.stderr
    assert "private diagnostic sentinel" not in result.stderr


@pytest.mark.parametrize(
    "field", ["dependencies", "devDependencies", "optionalDependencies", "peerDependencies"]
)
def test_frontend_manifest_drift_is_rejected(release_tree, field: str) -> None:
    root, _, calls = release_tree
    package = root / "frontend/frontend-mookup/package.json"
    metadata = json.loads(package.read_text())
    metadata[field] = {"changed": "^1"}
    package.write_text(json.dumps(metadata))
    result = run_check(release_tree)
    assert result.returncode != 0
    assert field in result.stderr
    assert not calls.exists()


def test_missing_uv_reports_actionable_error(release_tree) -> None:
    root, _, calls = release_tree
    result = run_check((root, root / "missing-uv", calls))
    assert result.returncode != 0
    assert "uv" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("relative", ["Dockerfile", "backend/Dockerfile"])
def test_python_images_install_project_from_validated_lock(relative: str) -> None:
    recipe = (ROOT / relative).read_text()
    assert "COPY pyproject.toml uv.lock README.md ./" in recipe
    assert "uv sync --locked --no-default-groups --no-editable" in recipe
    assert "--frozen" not in recipe
    assert "pip install" not in recipe
    assert "UV_PYTHON_DOWNLOADS=never" in recipe


def test_python_locks_are_available_as_release_inputs() -> None:
    assert "uv.lock" not in (ROOT / ".dockerignore").read_text().splitlines()
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "backend/uv.lock"],
        cwd=ROOT, capture_output=True, check=False,
    )
    assert result.returncode == 1


@pytest.mark.parametrize("relative", ["pyproject.toml", "backend/pyproject.toml"])
def test_application_wheel_builder_uses_captured_existing_versions(relative: str) -> None:
    metadata = tomllib.loads((ROOT / relative).read_text())
    assert metadata["build-system"]["requires"] == ["hatchling==1.32.0"]
    assert set(metadata["tool"]["uv"]["build-constraint-dependencies"]) >= {
        "hatchling==1.32.0", "packaging==26.3", "pathspec==1.1.1",
        "pluggy==1.6.0", "tomlkit==0.15.1", "trove-classifiers==2026.6.1.19",
    }


def test_root_docopt_sdist_builder_uses_captured_setuptools_version() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "setuptools==84.0.0" in metadata["tool"]["uv"]["build-constraint-dependencies"]


@pytest.mark.parametrize(
    "relative", ["Dockerfile", "backend/Dockerfile", "frontend/frontend-mookup/Dockerfile"]
)
def test_release_image_recipes_pin_external_base_content(relative: str) -> None:
    recipe = (ROOT / relative).read_text()
    images = re.findall(r"^FROM\s+(\S+)", recipe, flags=re.MULTILINE)
    images += re.findall(r"COPY --from=(ghcr\.io/\S+)", recipe)
    assert images
    assert all(re.search(r"@sha256:[a-f0-9]{64}$", image) for image in images)
