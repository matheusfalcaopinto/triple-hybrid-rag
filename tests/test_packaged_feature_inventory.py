"""Installed inventories inspect files shipped in the distribution."""

from pathlib import Path
from shutil import copyfile

import pytest

from triple_hybrid_rag import capabilities


def test_installed_inventory_inspects_shipped_interfaces_and_detects_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = capabilities._repo_root()
    feature = next(
        feature
        for feature in capabilities._load_feature_ledger()
        if feature["capability_id"] == "grammar_constrained_llm_output"
    )
    monkeypatch.setattr(capabilities, "_load_feature_ledger", lambda: [feature])
    source_record = capabilities.feature_completion_records()[0]
    site_packages = tmp_path / "lib/python3.12/site-packages"
    package = site_packages / "triple_hybrid_rag"
    package.mkdir(parents=True)
    copyfile(repo_root / "src/triple_hybrid_rag/capabilities.py", package / "capabilities.py")
    for reference in source_record["actual_module_evidence"]:
        if reference.startswith("tests/") or "/tests/" in reference:
            continue
        if reference.startswith("src/"):
            target = site_packages / reference.removeprefix("src/")
        elif reference.startswith(("database/", "skills/")):
            target = package / reference
        elif reference.startswith("dashboard/"):
            target = site_packages / reference
        else:
            continue
        source = repo_root / reference
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)

    monkeypatch.setattr(capabilities, "__file__", str(package / "capabilities.py"))
    record = capabilities.feature_completion_records()[0]
    assert record["missing_interfaces"] == []
    assert set(record["interface_evidence"]) == set(source_record["declared_interfaces"])
    reference = "src/triple_hybrid_rag/core/structured_output.py"
    item = next(item for item in record["verified_evidence"] if item["path"] == reference)
    assert "StructuredOutputMixin" in item["symbols"]
    assert all(item["kind"] != "test" for item in record["verified_evidence"])
    assert record["validation_state"] == "pending"

    # A bundled static inventory cannot make a deleted runtime file count as present.
    (package / "core/structured_output.py").unlink()
    changed = capabilities.feature_completion_records()[0]
    assert reference not in changed["actual_module_evidence"]
    assert changed["validation_state"] == "pending"
