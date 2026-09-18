"""Inventory calls inspect shared sources once without caching across edits."""

from collections import Counter
from typing import Any

import pytest

from triple_hybrid_rag import capabilities


def test_inventory_reuses_inspections_without_sharing_results_or_hiding_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = capabilities._load_feature_ledger()[:2]
    monkeypatch.setattr(capabilities, "_load_feature_ledger", lambda: features)
    calls: Counter[tuple[str, str]] = Counter()
    revision = "before"

    def inspect(path: str, *, status: str) -> dict[str, Any]:
        calls[path, status] += 1
        return {"path": path, "kind": "python_module", "status": status, "symbols": [revision]}

    monkeypatch.setattr(capabilities, "_evidence_item", inspect)
    first = capabilities.feature_completion_records()
    assert calls and max(calls.values()) == 1
    for record in first:
        for item in record["verified_evidence"]:
            assert item["symbols"] == ["before"]
    common = set(first[0]["actual_module_evidence"]) & set(first[1]["actual_module_evidence"])
    assert common
    path = next(iter(common))
    item_a = next(item for item in first[0]["verified_evidence"] if item["path"] == path)
    item_b = next(item for item in first[1]["verified_evidence"] if item["path"] == path)
    item_a["symbols"].append("changed by consumer")
    assert item_b["symbols"] == ["before"]

    calls.clear()
    revision = "after"
    second = capabilities.feature_completion_records()
    assert calls and max(calls.values()) == 1
    assert all(
        item["symbols"] == ["after"] for record in second for item in record["verified_evidence"]
    )
