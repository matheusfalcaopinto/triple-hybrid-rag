"""External repro for durable_queue enqueue/claim commit-order overtaking.

This is not product code. It models PostgreSQL facts used by durable_queue.py:
- identity/sequence values are allocated before transaction commit and are not transactional
- ordinary SELECT/UPDATE sees only committed rows under read committed
- durable_queue.claim blocks only rows visible in graph_write_queue by lower sequence_id
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Row:
    operation_id: str
    sequence_id: int
    scope_key: str
    status: str = "pending"


committed: list[Row] = []
uncommitted_a = Row(operation_id="lower-seq-delayed-commit", sequence_id=1, scope_key="tenant-a:topic:same")
uncommitted_b = Row(operation_id="higher-seq-commits-first", sequence_id=2, scope_key="tenant-a:topic:same")

# Transaction B commits while transaction A remains uncommitted.
committed.append(uncommitted_b)


def claim_visible_candidate(rows: list[Row]) -> Row | None:
    candidates: list[Row] = []
    for row in rows:
        if row.status not in {"pending", "running"}:
            continue
        blocked = any(
            earlier.scope_key == row.scope_key
            and earlier.sequence_id < row.sequence_id
            and earlier.status in {"pending", "running", "failed"}
            for earlier in rows
        )
        if not blocked:
            candidates.append(row)
    candidates.sort(key=lambda item: item.sequence_id)
    return candidates[0] if candidates else None


claim = claim_visible_candidate(committed)
assert claim is not None
assert claim.operation_id == "higher-seq-commits-first"
claim.status = "completed"
effects = [claim.operation_id]

# Now transaction A commits its lower sequence row after the higher row was completed.
committed.append(uncommitted_a)

claim2 = claim_visible_candidate(committed)
assert claim2 is not None
assert claim2.operation_id == "lower-seq-delayed-commit"
claim2.status = "completed"
effects.append(claim2.operation_id)

assert effects == ["higher-seq-commits-first", "lower-seq-delayed-commit"]
print("REPRODUCED_COMMIT_ORDER_OVERTAKE")
print("effects=" + ",".join(effects))
print("committed_sequence_order=" + ",".join(row.operation_id for row in sorted(committed, key=lambda row: row.sequence_id)))
