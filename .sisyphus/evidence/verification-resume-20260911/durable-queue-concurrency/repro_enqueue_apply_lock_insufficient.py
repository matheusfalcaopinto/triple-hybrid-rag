"""Show why locking only enqueue and apply does not close the claim window."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Row:
    operation_id: str
    sequence_id: int
    scope_key: str
    status: str = "pending"


committed: list[Row] = []
locks = {"scope": "enqueue-A"}  # lower-seq enqueue transaction holds the scope advisory lock
uncommitted_a = Row("lower-seq-delayed-commit", 1, "scope")
committed_b = Row("higher-seq-commits-first", 2, "scope")
committed.append(committed_b)

# claim() does not currently take the advisory lock. It sees only committed_b and marks it running.
visible_candidates = [row for row in committed if row.status == "pending"]
assert visible_candidates == [committed_b]
committed_b.status = "running"
claimed = committed_b

# apply() would wait for the advisory lock, but the claim has already been committed.
assert locks["scope"] == "enqueue-A"

# lower enqueue commits, releasing the lock and making the earlier sequence visible.
committed.append(uncommitted_a)
locks.pop("scope")

# apply() now obtains the lock for the already-claimed higher row. It does not re-check lower rows.
locks["scope"] = "apply-B"
claimed.status = "completed"
effects = [claimed.operation_id]
locks.pop("scope")

# later the lower sequence applies, so side effects are not FIFO by sequence.
uncommitted_a.status = "completed"
effects.append(uncommitted_a.operation_id)

assert effects == ["higher-seq-commits-first", "lower-seq-delayed-commit"]
print("ENQUEUE_APPLY_LOCK_ONLY_INSUFFICIENT")
print("effects=" + ",".join(effects))
