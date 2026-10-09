# Fallback durability continuation — 2026-09-07

Status: regression evidence, **not closure**. The native objective remains
`finish the project`; all C01–C15 requirements still apply.

## Current evidence

The preceding whole-repository review identified missing durable fallback
reservations and batch-wide rollback. During this continuation, the service and
its original test file changed concurrently, before the lead edited either.
The lead preserved those changes and requested ownership clarification.

The newly added `backend/tests/test_handoff_fallback_durability.py` uses
independent database sessions, not only an ORM identity map. It exercises the
same scenarios on SQLite and actual disposable, migrated PostgreSQL. Engine
responses are synthetic; no real call, CRM mutation or provider request occurs.

Command, from `backend/`, with external service settings cleared:

```bash
TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk \
RUN_POSTGRES_MIGRATION_INTEGRATION=1 \
SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY= REDIS_URL= \
.venv/bin/python -m pytest tests/test_handoff_fallback_durability.py \
  -q --tb=short --show-capture=no
```

Initial result on the concurrently updated service: **8 failed, 10 passed**,
23.65 seconds. Failure pairs occur on both databases:

- An external action succeeds, final commit fails, and lease expiry causes a
  second external dispatch. Keeping the same key is useful but does not by
  itself prove destination deduplication or immutable command payload/history.
- A `running` reservation at the attempt limit is never recovered, including
  historical rows with no lease timestamp.
- A replacement worker redispatches while the original delayed operation is
  still returning. The missing finalization fence remains part of the repair.

Passing cases establish independently visible reservation, result persistence
without a caller commit, zero dispatch when reservation commit fails, preservation
of an earlier batch result when a later item fails, durable reservation after
cancellation, and no reclaim of a live lease. They do not close uncertain recovery.

New test file Ruff and strict mypy both pass. PostgreSQL fixtures assert removal
of their newly created containers and anonymous volumes, including cleanup
after failures; no broad Docker pruning is used.

Source identities at this initial result:

```text
bb43f0eee7e71e698c7a0577cb764fde055e142c7813c9df34e67376fa8a66d4  handoff_fallback_service.py
7817cd81ce9aebe5b0e6e5c8a6f075ed976b96b47eca87e6b7b4a82de3977ffb  test_handoff_fallback.py
47a45c4c290acbe54abab09172882dbb6099b94fdf5823c9b0e0d50a65b1d48f  test_handoff_fallback_durability.py
```

## Intended repair boundary

Preserve per-item durable reservation and completion commits. Recover abandoned
reservations as explicit uncertainty without a new blind dispatch or a new
attempt identity. Finalization must re-read/lock current state and prevent a
stale worker from overwriting recovered or terminal state. Preserve historical
CRM per-attempt keys and PSTN keys; do not silently change command identity.
Where destination readback is not sufficient, retain observable reconciliation
work rather than claiming success or automatically retrying a mutation.

This document is an investigation checkpoint. It does not approve the concurrent
source changes, producer S02's separate draft, deployment, or the full project.
