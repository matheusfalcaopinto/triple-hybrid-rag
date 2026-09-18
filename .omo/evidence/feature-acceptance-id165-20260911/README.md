# Feature 165 IPC acceptance evidence refresh

This directory contains a focused evidence runner for `file_based_ipc_for_workers`.
It is intentionally not a formal acceptance publication because source hashes may
change while the root gate fix is still in progress. Regenerate the draft with:

```bash
UV_CACHE_DIR=/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache uv run --no-sync python .sisyphus/evidence/feature-acceptance-id165-20260911/generate_manifest_draft.py --fixture-json /mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json
```

The runner exercises only the public `IPCWorker` API:

- `send_command`
- `run_loop`
- `poll_responses`

For successful command exchanges, the parent process writes real command files and
starts a fresh Python child process. The child calls `IPCWorker.run_loop` with a
`threading.Event`; its handler sets that event after the expected command count
and then returns the response. The child records response files observed after
`run_loop` returns, before the parent polls them, proving the public loop wrote
the response before exiting on the next stop check.

Tenant checks are caller-scoped isolated directories only. They do not claim
tenant membership authorization or database RLS coverage.


Formal rerun preparation uses tenant A `resume-a-resume-51d768ac8845` and tenant B `resume-b-resume-51d768ac8845` from `/mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json`. Publication is held until root freeze and explicit authorization. The prepared commands in `reexecution-command.json` use `THR_ACCEPTANCE_DB_URL` for the DB-55439 synthetic acceptance database; they do not embed credentials.

The effective registry claim is limited to the library interface, filesystem storage resource, and the canonical `durable_restart` case. Runtime flags, dependencies, providers, services, and SQL storage tables remain out of scope.


Current delivery-semantics hold

The crash-window evidence is intentionally not a full durability acceptance. The worker-side restart path can return an `indeterminate_command` response without re-entering the handler, and current worker recovery may redeliver an uncommitted stored result. The consumer side has no durable acknowledgement protocol: `poll_responses` destructively consumes response files, so a consumer crash after polling can lose a delivered response. Do not describe ID165 as guaranteed at-least-once or exactly-once delivery from these artifacts.
