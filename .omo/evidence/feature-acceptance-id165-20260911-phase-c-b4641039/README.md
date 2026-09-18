# Feature 165 IPC acceptance evidence Phase B draft

This directory is a new, revision-specific preparation area for the Phase B `file_based_ipc_for_workers` receipt/ack acceptance pass. It intentionally preserves the earlier `feature-acceptance-id165-20260911` artifacts unchanged.

Prepared runner scope:

- Public runtime APIs only: `IPCWorker.send_command`, `IPCWorker.run_loop`, `IPCWorker.read_response_receipts`, `IPCWorker.ack_response`, and legacy `IPCWorker.poll_responses` compatibility.
- Real subprocess boundaries for worker execution, handler-entry crash, and consumer death before ack.
- Durable receipt/ack behavior after consumer death before ack.
- Ack-marker precedence when crash residue leaves a stale receipt/response after the ack marker is durable.
- Worker restart after handler-entry crash, with no handler repeat and an explicit classified outcome.
- Tenant A/B checks derive from no cross-directory command, response, receipt, or ack delivery in separate caller-supplied filesystem paths; this is not tenant membership authorization or database RLS coverage.
- Legacy `poll_responses` remains non-durable and destructive; no arbitrary exactly-once side-effect claim is made.

Current status: prepared only. Do not publish this directory until root announces the next frozen source revision and authorizes publication.

Prepare-only command:

```bash
UV_CACHE_DIR=/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache uv run --no-sync python .sisyphus/evidence/feature-acceptance-id165-20260911-phase-b-pending-freeze/generate_manifest_draft.py --fixture-json /mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json
```

After root freeze, regenerate artifacts from the actual frozen `RAGConfig()` and binding:

```bash
UV_CACHE_DIR=/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache uv run --no-sync python .sisyphus/evidence/feature-acceptance-id165-20260911-phase-b-pending-freeze/generate_manifest_draft.py --execute --source-revision <ROOT_FREEZE_CODE_SHA256> --fixture-json /mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json
```

Prepared DB-55439 CLI importer commands are recorded in `reexecution-command.json`. They use `THR_ACCEPTANCE_DB_URL` and do not embed credentials.
