# Engine signaling origin boundary — 2026-09-07

Continuation of the active `finish the project` goal. This bounded repair does
not replace the C01–C15 completion ledger or approve the entire dirty tree.
Overall project status remains **REQUEST CHANGES / not production-ready**.
Bounded synthesis: **COMMENT** (independent code review APPROVE; architecture
WATCH for the library-internal redirect hook). The current full frontend gate
failed at the previously intermittent dashboard reload; it is not green.

## What changed

Both handoff and simulator signaling now share a resolver that confines the
engine service bearer to the configured `CALL_ENGINE_BASE_URL` origin. HTTP/WS
and HTTPS/WSS are equivalent only at the same hostname and effective port.
Relative URLs use the existing configured base-path joining, including standard
dot-segment resolution; output uses the configured authority. This is explicitly
an origin-only restriction, not confinement to a path subtree. Same-origin
absolute paths and encoded path bytes remain supported. Foreign absolute URLs, transport/port changes,
userinfo, fragments, malformed authorities, controls and network-relative URLs
are rejected before a connection attempt.

Both proxies use the same no-redirect connection adapter. All HTTP redirects,
including same-origin redirects, fail before another handshake. HTTP simulator
signaling emits `simulation.voice.accepted` only after an actual successful
engine handshake; invalid destinations no longer enter fake-mode handling.
Fake mode's explicit media-unavailable contract is unchanged.

This closes the prior review's engine-response/persisted-URL trust gap; it is
not evidence of a tenant-direct arbitrary-URL write path. Existing authorization,
ticket lifetime, media ownership, handoff pre/post-dispatch fences and forwarding
semantics were not redesigned.

## Evidence and verification

RED before source repair: **94 failed / 27 passed** in the new resolver/transport
suite. Failures cover both destination rejection and canonicalization policy.
The independently repeated real handoff 302 case opened a second loopback
listener and failed at the assertion that no redirected request existed.
The redirect request retained the service-header set. Only inert test tokens
and disposable `127.0.0.1` listeners were involved.

GREEN after repair: **183 passed / 55 opt-in PostgreSQL skipped** across origin,
readiness/transport, simulation and media-authorization tests (8.19 seconds).
The 24 redirect cases cover both actual proxy entrypoints, all six supported
3xx statuses and same/foreign origin targets. They assert one authenticated
initial request, zero redirected requests, no accepted event/browser reads and
1011 closure. Two actual direct-engine offer/answer cases preserve authenticated
bidirectional forwarding. URL tests run both consumers through the same matrix.

Intermediate full backend gate: **967 passed / 185 opt-in integration skipped**,
75.71 seconds, before the extra path-policy cases and test typing amendment.
Full Python static gate passed: root Ruff/Mypy52 and backend Ruff/Mypy102.
The root gate passed, including tool definitions, both contract manifests and
`git diff --check`; a compact rerun confirmed **348 passed / 8 skipped** in 3.03
seconds. A supplemental strict six-file mypy run exposed three existing
test-fixture typing problems in `test_agent_simulations.py`; narrowing the error
detail and explicitly casting the WebSocket doubles repaired them without
changing runtime behavior. The six-file mypy and seven-file Ruff checks pass.
Post-typing origin/readiness/simulator verification passed **128/128** in 0.62
seconds. Final post-review full-source verification is recorded below.

The current frontend gate finished **66 passed / 1 failed / 0 skipped** in 58.71
seconds. The agent lifecycle and SSE fixtures passed. Dashboard reload failed
after `/auth/me`, with calls/KPI/call-volume requests still pending after about
5.08 seconds. The saved redacted artifact marks `reproduced: true`:
`/mnt/nvme1tb/voice-agent-review-UmGcpk/product-dashboard-reload-diagnostic-3601764.json`.
This is new diagnostic evidence for the historical intermittent phase, not a
newly established cause or an origin-policy failure. The frontend gate stopped
before TypeScript and build. Separate `tsc --noEmit` and Vite production build
both passed; that does not turn the failed full frontend gate green.

An independent read-only debugger traced the outstanding trio to requests made
after the old page's SSE open, before the new document's `/auth/me`. Initial and
new-page requests receive 200s; backend stderr is empty. The leading hypothesis
is that SSE-open invalidation starts old-document refetches during reload and
the browser test retains them in `pendingApiRequests` without completion/failure
events. Relevant anchors: `product.browser.test.mjs:421`, request tracking at
`:747` and `:779`, timeout at `:1988`; `useSSE.ts:445` opens reconciliation.
This is source/trace correlation, **not yet a discriminating regression or a
confirmed fix**. Preserve the failing artifact, reproduce the navigation/SSE
interleaving and distinguish old/new document ownership before changing the
tracker or synchronization. Do not increase the timeout, clear pending requests
without evidence, or treat a single subsequent green rerun as root-cause proof.

No PostgreSQL, Redis, PostgREST, sibling engine, image-build or live-provider gate
was rerun for this URL-only repair. The prior actual SQLite/PostgreSQL198 and
frontend67 evidence remains dated in
[the media/realtime checkpoint](media-and-realtime-progress-2026-09-07.md); it
must not be presented as a fresh integration run of this patch.

## Library contract and operational limit

The installed/locked websockets version is 15.0.1. Its connection loop reapplies
`additional_headers` for each handshake and accepts redirect URLs returned by
`process_redirect`. Returning the original exception rejects that response
before reconnecting. The no-redirect override is a narrow internal extension,
not a documented long-term API guarantee; keep the real route regressions on
dependency upgrades. The shipped backend Docker build uses `uv sync --locked`.
No dependency was added or upgraded. Sources:
[official 15.0.1 client source](https://raw.githubusercontent.com/python-websockets/websockets/15.0.1/src/websockets/asyncio/client.py)
and [official client API](https://websockets.readthedocs.io/en/15.0.1/reference/asyncio/client.html).

Operators must provide the final same-origin endpoint rather than a redirect or
separate signaling authority. Hostname origin restriction is not DNS pinning,
TLS/proxy deployment certification or proof of engine trust. Existing process-local
tickets, negotiated-audio teardown and engine recovery remain independent limits.
See [the runbook](../runbooks/warm-handoff-reconciliation.md).

## Separate simulator durability map — not repaired here

An independent read-only lane confirmed these existing open ends:

- Create and turn do not accept a client-stable operation ID. Create derives its
  engine key from a random new simulation ID; turn uses a new random trace.
  Call creation is flushed before remote I/O, but simulation/turn records are
  created and committed only after engine success. See
  `backend/src/control_plane/api/routers/simulations.py`, create/turn functions,
  and `schemas/simulation.py`.
- CRM tools can commit their own durable reservation/result before the simulator
  engine call. A later engine failure can therefore leave completed CRM effects
  without a saved simulator turn. There is no failed-turn status/response field
  in `db/models/simulation.py`.
- Frontend route epochs correctly reject stale responses, but route changes clear
  the pending-create ref. A→B→A can start another create; current lifecycle tests
  cover A→B, not A→B→A. A failed customer message remains an unmarked bubble and
  retry can append another. Sources: `AgentTest.tsx`, `useSimulations.ts`,
  `services/simulations.ts` and the lifecycle browser fixture.

These are source-backed findings and high-confidence failure-path inferences,
not newly executed simulator durability regressions. The next safe branch is
regression-first operation-reservation/failed-history design using existing
durable-operation patterns, with explicit concurrency and reconciliation cases.
No simulator schema, operation API or frontend source was changed here.

## Changed files and simplification

- `backend/src/control_plane/services/engine_signaling.py`: shared origin and
  no-redirect policy; replaces duplicated URL trust decisions.
- `backend/src/control_plane/api/routers/calls.py` and `simulations.py`: use the
  shared policy; the latter delays acceptance until the HTTP engine handshake.
- `backend/tests/test_engine_signaling.py` and
  `test_readiness_signaling_boundaries.py`: URL policy and real loopback proofs.
- `backend/tests/test_handoff_media_authorization.py` and
  `test_agent_simulations.py`: patch the new transport seam; simulator doubles
  receive the small typing cleanup described above.
- Warm-handoff runbook, project verification guide, this report and the two
  `.omx/plans` ledgers record contract, evidence and full-goal continuity.

Other pre-existing dirty-tree changes are not attributed to this patch.
No dependency, migration, existing database, live provider/CRM write, deployment,
commit, push, remote change or unrelated cleanup was performed. Loopback servers
close through their test context managers; no persistent test services were started.

## Reproduction

Using the existing installed environments from the repository root:

```bash
export TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk
export SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY=
bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh root
bash scripts/verify_p0_p1.sh static
```

From `backend/`:

```bash
.venv/bin/python -m pytest tests/test_engine_signaling.py \
  tests/test_readiness_signaling_boundaries.py tests/test_agent_simulations.py \
  tests/test_handoff_media_authorization.py -q --tb=short
.venv/bin/mypy src/control_plane/services/engine_signaling.py \
  src/control_plane/api/routers/calls.py src/control_plane/api/routers/simulations.py \
  tests/test_engine_signaling.py tests/test_readiness_signaling_boundaries.py \
  tests/test_agent_simulations.py \
  tests/test_handoff_media_authorization.py
```

## Final checkpoint

The initial independent code review returned REQUEST CHANGES for ambiguous
base-path wording and the expanded readiness test's missing strict annotations.
The contract now explicitly states origin-only confinement, with 12 added
consumer cases for raw/encoded dot paths and same-origin absolute paths outside
the base prefix. The 95-case resolver matrix passes. The complete readiness
test file is typed without ignores or weakened assertions; its 38 tests and
strict mypy/Ruff pass. Final code rereview covered 11 files (seven code/test and
four plan/docs), found no remaining issues and returned **APPROVE**. Its complete
seven-file strict mypy/Ruff and 133-case origin/transport run pass. A separate
reviewer combined run without the required NVMe temporary directory exhausted
root disk space; that environment failure is preserved, not reported as a pass.
The reviewer's canonical NVMe rerun passed **195 / 55 skipped** in 8.10 seconds
across all four focused files. The possible failed-run `/tmp` directory was
left intact because ownership was not independently resolved; no broad cleanup
was attempted. Earlier reviewer `uv run` output reported no dependency sync,
installation or lock update; final checks used the existing venv directly.

Final post-amendment full backend: **979 passed / 185 opt-in integration skipped**
in 94.35 seconds. Final root/backend static gates pass (Ruff and Mypy52/102).
Root348/8skip, tool definitions, manifests and diff checks remain as above;
separate frontend TypeScript/build pass does not erase frontend66/1 failure.

Independent architecture rereview is **WATCH**, solely for the library-internal
redirect hook's upgrade sensitivity. The locked backend dependency, documented
warning and real redirect matrix already mitigate it. No remaining path-boundary
defect is reported: a path subtree is not this patch's authorization boundary.
The architect's earlier import failure used the system interpreter, not the
canonical backend environment; it is not a failure of the passing backend gate.

The native goal remains active. Backend simulator durability and dashboard
reload diagnosis remain open, along with the full project's release/live gates.

Final scoped SHA-256 snapshot:

```text
58ed69311db10fd1a93d34f5e6f5fc9e9cae8f3a43e958df0a640870fd5d6a5a  backend/src/control_plane/services/engine_signaling.py
e7def7f2a1965fe98b064927eaabdad8ff60863160ae58e0fefcd8723cfa729b  backend/src/control_plane/api/routers/calls.py
b2594daa34b013bb0cb27baa477032a44b78832f28f0bb63e4754aaa50f7acf0  backend/src/control_plane/api/routers/simulations.py
469962aa54af486315708843dc8293315cd63ad32a4b1a8dde03b23d0a33b6d4  backend/tests/test_engine_signaling.py
244237075e24abbd0a58eeaa09db18ee1354cf590aeb89d1fb23e1602c84fd6e  backend/tests/test_readiness_signaling_boundaries.py
29c3ba3a04915090aa222fbfc3d274ce88d5b583cbd4b96c6c8b373a5643165f  backend/tests/test_agent_simulations.py
a29551c48fee4529a198f34c3fa75aa12640195a4dab4fcc2401415c7625192e  backend/tests/test_handoff_media_authorization.py
```
