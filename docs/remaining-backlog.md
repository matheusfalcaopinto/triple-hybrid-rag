# Remaining backlog

Updated: 2026-09-07

This backlog lists what remains outside the selected implementation plan. Do not
move any item into a release scope without adding explicit acceptance criteria,
tests and certification evidence.

## Scale, HA and resilience

- Multi-replica control-plane and OpenCall deployment model.
- Shared SSE/media ticket storage and multi-replica admission topology. Redis
  now provides transient API/worker event fanout; it does not share tickets.
- Durable outbox for cross-service publication.
- Load tests for target concurrent calls, WebRTC sessions, campaigns and tool
  calls.
- Chaos testing for provider callbacks, DB failures, worker crashes and network
  partitions.
- Disaster recovery runbooks, backups, restore tests and RPO/RTO targets.

## Additional providers and local runtime options

- OmniVoice/local speech as a certified provider path.
- Additional STT/TTS/LLM providers beyond the selected launch profiles.
- Provider comparison matrix, cost model and certification suites for each new
  provider.

## External RAG, ingestion and evals

- External RAG service integration.
- Knowledge ingestion pipeline, indexing and deletion semantics.
- Retrieval evals, content freshness checks and tenant isolation tests.
- Vector database or embedding provider selection, if RAG is reintroduced.

Do not reintroduce the removed in-repo vector RAG as incidental work.

## External MCP and SDK product surface

- Public MCP execution surface for product users.
- External SDK packaging, versioning, auth, examples and compatibility policy.
- Public developer documentation and abuse controls for third-party usage.

## Messaging, email and calendar

- WhatsApp messaging separate from WhatsApp Calling.
- Email adapters and templates.
- Calendar scheduling adapters.
- Cross-channel consent, unsubscribe and audit rules.

## Auth gaps

- Supported membership administration is now implemented: canonical role-bearing
  user lists, existing-account add, role changes, membership removal, last-admin
  concurrency protection and GET-only own-access recovery. See
  [membership closure](certification/membership-workflow-closure-2026-09-07.md) and
  [tenant workflow closure](certification/tenant-workflow-closure-2026-09-05.md).
  Preserve the migration preflight and distinguish inactive admin rows from an
  administrator who can actually sign in.
  Global superusers may manage valid tenants without joining or selecting them;
  ordinary users' member pages remain bound to their selected workspace.
- Invitation email delivery, acceptance and expiry/replay handling. Recording a
  new-user invitation now truthfully returns `pending`, not `sent`; it does not
  deliver an email or complete onboarding. Repeated pending requests can create
  redundant records; invitation lifecycle/deduplication remains open.
- Password reset token/email flow.
- Email verification and account recovery hardening.
- Optional token storage hardening beyond the current frontend localStorage
  approach.

## Frontend quality and visual coverage

- Reporting against representative staging data and query/performance budgets.
  Local dashboard aggregation, 24h/7d/30d range switching, analytics headline
  counts, UTC buckets and zero/null handling now have API/browser regressions.
- Further performance profiling and representative-data budgets. Operational
  routes are now lazy-loaded; the measured unauthenticated entry/static-import
  closure is 249,466 bytes in the latest membership-workflow build (previously
  249,254), with no eagerly requested operational page modules.
- Broader visual regression coverage. The real-API smoke now measures 15
  route/tenant states at 390/768/1440px, with no document overflow in the latest
  full 51/51 frontend run.
- Browser-gate reproducibility across provisioned runtimes. One Chrome 152 full
  frontend run timed out with a pending API request, but final full frontend
  gates passed on Chrome 138 and Chrome 152. A separate API-key UI/refetch race
  now has delayed-real-response regression coverage. Keep the
  runtime/version evidence explicit; new redacted timeout diagnostics and ordered
  execution do not establish or eliminate the original cause.
- Expand mobile, keyboard and visual coverage beyond the measured routes/states.
  The inherited shell overflow was repaired; the remaining dashboard resize
  overflow was traced to stale Recharts tooltip coordinates and now has an
  active-hover/resize regression. Dense tables intentionally scroll inside cards.
  These checks are not whole-product accessibility certification.
- Expand the real local-API browser smoke to full mutation/error-path coverage
  and actual simulator/handoff WebRTC media. Current smoke covers login,
  operational screens, CSV import and lead pagination, API-key lifecycle and
  negative credential checks, plus CSV download and cross-tenant rejection.
  Agent draft/publish/rollback now has real-API browser readback, malformed-policy
  rejection/input retention, null/empty-policy and operator-denial checks. Broader
  role, mutation and error-path coverage remains open.
- Browser WebRTC media certification. The rendered `useWebRTCSignaling` browser
  regression uses fake media, socket and peer APIs to validate hook lifecycle
  cleanup; it does not exercise a real microphone, real peer connection, TURN or
  deployed media path.
- Accessibility pass for keyboard navigation, focus states and form errors.

## Static analysis and CI hygiene

- Maintain the repaired root/backend lint and typing gates; their source/test
  targets and executable commands are in
  [project verification](development/PROJECT_VERIFICATION.md).
- Make root, backend, frontend and OpenCall lint, typing, tests, migrations and
  builds mandatory release gates in CI.
- Dependency-locked container builds and a captured, reviewable release snapshot.
  Resolve the intended Git destination before publishing; the inspected `origin`
  currently names `triple-hybrid-rag`.

## Compatibility runtime limits

- Full transport/provider proof of graceful hangup after outbound audio drains.
  Local tests establish tool-result callback ordering and final recording capture
  before real Pipecat `EndFrame`/`CancelFrame` buffer reset, not live playback
  completion.
- Decide the support/removal boundary for the root WhatsApp compatibility
  transport. OpenCall remains the canonical provider/media runtime; local legacy
  fixes do not enable or certify that launch path.

## Live certification and operations

- Twilio PSTN live inbound/outbound certification.
- Twilio WhatsApp Calling live certification.
- Meta WhatsApp Calling live certification.
- Browser WebRTC/Coturn certification for handoff and simulator.
- CRM staging certification for read/write tools.
- Campaign soak, SLO baseline and alert thresholds.
- Representative database snapshot upgrade.
- Release CI covering root, backend, frontend and OpenCall.
- Image signing, registry promotion and deploy evidence capture.

These items are backlog by design. The current selected plan stops at local
candidate implementation plus explicit live-validation gates.
