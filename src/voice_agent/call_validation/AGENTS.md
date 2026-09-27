# CALL VALIDATION SUITE

## OVERVIEW
This package implements the isolated v4 compatibility-runtime validation run: profile capture, receipt-backed reporting, autonomous rehearsal, and guarded manual-call bookkeeping. Its outputs measure only the evidence actually collected. They do not certify production, provider approval, deployment readiness, or successful phone acceptance.

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Suite shape and limits | `manifest.py` | Gate dependencies, 22 manual phone cases, capabilities, budgets |
| Run creation, profile, preflight, report | `runner.py` | `prepare_run()` creates baseline; report statuses come from receipts |
| Isolated fixture and call state | `store.py` | SQLite scopes, reservations, evidence, one-shot fault arms |
| Offline/provider rehearsal | `rehearsal.py`, `rehearsal_pipeline.py`, `rehearsal_tools.py` | Bounded layers, external provider requests require opt-in |
| Gate assessment | `acceptance.py` | Evaluates required test results, provider evidence, and artifacts |
| Manual call evidence and scope | `scope.py`, `evidence.py`, `watchdog.py` | Bound call identity, event evidence, timing limits |
| User-facing commands | `../../../scripts/call_validation_suite.py` | CLI only; `reserve` reserves a window and does not dial |

## WORKFLOW
- `prepare --run-dir ... --phone ...` creates a new private run directory and SQLite store, snapshots the profile and manifest, and writes an initial report. The directory must not already exist.
- `preflight --run-dir ...` checks effective local configuration and scoped tools, records A4.0 evidence, and refreshes the observed profile. It does not declare call readiness.
- `rehearse --run-dir ...` runs deterministic and composed offline layers once. `--providers` explicitly enables bounded provider rehearsal requests; this is not a telephone call.
- `status --run-dir ...` and `report --run-dir ...` rebuild a report from persisted receipts and artifacts. `status --provider-status` additionally queries Twilio for bound calls missing terminal callback status, so it is not an offline read-only check.
- `arm --run-dir ... --call-sid ... --case-id ...` selects the current case; supplying both `--tool` and `--stage` arms a bounded fault for the already-bound call.
- `reserve --run-dir ... --call ... --direction ... --phone ...` first checks current profile/artifact integrity and requires all gates A4.0-A4.7 to be PASS. It creates a reservation only. Separate call tooling and human execution constitute phone acceptance.
- Manual phone-case PASS evidence is separate from autonomous rehearsal. The report has 22 phone cases; `complete` requires all gates and all 22 cases to pass with valid evidence.

## EVIDENCE AND SAFETY
- A gate or case is not passed by its manifest default. `build_report()` derives terminal statuses from receipts; PASS requires evidence payload, and artifact references are checked for presence, size, and recorded hashes.
- Run profile signatures include relevant source fingerprints, prompt, settings, runtime, policy, and tool catalogs. Drift from the prepared baseline or missing/changed PASS artifacts blocks current-run validation and reservation.
- The 22-case count and gate requirements describe the suite contract, not measured success. Rehearsal gate receipts only pass when their required assertions, test receipts, and artifacts are present; provider-dependent gates need real provider inference evidence.
- Offline rehearsal uses controlled substitutes and records no phone calls. Opt-in provider rehearsal may send bounded LLM/STT/TTS requests, but still cannot prove phone behavior. Phone acceptance requires its own reserved, bound call and human-observed evidence.
- `SuiteStore.reserve_call()` checks the controlled contact and direction, prevents overlapping active calls, and limits manual attempts to three. Reservations expire after 120 seconds. Do not treat a reservation as permission to bypass the A4 readiness gate.
- Rehearsal layers run once per run, with no automatic retry for approval. The provider lane reserves each LLM request before dispatch and is bounded to 60 requests and 600 seconds.
- Fault arms expire within 60 seconds and are consumed only by the matching LLM-origin tool execution. Prefetch, readback, and post-call origins must not consume the armed fault. Preserve this ownership when changing dispatch or fixture behavior.
- Keep receipts and worker output redacted. Never persist raw credentials, full phone numbers, or provider exception text. Do not add automatic retries after uncertain writes or rehearsal failures.

## VERIFY
Safe local unit tests use temporary run directories and do not call providers or place phone calls:
```bash
PYTHONPATH=src python -m pytest tests/test_call_validation_cli.py tests/test_call_validation_rehearsal.py tests/test_call_validation_acceptance.py -q
```

Do not use provider-enabled rehearsal, provider-status refresh, reservation, or direct live-call execution as routine verification. Passing local tests is not provider or production certification.
