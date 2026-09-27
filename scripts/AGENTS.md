# Scripts Guide

## OVERVIEW
Operational, candidate-verification, staging-validation, and manual-call tooling lives here. Read the relevant script before running it: a command-line interface can still cause external effects.

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Safe candidate CI preflight | `ci_candidate.py` (`inputs`, `snapshot`) | Validates dispatch inputs or immutable checkout snapshots; neither phase runs gates. `run` invokes `verify_p0_p1.sh all` and has execution side effects. |
| Release input checks | `release_inputs.py` | Checks local locks and manifest agreement without installing dependencies or contacting a registry. This is not release certification. |
| Product verification targets | `verify_p0_p1.sh` | Named targets isolate root, backend, frontend, static, integration, release-image, or OpenCall checks. `all` is the full gate, including Docker-backed integration and image checks. |
| Staging input validation | `staging_validate.sh`, `staging_env_validate.py` | `--dry-run` validates the declared environment and Docker Compose's rendered configuration. The env file is not sourced, secret values are not printed, and no services are started or deployed. Rendering requires Docker Compose. |
| Call-validation records and rehearsal | `call_validation_suite.py` | `prepare`, `preflight`, `rehearse`, `arm`, `reserve`, `status`, and `report` have different effects. `rehearse --providers` sends provider requests; `status --provider-status` queries Twilio. `reserve` records a phone window but does not dial. |
| Bounded text call flow | `call_text_suite.py` | Uses configured model requests and writes evidence to a new output directory. It avoids telephony and audio, but is not a no-network or read-only command. |
| Manual outbound call | `make_call.py` | `--help`, `--status CALL_SID`, and `--dry-run` do not create calls. Status and dry-run can make read-only requests to Twilio and the public runtime. A normal run creates a real outbound call; `--skip-preflight` skips checks, not the call. |
| Bounded runtime experiments | `voice_runtime_experiment.py` (`prepare`, `replay`, `report`, `accept`, `build-assets`, `tts-compare`, `benchmark`) | Local commands are offline and never dial; provider commands report `blocked` without a valid grant and a caller-supplied transport. Every response keeps `ready_for_calls: false`. See `docs/testing/voice-runtime-mvp.md`. |
| Runtime profile selection | `run_local.py` (`--runtime-profile`, `--runtime-profile-file`, `--runtime-evidence-dir`, `--check-runtime-profile`) | Baseline is the default; `mvp-core` is explicit opt-in. `--check-runtime-profile` validates local structure offline and never certifies calls. |

## CONVENTIONS
- Keep product, backend, frontend, and OpenCall Python environments separate. Use the documented per-project interpreter overrides rather than assuming the root environment covers them all.
- Integration and release-image verification can use Docker. Run only with Docker resources owned by the test, and never point migration checks at an existing application database.
- Keep operational validation distinct from deployment. A rendered staging configuration is not a deployed service or a live-provider check.
- Treat manual-call scripts as action-capable interfaces. Read-only flags and help output do not make an ordinary call command safe.
- Treat `voice_runtime_experiment.py` output as structural evidence only. Phone qualification and provider comparison stay separate, pending statuses live in `docs/testing/phone-qualification-pending.json`, and no CLI result certifies production readiness.

## ANTI-PATTERNS
- Do not invoke `ci_candidate.py run` as a preflight. It runs every `all` target, including Docker-backed gates.
- Do not treat local `all` success as hosted CI proof. The manual candidate workflow is no-publish scaffolding, not evidence of a hosted run.
- Do not claim provider readiness, certification, or production readiness from script validation or local tests.
- Do not launch calls, provider rehearsals, deployment, or Docker-backed integration unless the task explicitly authorizes the side effects and the targets are suitable.

## COMMANDS
Safe examples for local, non-provider checks:

```bash
python scripts/release_inputs.py
bash scripts/verify_p0_p1.sh static
```

Consult `docs/development/PROJECT_VERIFICATION.md` for the canonical gate scope, setup, and staging validation invocation. That document owns the detailed verification matrix; keep this guide focused on script selection and effect boundaries.
