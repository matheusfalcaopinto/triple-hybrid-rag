# P0/P1 verification baseline

Captured on 2026-08-24 before the structural OpenCall integration.

**Historical snapshot:** the commands and dependency counts below are not current
setup instructions. As of 2026-09-05, use the root `.venv` and separate backend
`.venv`, with the current commands in [PROJECT_VERIFICATION.md](PROJECT_VERIFICATION.md).
The old root `venv` contains an incompatible Pipecat API generation. The executable
fence now includes full frontend tests, strict static checks and opt-in Docker
integration proof; it does not certify live providers.

This document separates the two pre-existing work streams from the P0/P1 implementation. It is
not a release-readiness claim. Use `scripts/verify_p0_p1.sh` as the executable fence and update
this record only when a gate is intentionally changed.

## Repository state

### voice-agent-v5

- Branch: `vector-rag`
- Commit: `2961acb77a092ac504241169e7d461eb23d12352`
- Tracked worktree delta: 130 files, 521 insertions, 40,361 deletions.
- Dominant pre-existing work: removal of the in-repo RAG/vector implementation.
- P0/P1 patches must not reintroduce deleted RAG code or mix those deletions with OpenCall
  OmniVoice work.

### OpenCall

- Branch: `main`
- Commit: `d77b8753cec30750d6b423b2b32800d2d6412eb3`
- Tracked worktree delta: 23 files, 973 insertions, 396 deletions.
- Dominant pre-existing work: OmniVoice/local speech adapters and documentation.
- P0/P1 integration must not depend on or modify that candidate work unless a later story
  explicitly promotes it.

## Executable results

| Surface | Canonical command | Result |
| --- | --- | --- |
| Root runtime | `PYTHONPATH=src venv/bin/python -m pytest tests/ -q` | 177 passed |
| Backend | `PYTHONPATH=src ../venv/bin/python -m pytest -q` | collection blocked: `email-validator` absent |
| Frontend typecheck | `npm exec tsc -- --noEmit` | 3 errors: `EstablishmentsList.tsx` plus Vite module resolution |
| Frontend build | `npm run build` | passed; main JS 812.07 kB, bundle warning |
| OpenCall | `python3 -m pytest -q` | 787 passed, 1 deprecation warning |
| Root Ruff | `venv/bin/ruff check . --statistics` | 414 pre-existing errors |
| Backend Ruff | `../venv/bin/ruff check . --statistics` | 235 pre-existing errors |
| Root mypy | `venv/bin/python -m mypy src --no-pretty` | 292 errors in 24 files |
| Backend mypy | `../venv/bin/python -m mypy src --no-pretty` | 158 errors in 34 files |

The system `python3` environment does not contain Pipecat, Ruff, or mypy. The checked-in `venv`
is therefore the current canonical root environment. Fresh environments must install the root
package and dev tools rather than interpreting missing modules as product regressions.

## Fence policy

1. Root and OpenCall full pytest suites may not regress.
2. Backend collection and frontend typecheck are explicit P0 blockers; they must become green,
   not be skipped or converted to expected failures.
3. Files changed by P0/P1 must pass Ruff and targeted mypy even while historical debt remains.
4. Full Ruff/mypy counts may only stay equal or decrease; debt cleanup belongs in separate,
   reviewable patches.
5. Fake/local verification never calls paid providers or the network.
6. Live Twilio verification is a separate staging gate and must be recorded as such.

## Usage

```bash
bash scripts/verify_p0_p1.sh root
bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh frontend
OPENCALL_ROOT=/path/to/opencall bash scripts/verify_p0_p1.sh opencall
make verify
```

`make verify` is expected to remain red until the backend dependency/bootstrap and frontend
typecheck stories are completed. A red full fence must never be reported as release-ready.
