# Root Compatibility-Runtime Tests

## Scope

- `tests/` exercises the root Python `voice_agent` compatibility runtime and related repository contracts. It is not the complete product test suite.
- `backend/tests/` belongs to the separate FastAPI control-plane package and uses its own environment and commands.
- Frontend tests live in `frontend/frontend-mookup/tests/` and run through the frontend package tooling.
- `tool_tests/` is a standalone tool-validation harness. Root `test_tool_validator.py` imports that validator and tests it with local fakes; it does not make every file under `tool_tests/` part of the root pytest collection.

## Collection And Fixtures

- Root pytest settings are in `pyproject.toml`: `testpaths = ["tests"]`, `pythonpath = "src"`, and `asyncio_mode = "auto"`.
- `conftest.py` supplies import-time compatibility shims: a minimal `pydantic_settings` stub when that package is missing, and aliases for selected Pipecat frames when the installed version lacks their newer names.
- These are test-only import accommodations, not substitutes for checking the supported runtime environment or Pipecat compatibility.
- Tests commonly use `monkeypatch`, temporary paths, fake clients, and inert services to keep inputs and side effects local. Keep tests deterministic and avoid depending on developer `.env` contents.

## Finding Coverage

- Call-validation CLI, run state, receipts, and safe rehearsal: `test_call_validation_cli.py`, with related profiles and rehearsal behavior in the neighboring `test_call_validation_*` files.
- Tool catalog and execution policy: `test_tool_policy.py`, `test_tool_arguments.py`, and `test_demo_acceptance.py`. The demo acceptance tests check the restricted four-tool surface and local call/session behavior.
- Product/control-plane to engine boundary: `test_product_engine_integration.py` contains both fast prerequisite/cleanup checks and integration tests for real local HTTP processes using a fake provider.
- Staging input/compose contracts and dry-run behavior: `test_operational_staging_contract.py` uses temporary environment files and a stub Docker command; it does not start staging services.
- For other areas, search by behavior or subsystem name, then read the test and fixture setup before interpreting what a passing case proves.

## Safe Local Run

Run one offline root test file from the repository root:

```bash
PYTHONPATH=src python -m pytest tests/test_call_validation_cli.py -q
```

This targeted command exercises CLI/state behavior without calling a real provider. For the broader root verification command and environment guidance, see `docs/development/PROJECT_VERIFICATION.md`.

## Evidence Boundaries

- Ordinary root tests must not make real provider calls. Provider-shaped tests should use fakes or mock transports; explicit opt-in tests are separate gates, not routine offline coverage.
- Product-engine integration runs only when `RUN_PRODUCT_ENGINE_INTEGRATION=1` is set. It launches local services and requires the sibling engine checkout, configured Python environments, Docker, and a cached PostgreSQL image. Do not enable it as part of routine targeted verification.
- The opt-in product-engine harness uses a fake provider and local databases. It does not certify live providers, telephony/media, deployment behavior, or production readiness.
- Test success establishes only the behavior exercised under that test's fixtures and environment. Follow `docs/development/PROJECT_VERIFICATION.md` for gate scope and required environment, and do not infer certification or readiness from root pytest results.
