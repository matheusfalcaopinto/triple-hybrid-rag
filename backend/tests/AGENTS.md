# BACKEND TESTS

## OVERVIEW
The backend pytest suite checks control-plane behavior, mostly with isolated SQLite, local ASGI requests, and controlled fakes. It is not live-provider certification.

## WHERE TO LOOK
| Concern | Location | Notes |
|---------|----------|-------|
| Shared DB and API fixtures | `conftest.py` | Per-test SQLite engine, session, app and client lifecycle. |
| API behavior | `test_api.py` and route-specific tests | Exercise the FastAPI app through `httpx` ASGI transport. |
| Migration behavior | `test_migrations.py` | Offline SQL checks run locally; Docker PostgreSQL cases require opt-in. |
| CRM destination constraints | `test_crm_destination_idempotency.py` | Exercises real disposable PostgreSQL schema and conflict targets. |
| Integration gates and evidence limits | `../../docs/development/PROJECT_VERIFICATION.md` | Lists env gates, prerequisites, and what each gate does not certify. |

## FIXTURES AND ISOLATION
- `test_engine` has function scope. It initializes a SQLite database under `tmp_path`, creates ORM tables and an Alembic version row, then drops tables and closes the shared engine.
- `db_session` uses that engine and rolls back its session after use. Prefer these fixtures over creating a second global engine or sharing state between tests.
- `test_app` overrides `get_session` with the fixture session and clears `app.dependency_overrides` during teardown. Preserve cleanup even when adding app-level overrides.
- The autouse login limiter fixture resets in-memory throttling between tests. IDs are generated per test by `user_id` and `establishment_id` fixtures.
- Tests that create temporary services, processes, databases, containers, or volumes own their resources. Clean up only resources created by that fixture, including on setup and assertion failures. Never target an existing application database.

## TEST BOUNDARIES
- `pytest.ini` enables asyncio auto mode, a function-scoped async fixture loop, and strict marker validation. Use the registered `unit`, `integration`, and `slow` markers accurately.
- SQLite is the default for ordinary API and service tests. It is not evidence for PostgreSQL locking, migration execution, constraint behavior, or Redis cross-process semantics.
- Docker-backed PostgreSQL or Redis cases are opt-in through the individual environment gate, such as `RUN_POSTGRES_MIGRATION_INTEGRATION=1` or `RUN_REDIS_BROKER_INTEGRATION=1`. They need their documented prerequisites and disposable fixture capacity.
- `test_migrations.py` includes locally runnable offline SQL assertions as well as gated PostgreSQL migrations. `test_crm_destination_idempotency.py` starts disposable PostgreSQL and uses the migration gate; don't assume every Docker-backed case is marked or skipped identically.
- Use fake/local engine tests to check control-plane dispatch, state transitions, and event handling without claiming provider behavior. Real product/OpenCall integration uses separate apps and databases; it still uses a fake provider and is not live-provider or media certification.
- An `integration` marker only classifies a test. It does not provision prerequisites or establish certification. A skipped test is not a passing integration result.

## VERIFY
Run commands from `backend/` with the backend development environment:

```bash
pytest
pytest tests/test_api.py -v
pytest tests/test_migrations.py -v
```

Run Docker-backed checks only through their explicit gate and the documented integration command. See `../../docs/development/PROJECT_VERIFICATION.md` for the full integration matrix, required environments, and evidence boundaries. Passing local tests, fake-engine tests, or an individual integration gate does not imply launch or provider certification.
