# CONTROL-PLANE BACKEND

## OVERVIEW
This package is the FastAPI product control plane for tenant, agent, call projection, campaign, reporting, simulation, and governed tool workflows. The control plane owns product records and projected call state; OpenCall owns provider lifecycle, media, runtime execution, and provider artifacts through the versioned call-engine contract. Backend source and local tests do not certify live providers or deployed operation.

## STRUCTURE
```
backend/
├── src/control_plane/   # API, auth, persistence, services, events, workers
├── tests/               # Backend unit and integration tests
├── docker-compose*.yml   # Local API and optional worker topology
├── alembic.ini          # Package migration configuration
└── pyproject.toml       # Independent backend package and tooling config
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| API and product services | `src/control_plane/` | See the `src/control_plane/AGENTS.md` guide for implementation boundaries. |
| Backend test patterns | `tests/` | See `tests/AGENTS.md`; SQLite is used for most local tests. |
| Engine API and events | `../contracts/call-engine/` | Keep adapters and ingest aligned with the versioned contracts. |
| Runtime tool execution | `src/control_plane/services/tool_gateway.py` | Tenant binding, policy gates, audit, and CRM adapter boundary. |
| Simulation operation recovery | Simulation routes/services and their tests | Durable readback is control-plane operation history, not engine conversation replay. |
| Background jobs | `src/control_plane/workers/worker.py` | Runtime checks, post-call work, campaign dispatch, and handoff fallback loops. |
| Readiness and release evidence | `../docs/development/PROJECT_VERIFICATION.md`, `../docs/certification/p1-readiness-matrix.md` | These distinguish local source checks from deployment/provider evidence. |
| Product scope and runtime topology | `README.md` | Current backend architecture, boundaries, and operational caveats. |

## CONVENTIONS
- This is a separate package: use `backend/pyproject.toml`, `backend/pytest.ini`, and its own environment. It requires Python `>=3.11`; Ruff targets `py311`; mypy is strict.
- Install development dependencies with `pip install -e ".[dev]"` from `backend/`.
- Tests are discovered under `tests/`; pytest uses `src` on the import path, asyncio auto mode, strict markers, and function-scoped async fixtures.
- Use Pydantic v2 conventions such as `ConfigDict`, and preserve SQLite-compatible model types where tests require them.
- Use the shared async session and model `Base`; migration configuration reads `settings.database_url` and imports the shared metadata.
- Check `app.py` and each router before adding prefixes. Routers may define nested paths themselves; engine ingest also has a versioned contract path.
- Keep IDs, response naming, and collection wrappers consistent with nearby schemas and endpoints.

## SECURITY AND BOUNDARIES
- Protected routes must enforce current user, role, and tenant membership. Derive tenant scope from authenticated or persisted context, not caller-supplied organization identifiers alone.
- Runtime tools enter through the service-token-protected gateway. Preserve its tenant binding, enablement gates, idempotency, and audit behavior; do not route the frontend directly to runtimes.
- Keep provider/media behavior in OpenCall behind `../contracts/call-engine/`. The control plane reserves or delegates work and maintains product projections; it is not the provider runtime.
- API, worker, root runtime, and frontend have separate environments. Do not assume one `.env` or container's settings are shared with another process.
- Redis-backed coordination, worker topology, and in-memory one-time tickets have distinct deployment constraints. Consult `README.md` before changing topology or claiming multi-process behavior.
- Do not infer live readiness from passing local tests, implemented routes, migration presence, or historical TODO lists. Check the verification guide and readiness matrix.

## ANTI-PATTERNS
- Do not use deprecated Pydantic `class Config` or add a second database engine/session in route code.
- Do not use PostgreSQL-only model types without the project's SQLite-compatible handling.
- Do not recreate removed `/api/v1/rag` routes. Textual knowledge lookup is not vector RAG.
- Do not change or downgrade migrations on the assumption that a particular revision count, head, or untracked migration set is a release contract. Inspect the active migration chain and assess data-loss risk.
- Do not retry uncertain simulation or external-write effects with a new identity. Use the documented durable readback/reconciliation path.
- Do not treat invitation records as delivered invitations or candidate capabilities as certified provider workflows.

## VERIFY
```bash
cd backend && pytest
cd backend && pytest tests/test_auth.py -v
cd backend && ruff check .
cd backend && mypy src
```

For broader product gates and evidence limits, follow `../docs/development/PROJECT_VERIFICATION.md`.
