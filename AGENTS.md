# PROJECT KNOWLEDGE BASE

**Generated:** 2026-09-23
**Commit:** 2961acb
**Branch:** vector-rag
**Project facts refreshed:** 2026-09-23 (working tree, including untracked files; not a tracked release)

## OVERVIEW
Multi-app voice-agent repo: the product path is React/Vite through the FastAPI control plane to the separate Hermes/OpenCall engine; the root Pipecat runtime is a compatibility path. The repo also contains the Supabase CRM schema, versioned call-engine contracts, call-validation tooling, and a custom tool validation harness. The old in-repo RAG implementations were intentionally removed; external RAG integration is not yet present. Frontend package and lock manifests are present in the working tree but are not yet tracked. Implemented APIs and local tests do not establish deployed/provider readiness; use the verification guide and certification matrix for evidence boundaries.

## STRUCTURE
```
voice-agent-v5/
├── src/voice_agent/          # Compatibility Pipecat runtime, tools, transports
├── backend/                  # Separate FastAPI product control plane
├── frontend/frontend-mookup/ # Active frontend mockup; backup sibling is not primary
├── database/                 # Supabase SQL and migrations for CRM and textual knowledge
├── contracts/call-engine/    # Versioned engine API and event contracts (v1, v2)
├── docs/                     # Architecture, verification, and certification records
├── infrastructure/           # Operational compose stacks
├── scripts/                  # Verification, operational, and manual-call tooling
├── tests/                    # Root voice-agent tests
└── tool_tests/               # Custom MCP/tool validation harness
```

Local `AGENTS.md` guides: [backend](backend/AGENTS.md), [frontend](frontend/frontend-mookup/AGENTS.md), [runtime](src/voice_agent/AGENTS.md), [database migrations](database/migrations/AGENTS.md), [call-engine contracts](contracts/call-engine/AGENTS.md), [scripts](scripts/AGENTS.md), [root tests](tests/AGENTS.md), and [tool harness](tool_tests/AGENTS.md). Follow local guidance for those areas.

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Product path and engine boundary | `docs/adr/0001-call-engine-boundary.md`, `contracts/call-engine/v1/`, `contracts/call-engine/v2/` | Control plane communicates with the separate engine through versioned contracts |
| Verification and readiness | `docs/development/PROJECT_VERIFICATION.md`, `docs/certification/p1-readiness-matrix.md`, `scripts/verify_p0_p1.sh` | Verification scope and live evidence are distinct; consult before claiming readiness |
| Control-plane API | `backend/src/control_plane/app.py`, `backend/src/control_plane/api/routers/` | FastAPI application registers routers; see services for domain behavior |
| Control-plane services | `backend/src/control_plane/services/` | Call-engine boundary, policy, tool gateway, CRM adapter, and workflow services |
| Voice runtime/webhooks | `src/voice_agent/app.py` | Compatibility FastAPI runtime, Twilio/WhatsApp routes, session state |
| Pipecat pipeline | `src/voice_agent/bot.py` | STT/TTS/LLM/tool wiring and recording/post-call flow |
| Call validation | `src/voice_agent/call_validation/` | Run orchestration, rehearsal, evidence, and acceptance validation |
| Runtime config/env | `src/voice_agent/config.py`, `.env.example` | Pydantic settings for telephony, audio, database, and observability |
| MCP tools | `src/voice_agent/tools/` | Auto-discovered `TOOL_DEFINITIONS`; large files are expected |
| Knowledge tool seam | `src/voice_agent/tools/crm_knowledge.py` | Simple textual knowledge lookup, not external RAG |
| Frontend mockup | `frontend/frontend-mookup/` | Active TSX source; `frontend-mookup-backup` is a duplicate backup |
| Prompt files | `prompts/` | Voice prompt variants; preserve tool intent unless availability claims change |
| Database schema | `database/schema.sql`, `database/migrations/` | Fresh Supabase baseline keeps simple textual `knowledge_base`, not vector schemas |
| Candidate workflow | `.github/workflows/verify-candidate.yml` | Manual, no-publish workflow in this working tree; not evidence of release publication |

## CODE MAP
| Symbol | Type | Location | Role |
|--------|------|----------|------|
| `create_app` | Function | `backend/src/control_plane/app.py:192` | Builds control-plane FastAPI app and registers the API router |
| `create_bot_pipeline` | Function | `src/voice_agent/bot.py:335` | Builds the compatibility Pipecat pipeline |
| `prepare_run` | Function | `src/voice_agent/call_validation/runner.py:60` | Prepares a persisted call-validation run |
| `run_bot` | Function | `src/voice_agent/bot.py:897` | Runs the compatibility pipeline for calls |
| `MCPToolsServer` | Class | `src/voice_agent/tools/server.py` | Discovers and invokes tool definitions |
| `search_knowledge_base` | Tool | `src/voice_agent/tools/crm_knowledge.py` | Non-RAG textual knowledge lookup |
| `Base` | ORM Base | `backend/src/control_plane/db/models/base.py` | SQLAlchemy models and SQLite/Postgres type adapters |

## CONVENTIONS
- Root package: Python `>=3.12`, `src` layout, hatchling build, pytest `pythonpath=src`, ruff line length `100`.
- Backend package: Python `>=3.11`, own `backend/pyproject.toml`, strict mypy, `backend/pytest.ini`, async SQLAlchemy.
- Root tests live in `tests/`; backend tests live in `backend/tests/`; tool harness is separate under `tool_tests/`.
- Backend test DB uses SQLite-compatible custom `JSONB`/`StringArray` decorators in `backend/src/control_plane/db/models/base.py`.
- API routers are registered centrally in `backend/src/control_plane/app.py`; many router paths already include `/agents`, `/runtimes`, or establishment nesting.
- Backend services own product-domain behavior and engine integration; keep router handlers aligned with the service boundaries.
- Tool modules are loaded by filename from `src/voice_agent/tools/`; each must expose `TOOL_DEFINITION` or `TOOL_DEFINITIONS` with a callable `handler`.
- `search_knowledge_base` is not a built-in RAG implementation; it can query simple textual knowledge when configured or report an unconfigured response.
- Frontend API base is `${VITE_API_BASE_URL}/api/v1`; auth tokens use localStorage keys from `src/config.ts`.

## ANTI-PATTERNS (THIS PROJECT)
- Do not treat this as a single Python package; root and backend have separate configs.
- Do not edit `frontend/frontend-mookup-backup/` unless explicitly asked; active work belongs in `frontend/frontend-mookup/`.
- Use the existing `frontend/frontend-mookup/package.json` scripts and lockfile; inspect them before invoking npm. Do not recreate them because the older snapshot lacked tracked manifests. A reproducible tracked release remains separate work.
- Do not reintroduce deleted RAG packages, vector migrations, ingest scripts, or tests as part of routine fixes.
- Do not reintroduce legacy app module paths in root runtime entrypoints; current `Dockerfile` and `Makefile` targets should stay aligned with `voice_agent.app:app`.
- Do not add documentation for the future external RAG until it exists and is integrated in this repo.
- Do not make the frontend call runtime instances directly; backend docs say the frontend goes through the control plane.

## COMMANDS
```bash
pip install -e .
pip install -e ".[webrtc]"
PYTHONPATH=src python -m pytest tests/ -v

cd backend && pip install -e ".[dev]"
cd backend && alembic upgrade head
cd backend && pytest
cd backend && ruff check .
cd backend && mypy src
```

## NOTES
- `.github/workflows/verify-candidate.yml` exists in the working tree as a manual, no-publish candidate workflow. It is untracked here; do not imply it is part of a tracked release or publishes artifacts.
- Root development install is editable package-based (`pip install -e .`); avoid adding parallel ad hoc dependency manifests unless the packaging strategy changes.
- Root Docker image uses Python 3.13 despite root package requiring `>=3.12`; backend image uses Python 3.12.
- In-repo RAG was intentionally removed. Treat `search_knowledge_base` as a compatibility seam, not proof that RAG is available.
- Supabase/database compose is a full self-hosted stack; treat it as operational infra, not just test fixtures.
- Use the current working tree, including untracked files, when mapping implementation; this guide's commit and branch identify the checkout, not a complete inventory of its changes.
- `scripts/verify_p0_p1.sh` and local tests verify only their documented scope. They do not certify live providers, deployment readiness, or production operation; consult `docs/development/PROJECT_VERIFICATION.md` and `docs/certification/p1-readiness-matrix.md`.
