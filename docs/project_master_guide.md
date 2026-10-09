# Voice Agent v5 - Project Master Guide

This guide describes the current working-tree product candidate. It supersedes
older skeleton/mockup descriptions and v4 notes referencing deleted actor,
memory, vector and RAG implementations. Local implementation, tracked release
inputs and live certification are separate requirements.

## Current Scope

`voice-agent-v5` contains:

- A root Pipecat/FastAPI compatibility runtime in `src/voice_agent/`.
- A separate operational FastAPI control plane in `backend/`.
- An active React/Vite application in `frontend/frontend-mookup/`, including
  package/lock/TypeScript tooling in the working tree.
- A Supabase/Postgres CRM schema in `database/schema.sql`.
- Operational launch scripts, monitoring config, and pytest suites.

The old in-repo RAG, vector, ingestion, graph, and standalone triple-hybrid packages were intentionally removed. External RAG integration is future work and is not documented as available in this repository.

## Runtime Overview

The canonical product path is frontend → control plane → separate Hermes/OpenCall
engine. This repository owns tenants, users, agents, campaigns, product call
projections, CRM bindings and browser authorization. OpenCall owns provider call
placement, media and engine lifecycle. Browser clients use the control-plane
API/SSE/WebSocket proxy, not private runtime addresses.

The root compatibility runtime exposes a FastAPI app from
`src/voice_agent/app.py` and builds the Pipecat pipeline in
`src/voice_agent/bot.py`. Supporting a compatibility route requires its own
public admission, isolation and live-media evidence; it is not certified merely
because the canonical engine path exists.

Primary runtime surfaces:

- `voice_agent.app:app`: FastAPI app for Twilio and WhatsApp webhooks.
- `voice_agent.app:main`: console-script target that starts Uvicorn.
- `voice_agent.bot.create_bot_pipeline()`: pipeline construction and tool wiring.
- `voice_agent.tools.server.MCPToolsServer`: tool discovery and invocation.
- `voice_agent.tools.crm_knowledge.search_knowledge_base`: non-RAG textual lookup and future external-provider seam.

## Root Compatibility Data Flow

This diagram describes the root runtime only. Its legacy CRM handlers/prefetch
are not organization-scoped and must not be used against shared-tenant data.
The canonical product uses the call-bound control-plane CRM gateway instead.

```mermaid
flowchart LR
    Twilio[Twilio / WhatsApp] --> App[FastAPI app]
    App --> Pipeline[Pipecat pipeline]
    Pipeline --> STT[Cartesia STT]
    Pipeline --> LLM[OpenAI LLM]
    Pipeline --> TTS[Cartesia TTS]
    LLM --> Tools[MCP tools]
    Tools --> Supabase[Supabase CRM]
    Pipeline --> App
```

## Knowledge Baseline

The preserved `knowledge_base` table is textual only: category, title, content, keywords, source document, access count, and timestamps. It has no vector column, no graph tables, and no in-repo embedding pipeline.

`search_knowledge_base` behaves as follows:

- If Supabase is configured, it performs a simple text/category lookup against `knowledge_base`.
- If no provider is configured, it returns a normalized success response with `provider_available: false`, `result_count: 0`, and an unconfigured message.
- It accepts legacy compatibility parameters such as `use_hybrid` without re-enabling RAG.

## Control Plane

The backend implements authenticated tenant/member administration, agent
versions, call commands and event projection, campaigns, API keys, reports,
CRM tools, handoff/simulation orchestration and realtime delivery. Runtime
provisioning is platform-governed. New-user invitations are stored as pending
records without delivery/acceptance; password recovery remains unavailable.

The old `/api/v1/rag` route and schemas were removed. Frontend clients call the
control plane, not runtime instances directly. Redis provides transient event
fanout; admission tickets remain process-local, so this is not a qualified
multi-worker/HA deployment.

## Active Frontend

The active application is `frontend/frontend-mookup/`. Its local `package.json`,
lockfile and TypeScript config support executable tests and production builds.
Operational routes call the backend; mock fallback requires explicit local
development configuration and is ignored in production builds. Unsupported
features remain unavailable rather than being represented as completed flows.
Do not edit `frontend/frontend-mookup-backup/` unless explicitly asked.

At this checkpoint, essential frontend tooling, contracts, migration revisions
and Python locks remain untracked. Their presence locally does not establish a
reproducible clean checkout. Capture the intended files deliberately, resolve the
Git destination and establish release CI before publishing.

## Verification Commands

```bash
# From the repository root, after provisioning the documented environments:
bash scripts/verify_p0_p1.sh root
bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh frontend
bash scripts/verify_p0_p1.sh static
bash scripts/verify_p0_p1.sh release-inputs
```

Use the [verification guide](development/PROJECT_VERIFICATION.md) for environment,
browser and isolated PostgreSQL/Redis/engine/proxy prerequisites. Root/backend
are separate Python packages; use their own environments. Browser lifecycle
doubles do not prove real microphone, peer-connection or TURN behavior. Dated
results and limitations belong in [certification records](certification/), not
permanent test-count promises in setup instructions.

The [readiness matrix](certification/p1-readiness-matrix.md),
[repository review](certification/repository-closeout-review-2026-09-07.md) and
[remaining backlog](remaining-backlog.md) distinguish source defects, candidate
features, unavailable scope and outstanding live/operational qualification.

## Anti-Patterns

- Do not reintroduce deleted RAG packages, vector migrations, embedding clients, graph infra, RAG scripts, or RAG docs.
- Do not document the external RAG service until it is actually integrated in this repo.
- Do not confuse working-tree tooling with tracked release inputs or local tests
  with production certification.
- Do not expose shared-data legacy CRM or advertise multi-worker ticket admission
  without the corresponding isolation/topology guarantees.
- Do not revive legacy module paths or old project names in runtime commands.
