# System Architecture

## Overview

The current repository is a Pipecat-based voice-agent baseline with a FastAPI runtime, a separate control-plane backend skeleton, a mock frontend, and a Supabase CRM schema. In-repo RAG and vector retrieval implementations were intentionally removed; external RAG integration is future work.

## Core Technologies

- **Runtime**: Python 3.12+ package under `src/voice_agent/`.
- **HTTP/WebSocket surface**: FastAPI app at `voice_agent.app:app`.
- **Voice pipeline**: Pipecat pipeline construction in `voice_agent.bot`.
- **AI services**: OpenAI LLM plus Cartesia TTS/STT.
- **Data store**: Supabase/Postgres CRM tables from `database/schema.sql`.
- **Tooling**: MCP-style tool definitions discovered from `src/voice_agent/tools/`.

## High-Level Flow

```mermaid
flowchart LR
    Client[Twilio / WhatsApp] --> Runtime[FastAPI runtime]
    Runtime --> Pipeline[Pipecat pipeline]
    Pipeline --> STT[Cartesia STT]
    Pipeline --> LLM[OpenAI]
    Pipeline --> TTS[Cartesia TTS]
    LLM --> Tools[MCP tools]
    Tools --> CRM[Supabase CRM]
    Runtime --> Metrics[/metrics]
```

## Knowledge And Memory

The repository no longer contains vector retrieval, graph search, embedding ingestion, or RAG-specific observability. The knowledge surface is the `search_knowledge_base` tool, which performs simple textual lookup when Supabase is configured and otherwise returns a clear unconfigured response.

The simple `knowledge_base` table remains part of the CRM schema for textual articles. Future external RAG integrations should attach through the tool seam rather than reintroducing in-repo vector packages.

## Observability

The runtime exposes Prometheus text metrics from `/metrics` for core application state, including active calls, total calls handled, and drain status. RAG-specific dashboards and metric providers were removed with the RAG implementation.

## Boundaries

- The root runtime owns voice webhooks and Pipecat call execution.
- The backend is a control-plane skeleton and should be the frontend API boundary.
- The frontend mockup is not currently buildable without restoring package tooling.
- Supabase/database compose is operational infrastructure, not test-only scaffolding.
