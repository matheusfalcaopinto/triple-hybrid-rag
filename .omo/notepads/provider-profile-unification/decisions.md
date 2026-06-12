# Decisions — Provider Profile Unification

## Architecture: Option A (Unified Profiles)
- Extend existing `rag_llm_provider_profiles`, not build parallel system
- Single table with `provider_kind` discriminator

## Structured Fields (not JSONB)
- Embedding: `dimensions`, `task_query`, `task_passage`
- Reranker: `top_n`
- LLM: unchanged

## Config Resolution
- `rag_embed_provider` / `rag_rerank_provider` store profile UUIDs
- Legacy `"jina"` / `"local"` strings continue working
- Resolution is lazy (not import-time), tenant-scoped

## Category Design
- "Jina AI" → "Provider Selection"
- "Embedding" merged into "Provider Selection"
- AdminModelSetup: deprecated (banner), not removed
