# Decisions
# 2026-05-06 Task 35

- Chose a dependency-free MCP contract module for Task 35 instead of adding the official MCP SDK now. The task requires schemas/config/transport only, and avoiding a new dependency keeps license/package review deferred to the implementation task while preserving identical schema contracts.
- Kept stdio as the contract default and modeled HTTP/SSE as disabled unless both `RAG_MCP_ENABLED=true` and `RAG_MCP_HTTP_ENABLED=true` are set, matching the plan's disabled-by-default security posture.

# 2026-05-06 Task 36

- Implemented MCP read-only execution in `src/triple_hybrid_rag/mcp_adapter.py` rather than expanding `mcp_contract.py`, preserving the Task 35 contract-only boundary.
- Used dependency-injected canonical seams for tests and default DB/service-equivalent readers for runtime construction, so the adapter does not mount a server, start lifecycle work, or bypass tenant policy.
