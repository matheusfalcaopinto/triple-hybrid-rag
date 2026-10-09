# RUNTIME TOOL CATALOG

## OVERVIEW
`MCPToolsServer` discovers local tool modules and exposes only those authorized by the runtime policy and call context. This is the compatibility runtime catalog, not evidence that the separate control-plane gateway is certified.

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Discovery, registration, dispatch | `server.py` | Loads local modules, classifies tools, validates arguments, applies policy and execution boundaries |
| Pipecat schemas and handlers | `__init__.py` | Builds OpenAI function definitions from exposed tools; callbacks use `params.result_callback` |
| Tiers and authorization | `policy.py` | Production, candidate, mock, disabled; environment, allowlist, denylist, tenant/agent IDs |
| Execution attempts | `_execution.py` | Process-local coordinator, session-scoped mutation replay and uncertainty fence |
| CRM knowledge | `crm_knowledge.py` | Direct textual Supabase lookup, scoped by resolved CRM organization; no vector/hybrid retrieval |
| Calendar | `google_calendar.py` | Scheduling and attendee resolution |
| WhatsApp | `whatsapp.py`, `whatsapp_evolution.py` | Active backend selection versus disabled standalone Evolution registry |

## CATALOG RULES
- Discovery imports non-private `*.py` modules, excluding `server.py`, `__init__.py`, and `policy.py`. Importing a module must not perform network or provider work.
- A module exports `TOOL_DEFINITION` or `TOOL_DEFINITIONS`; each definition supplies `name`, `description`, `handler`, and optional `parameters` and `required`.
- Supply `parameters` as property definitions, or a full object schema with `properties`. Registration ensures an object schema and defaults `additionalProperties` to false.
- Disabled tools are rejected at registration. Duplicate names are ignored, retaining the already registered source; don't depend on filesystem import order.
- `list_tools(context)` filters by tier and context authorization. Environment tiers default to production only; dev/test/local also allow candidate and mock, staging allows candidate, and explicit `VOICE_AGENT_TOOL_TIERS` overrides these defaults. Allowlist, denylist, and tenant/agent-specific environment lists further constrain selection.
- Runtime contexts carry tenant and agent identifiers, but that alone does not establish CRM row scope. CRM handlers that need organization data must require the resolved `_crm_scope`; queries and writes should constrain records to its organization.
- Mutation or unknown effects use the owned execution session for same-invocation replay protection. If the effect becomes uncertain, retries are not marked safe and further mutations are fenced pending reconciliation. This is in-process protection, not durable or destination-level idempotency.
- Pipecat tool handlers require a non-empty `tool_call_id` and must deliver the result through `params.result_callback`; preserve the structured failure and uncertainty fields.
- `ESSENTIAL_TOOL_NAMES` is a reduced-token subset, not the complete or universally authorized catalog.

## KNOWLEDGE TOOL
- `search_knowledge_base` performs direct text/category matching in `knowledge_base`, scoped by `org_id`; `use_hybrid` is accepted but ignored.
- Missing CRM scope/configuration returns the explicit unconfigured result. Other database failures remain failures; do not describe every provider error as unconfigured.
- Keep this seam free of RAG, embeddings, vector queries, and graph dependencies until an external integration is actually added.

## ANTI-PATTERNS
- Do not treat runtime tiers or local catalog tests as control-plane gateway certification or production readiness.
- Do not enable legacy CRM handlers against shared-tenant data without verified organization scoping; the root runtime is not the canonical control-plane path.
- Do not return raw provider exceptions to the LLM or claim an uncertain write is safe to retry.
- Do not bypass attendee resolution before calendar booking.
- Do not invoke real tools from `tool_tests/tool_validator.py` calibration prompts.

## VERIFY
```bash
PYTHONPATH=src python -m pytest tests/test_tool_policy.py tests/test_tool_timeout_uncertainty.py tests/test_tool_timeout_runtime.py -v
PYTHONPATH=src python -m pytest tests/test_crm_customer.py tests/test_google_calendar.py -v
python scripts/test_tools.py --list
python scripts/test_tools.py --category crm
```
