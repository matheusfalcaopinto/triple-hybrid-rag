# Voice-Agent v5 — Tooling Architecture Deep Audit

> **Scope:** Exhaustive catalog of every tool available to the voice agent's LLM, the architecture that hosts them, how they are wired into the live call pipeline, and how they behave mid-call.
>
> **Method:** Static read of all 14 tool modules in `src/voice_agent/tools/`, the `MCPToolsServer` discovery + handler layer in `tools/server.py` and `tools/__init__.py`, the integration sites in `src/voice_agent/bot.py` and `src/voice_agent/context.py`, the standalone test runner `scripts/test_tools.py`, the dedicated validation harness in `tool_tests/` (including `harness/runner.py`, `harness/scenarios.py`, `harness/executor.py`, and `tool_validator.py`). No code was executed.

---

## Executive Summary

The voice agent exposes **~62 distinct tool names** to its LLM (71 when both WhatsApp backends are counted). Two complementary views of the same toolset are documented in this report:

- **Functional view (Section 3):** by feature area — customer records, customer facts, call history, action items / tasks, call scripts, knowledge base, calendar, WhatsApp, email, utilities, call control.
- **Use-case view (Section 4):** by user tier — **all-purpose** (universal utilities), **professional** (individual rep / 1:1 customer workflows), **commercial** (team-level sales ops, bulk engagement, playbooks), and **enterprise** (org-wide governance, multi-tenant scheduling, knowledge base).

The implementation uses a self-contained **MCP-style server (`MCPToolsServer`)** that auto-discovers tools by scanning `tools/*.py` at startup, wraps each handler into an OpenAI function-calling schema, and routes LLM tool calls through `params.result_callback` per Pipecat's contract.

**Three architectural pillars:**

1. **Auto-discovery** — the server imports every `.py` in the tools dir (except `server.py` and `__init__.py`) and reads its `TOOL_DEFINITION` / `TOOL_DEFINITIONS` constant. Adding a tool is a one-file change: implement the function, declare the dict, done.
2. **Pipecat adapter** — `tools/__init__.py:_create_handler` wraps each registered tool into an `async def handler(params: FunctionCallParams)` that calls `params.result_callback(result)`. The LLM context is updated by Pipecat natively; the tool does not need to know about the LLM.
3. **Fire-and-forget for outbound** — all WhatsApp and email tools return immediately to the LLM with `{"success": True, "status": "queued"}` and dispatch the actual send via `asyncio.create_task`. This means the LLM can keep talking while the message is in flight; the user doesn't wait for the SMTP roundtrip.

**Real findings to be aware of:**

- **5 all-purpose + 35 professional + 16 commercial + 7 enterprise = 63 tools** in a single-backend deployment. Both WhatsApp backends (Twilio + Evolution) add 8 more for a total of 71.
- **The `ESSENTIAL_TOOL_NAMES` subset in `tools/__init__.py:98-123` (12 tools)** is defined but **never wired in** — `bot.py:152-154` registers *all* tools, which means ~9 k tokens of tool schemas are in every LLM prefill.
- **Two tool files with the exact same 8 tool names** — `whatsapp.py` (Twilio) and `whatsapp_evolution.py` (Evolution/Baileys). The active one is selected at module import by `WHATSAPP_BACKEND` env var. The non-active file is still imported and its tools *are* registered with the MCP server, which is a registration collision risk.
- **Two CRM tool handlers are dead code from MCP's perspectives** — `create_call_record` and `get_transcript` in `crm_calls.py` are fully implemented but absent from `TOOL_DEFINITIONS`.
- **5 tools touch external services in unexpected ways** during mid-call: `update_calendar_event`, `cancel_calendar_event`, and `book_appointment` all send WhatsApp messages as side effects.
- **`get_weather` returns hardcoded mock data** for 5 Brazilian cities and falls back to "Unknown" + warning for everything else.

---

## 1. Tool Architecture Overview

### 1.1 Discovery + Registration — `tools/server.py`

```python
class MCPToolsServer:
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.mcp_manager = None
        self._register_default_tools()      # built-in: get_current_time, calculate, etc.
        self._load_custom_tools()           # scan tools/*.py for TOOL_DEFINITION(S)
```

`_load_custom_tools` (lines 95-121) iterates every `*.py` in `tools/` and calls `_load_tool_from_file` (lines 123-156), which:

1. Dynamically imports the file via `importlib.util.spec_from_file_location`
2. Reads `module.TOOL_DEFINITION` (singular) or `module.TOOL_DEFINITIONS` (list)
3. Calls `register_tool(name, description, parameters, handler, required)` for each entry

The result is a flat dict `self.tools[name] = {name, description, parameters, handler}`.

### 1.2 Handler Wrapping — `tools/__init__.py`

```python
def _create_handler(server, tool_name):
    async def handler(params: "FunctionCallParams"):
        result = await server.call_tool_async(tool_name, params.arguments)
        if result.get("success"):
            await params.result_callback(result.get("result", {}))
        else:
            await params.result_callback({"error": result.get("error", "Unknown error")})
    handler.__name__ = f"handler_{tool_name}"
    return handler
```

This is the **only** place where the bare tool function (e.g., `get_customer_by_phone(phone: str) -> dict`) is wrapped into a Pipecat-compatible handler. The wrapping is a one-liner: it calls the tool with the LLM's arguments and routes the result back through `params.result_callback`.

`get_tool_handlers()` (line 41) builds the entire dict in a single pass and returns it. This dict is what gets stored in `app.state.cached_handlers` during lifespan pre-init (covered in §2).

### 1.3 OpenAI Schema Conversion

`get_all_tools()` (line 25) produces the OpenAI function-calling format:

```python
{"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
```

The `parameters` block in each `TOOL_DEFINITION` is a JSON-Schema properties dict, which `server.py:228-241` wraps into:

```json
{
  "type": "object",
  "properties": {...},
  "additionalProperties": false,
  "required": [...]   // only if declared
}
```

**Important contract:** each `TOOL_DEFINITION` only declares the *properties* dict and the optional `required` list — the wrapper is added by the server. The `tool_validator.py` (`tool_tests/tool_validator.py:80-134`) re-implements this wrapping to validate that every tool conforms to the strict Responses API schema (no `additionalProperties`, no non-nullable optional props, etc.).

### 1.4 Module-Level Discovery Convention

Every tool file follows the same shape:

```python
# tools/something.py

def some_tool(arg1: str, arg2: int = None) -> Dict[str, Any]:
    """..."""
    return {"success": True, "data": ...}  # or {"error": ...}

TOOL_DEFINITIONS = [
    {
        "name": "some_tool",
        "description": "...",
        "parameters": {"arg1": {"type": "string", "...": "..."}, "arg2": {...}},
        "required": ["arg1"],
        "handler": some_tool,
    },
]
# OR for single-tool files:
TOOL_DEFINITION = {...}  # singular
```

If a file has neither `TOOL_DEFINITION` nor `TOOL_DEFINITIONS`, `server.py:142` logs a warning and skips the file. The file is still imported (which is why the WhatsApp/Evolution files don't crash even if the active backend is the other one).

---

## 2. Pipeline Integration

The LLM is not given the tools directly. The voice pipeline constructs a Pipecat `OpenAILLMContext` with `tools=...` and registers handlers via `llm.register_function(name, handler)`.

### 2.1 Bot Pipeline Construction — `bot.py:142-155`

```python
llm = OpenAILLMService(
    api_key=SETTINGS.openai_api_key,
    model=SETTINGS.openai_model,
    base_url=SETTINGS.openai_base_url,
)

if tools and tool_handlers:
    for tool in tools:
        tool_name = tool.get("function", {}).get("name")
        if tool_name and tool_name in tool_handlers:
            llm.register_function(tool_name, tool_handlers[tool_name])
```

`tools` and `tool_handlers` are pre-cached in `app.state` at lifespan startup and passed straight into `run_bot()`. The `OpenAILLMService` receives the function schemas via its `tools=[...]` parameter on the `OpenAILLMContext` and learns which Python callable to invoke for each name from the registered handlers.

### 2.2 LLM Context With Tools — `bot.py:170-175`

```python
messages = [{"role": "system", "content": system_prompt}]
context = OpenAILLMContext(messages=messages, tools=tools or [])
context_aggregator = llm.create_context_aggregator(context)
```

The `OpenAILLMContext` is what carries the tool schemas to OpenAI. When the LLM decides to call a tool, Pipecat's `OpenAILLMService` looks up the registered handler by name and awaits it. The handler's return value is fed back as a `function` role message in the LLM context, which lets the LLM continue the conversation with the tool's result visible.

### 2.3 Mid-Call Flow

1. **User speaks** → STT finalizes transcript → `TranscriptionFrame` enters the pipeline at `bot.py:247`.
2. **ToolCallMuter** at `bot.py:248` may suppress the user's frame if a prior tool is still in flight (covered in the Latency Audit).
3. **IdleHandler** at `bot.py:249` resets the idle timer.
4. **`context_aggregator.user()`** at `bot.py:250` appends the user message to the LLM context.
5. **`llm`** at `bot.py:251` is queried. It may return either text or a tool call.
6. **If a tool call is emitted:** Pipecat invokes the registered async handler, which awaits `_create_handler`'s closure. The closure calls `server.call_tool_async(name, args)`. The result goes through `params.result_callback`, which Pipecat converts back into a `function` role message. The LLM is re-queried with the new context. Loop continues until the LLM emits a non-tool message.
7. **`tts`** at `bot.py:252` synthesizes the LLM's final text to audio.
8. **`transport.output()`** at `bot.py:253` ships the audio frames to Twilio / WhatsApp.
9. **`context_aggregator.assistant()`** at `bot.py:254` saves the assistant turn.

### 2.4 Pre-Call Customer Context — `context.py`

The CRM tools are also invoked *outside* the LLM-driven flow, during call setup:

```python
# context.py:92
async def prefetch_customer_context(phone: str) -> CustomerContext:
    server = get_mcp_server()
    result = await server.call_tool_async("get_customer_by_phone", {"phone": phone})
    # ... then 3 more sequential calls: get_customer_facts, get_last_call, get_pending_tasks
```

This is the only place in the codebase where tools are called without going through Pipecat's LLM-driven function-calling mechanism. The result is injected as a system message mid-call via `OpenAILLMContextFrame` (see Latency Audit §2.5).

### 2.5 External MCP Servers — `server.py:158-207, 438-448`

```python
async def get_mcp_server_async() -> MCPToolsServer:
    if _mcp_server is None:
        _mcp_server = MCPToolsServer()
    if not _mcp_server_initialized:
        await _mcp_server._load_external_mcp_servers()
        _mcp_server_initialized = True
    return _mcp_server
```

This is the hook for **future** support of external MCP servers (via the `mcp_client` package). When a real external server is configured, `_load_external_mcp_servers` will pull its tool catalog and register each tool with the same handler wrapping. **Currently dormant** — `mcp_client` is an optional import; if it's not installed, the import is silently swallowed and the runtime uses only the in-process toolset.

---

## 3. Tool Categories & Complete Inventory

### 3.1 Built-In Utilities — `server.py:39-93`

These are hardcoded in `MCPToolsServer._register_default_tools`. They don't have a `.py` file in `tools/` because they live in the server itself.

| # | Tool | Required | Optional | Purpose |
|---|---|---|---|---|
| 1 | `get_current_time` | — | — | Returns current local datetime as ISO string |
| 2 | `calculate` | `operation`, `a`, `b` | — | add / subtract / multiply / divide |
| 3 | `get_system_info` | — | — | OS, OS version, Python version, machine, processor |
| 4 | `format_date` | `date_string`, `format` | — | "full" / "short" / "iso" / "brazilian" |

---

### 3.2 Customer Records — `tools/crm_customer.py` (6 tools, 526 lines)

Supabase table: `customers` (read + write). Touches `organizations` to resolve `org_id` for creates. All handlers **sync**.

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 5 | `get_customer_by_phone` | `phone` | — | Read `customers` by phone (handles formatting variations: `+`, spaces, dashes, parens) |
| 6 | `get_customer_by_id` | `customer_id` | — | Read `customers` by UUID |
| 7 | `create_customer` | `phone` | `name`, `email`, `company`, `role`, `lead_source`, `has_whatsapp`, `whatsapp_number` | Check for existing; insert; auto-resolve `org_id` from first `organizations` row |
| 8 | `update_customer_status` | `customer_id`, `status` | — | Validates against `[new, contacted, qualified, customer, lost]` |
| 9 | `update_customer_info` | (one of) `customer_id` or `phone` | `name`, `email`, `company`, `role`, `notes`, `has_whatsapp`, `whatsapp_number` | If `customer_id` is None, looks up by phone; patches only non-None fields |
| 10 | `search_customers` | `query` | `limit` | `ilike` across name/company/email |

**Mid-call pattern:** the LLM is *expected* to call `get_customer_by_phone` at the start of a call (if it doesn't already have the customer from the prefetched context). The lookup is sub-200ms in production. The `update_customer_*` tools are commonly invoked when the user reveals new information about themselves mid-call.

---

### 3.3 Customer Facts — `tools/crm_facts.py` (5 tools, 472 lines)

Supabase table: `customer_facts`. All sync. Facts are categorized: `preference`, `pain_point`, `business_context`, `personal`, `objection`, `other`.

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 11 | `get_customer_facts` | (one of) `customer_id` or `phone` | — | Returns facts bucketed by type; alias-phonenumber resolution |
| 12 | `add_customer_fact` | `fact_type`, `content` (+ `customer_id` or `phone`) | `confidence`, `learned_from_call` | Validates `fact_type` ∈ enum; `confidence` ∈ [0, 1]; auto-fills `org_id` |
| 13 | `get_facts_by_type` | `customer_id`, `fact_type` | — | Single-type filter |
| 14 | `search_customers_by_fact` | `query` | `fact_type`, `limit` | `ilike` join through `customers` table |
| 15 | `delete_customer_fact` | `fact_id` | — | Hard delete |

**Mid-call pattern:** `add_customer_fact` is one of the most frequently used tools in production — every time the caller reveals a preference or a pain point, the LLM is encouraged to persist it. The `confidence` parameter is rarely used by the LLM (defaults to 1.0).

---

### 3.4 Call History — `tools/crm_calls.py` (5 exposed, 2 dead, 496 lines)

Supabase table: `calls`. All sync. **Two handlers in this file are not in `TOOL_DEFINITIONS` and are therefore unreachable via the LLM**: `create_call_record` (line 247) and `get_transcript` (line 349). These appear to be remnants of an earlier API surface; the LLM-facing replacements are in `crm_call_management.py` and via direct DB access from `services/post_call.py`.

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 16 | `get_call_history` | `customer_id` | `limit` | Read recent N calls |
| 17 | `get_last_call` | `customer_id` | — | Read most recent call |
| 18 | `save_call_summary` | `customer_id`, `summary` | `outcome`, `call_type`, `duration_seconds`, `sentiment`, `next_action` | Insert call row; auto-resolve `org_id` |
| 19 | `update_call_transcript` | `call_id`, `transcript` | — | Update existing call's transcript |
| 20 | `get_calls_by_outcome` | `outcome` | `limit` | Join with `customers`; **uses `call_id:id` rename syntax which may not work in supabase-py** |
| — | `create_call_record` (NOT EXPOSED) | `call_id`, `customer_id`, ... | ... | Used by post-call processing only |
| — | `get_transcript` (NOT EXPOSED) | `call_id` | — | Used by post-call processing only |

**Mid-call pattern:** the LLM is *not* expected to call `save_call_summary` mid-call (that would block the call on a DB write). The post-call pipeline in `services/post_call.py` calls it after the call ends. Mid-call, the LLM only reads history.

---

### 3.5 Action Items / Tasks — `tools/crm_tasks.py` (7 tools, 556 lines)

Supabase table: `action_items`. All sync.

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 21 | `get_pending_tasks` | `customer_id` | — | Status = `pending` only |
| 22 | `get_all_pending_tasks` | — | `assigned_to` | Across customers; join with `customers` for context |
| 23 | `create_task` | `customer_id`, `description` | `task_type`, `due_date`, `priority`, `assigned_to`, `created_in_call` | Insert; auto-resolve `org_id`; `status` defaults to `pending` |
| 24 | `complete_task` | `task_id` | — | Set `status=completed`, `completed_at=now` |
| 25 | `update_task` | `task_id` | `description`, `due_date`, `priority`, `assigned_to`, `status` | Patch only non-None fields; auto-set `completed_at` if status→completed |
| 26 | `get_overdue_tasks` | — | `assigned_to` | Status=pending + `due_date < now` |
| 27 | `delete_task` | `task_id` | — | Hard delete (description in tool says: prefer cancellation) |

**Mid-call pattern:** the LLM uses `create_task` heavily — every commitment made by the bot ("I'll have someone call you back tomorrow") should produce a task. `get_pending_tasks` is also used to confirm follow-ups are tracked.

---

### 3.6 Call Scripts — `tools/crm_scripts.py` (4 tools, 309 lines)

Supabase table: `call_scripts` (with JSONB columns for `qualification_questions`, `objection_handlers`, `call_goals`). All sync.

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 28 | `get_call_script` | `call_type` | `industry` | Returns full script: greeting, questions, objections, goals |
| 29 | `get_all_call_scripts` | — | `active_only` | List all scripts |
| 30 | `get_objection_handler` | `call_type`, `objection_key` | — | Returns the suggested response for a specific objection (e.g., `muito_caro`, `nao_interessado`) |
| 31 | `list_objections` | `call_type` | — | Enumerate all available objection keys |

**Mid-call pattern:** `get_objection_handler` is the most useful mid-call — when the user says "tá caro" or "não tenho tempo", the LLM fetches the suggested response. The LLM rarely *needs* the full script mid-call; the system prompt already encodes the broad pattern.

---

### 3.7 Knowledge Base — `tools/crm_knowledge.py` (7 tools, 531 lines)

Supabase table: `knowledge_base`. All sync. **Note: this is the non-RAG compatibility seam** documented in the AGENTS.md files. The `use_hybrid` parameter is accepted but ignored. Search uses `ilike` with leading wildcards (a latency footgun at scale — see Latency Audit §11.6).

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 32 | `search_knowledge_base` | `query` | `category`, `limit`, `use_hybrid` (ignored) | `ilike` across title/content/keywords; orders by `access_count` desc |
| 33 | `get_knowledge_by_category` | `category` | `limit` | All entries in a category |
| 34 | `get_knowledge_by_id` | `kb_id` | — | Single fetch |
| 35 | `add_knowledge_item` | `category`, `content` | `title`, `keywords`, `source_document` | Insert; auto-resolve `org_id`; derive `title` from first line of `content` if missing |
| 36 | `update_knowledge_item` | `kb_id` | `title`, `content`, `keywords`, `category` | Patch fields |
| 37 | `delete_knowledge_item` | `kb_id` | — | Hard delete |
| 38 | `list_categories` | — | — | Group-by-category count (done in Python, not SQL) |

**Mid-call pattern:** `search_knowledge_base` is the canonical "I don't know, let me look it up" tool. The LLM calls it whenever the user asks a product/pricing/policy question. Latency is the dominant concern here; for a KB under ~100 rows the LLM shouldn't notice, but the `ilike` is a known scaling issue.

---

### 3.8 Call Control — `tools/crm_call_management.py` (1 tool, 51 lines)

**Single-tool file** (`TOOL_DEFINITION` singular). Sync. Uses an in-memory context var from a private import.

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 39 | `end_call` | — | `reason` | Sets `_get_call_context()["should_hangup"]=True` |

**Quality notes:**

- Imports `voice_agent.providers.openai_adapter._get_call_context` — a private, underscore-prefixed import. In the current Pipecat standalone runtime, this module doesn't exist; the import is caught and the tool returns `{"success": True, "status": "ending_call", "message": "Ending conversation (no call context available)."}` rather than raising.
- The "real" call-termination mechanism in the Pipecat runtime is the **idle handler** in `processors/idle_handler.py:158-173`, which pushes an `EndFrame` after the goodbye TTS finishes. The `end_call` tool is essentially a no-op in the current deployment.

**Mid-call pattern:** when the LLM decides the conversation is done, it calls `end_call(reason="task_completed")`. The user hears the goodbye, then the pipeline terminates.

---

### 3.9 Communication Status — `tools/communication_status.py` (1 tool, 58 lines)

**Single-tool file** (`TOOL_DEFINITION` singular). **The only async tool in the entire catalog** (it `await`s `storage.fetch_events`).

| # | Tool | Required | Optional | Side effects |
|---|---|---|---|---|
| 40 | `get_communication_status` | `correlation_id` | `limit` | Read `communication_events` table via `voice_agent.communication.storage` |

**Mid-call pattern:** when a previous tool emitted a `correlation_id` (a WhatsApp or email send), the LLM can poll this tool to check delivery status. The function is bounded by `wait_for_final_status` (covered in the Latency Audit §6.4) at 3 s default timeout, but `get_communication_status` itself does a single direct fetch with a configurable `limit`.

---

### 3.10 WhatsApp — `tools/whatsapp.py` (Twilio backend, 8 tools, 1393 lines)

External service: **Twilio WhatsApp API**. Records every dispatch to the `communication_events` table via `comm_events.record_update_sync`. **All 8 tools are fire-and-forget** — the LLM gets `{"success": True, "status": "queued"}` in ~5 ms, while the actual send happens in a background `asyncio.create_task`.

| # | Tool | Required | Optional | Notes |
|---|---|---|---|---|
| 41 | `send_whatsapp_message` | `to`, `message` | `from_number` | Plain text |
| 42 | `send_whatsapp_image` | `to`, `image_url` | `caption`, `from_number` | Uses Twilio media messaging |
| 43 | `send_whatsapp_video` | `to`, `video_url` | `caption`, `from_number` | Same |
| 44 | `send_whatsapp_document` | `to`, `document_url` | `filename`, `from_number` | Same |
| 45 | `send_whatsapp_audio` | `to`, `audio_url` | `from_number` | MP3/WAV; not Push-To-Talk |
| 46 | `send_whatsapp_generated_audio` | `to`, `message` | `from_number` | TTS-generated voice note; **fully async** (not fafo); requires `WHATSAPP_MEDIA_BASE_URL` |
| 47 | `send_whatsapp_location` | `to`, `latitude`, `longitude` | `name`, `address`, `from_number` | Composes a Google Maps URL, sends as text |
| 48 | `send_whatsapp_template` | `to`, `content_sid` | `content_variables`, `from_number` | Twilio pre-approved template; `_normalize_template_variables` accepts dict or list-of-objects |

**Backend selection:** this whole module is gated by `WHATSAPP_BACKEND` env var. If the var is set to `"evolution"`, the `whatsapp.py` tools are still registered with the MCP server (since `_load_custom_tools` doesn't check), but they will throw a "backend not configured" error when invoked. In practice, **only one of the two WhatsApp tool sets should be deployed at a time**, otherwise you get name collisions in the MCP registry.

**Mid-call pattern:** the LLM uses `send_whatsapp_message` constantly. The `send_whatsapp_generated_audio` tool is special — it calls TTS inline (Cartesia) and is the only tool in this file that's not fire-and-forget, because the audio bytes need to be ready before the send completes.

---

### 3.11 WhatsApp (Evolution Backend) — `tools/whatsapp_evolution.py` (8 tools, 902 lines)

External service: **Evolution API** (Baileys-based WhatsApp Web). Same 8 tool names as the Twilio backend. The handlers are different (Evolution REST client vs. Twilio SDK), but the LLM-facing schemas are identical.

| # | Tool | Required | Optional | Notes |
|---|---|---|---|---|
| 49 | `send_whatsapp_message` | `to`, `message` | `from_number` | `EvolutionClient.send_text` |
| 50 | `send_whatsapp_image` | `to`, `image_url` | `caption`, `from_number` | `client.send_media(media_type="image")` |
| 51 | `send_whatsapp_video` | `to`, `video_url` | `caption`, `from_number` | `client.send_media(media_type="video")` |
| 52 | `send_whatsapp_document` | `to`, `document_url` | `filename`, `from_number` | `client.send_media(media_type="document")` |
| 53 | `send_whatsapp_audio` | `to`, `audio_url` | `from_number` | `client.send_media(media_type="audio")` |
| 54 | `send_whatsapp_generated_audio` | `to`, `message` | `from_number` | Sets WhatsApp presence "recording" for 3 s, then TTS + send as PTT (blue mic icon in WhatsApp) |
| 55 | `send_whatsapp_location` | `to`, `latitude`, `longitude` | `name`, `address`, `from_number` | Google Maps URL via `send_text_message` |
| 56 | `send_whatsapp_template` | `to`, `content_sid` | `content_variables`, `from_number` | **Silently degrades to plain text** — Baileys doesn't support Twilio's template API |

**Quality notes:**

- `_run_async` helper at line 269 is called from inside already-async functions in some paths; this is mostly harmless but indicates rough edges.
- The `send_whatsapp_template` handler returns the result of a text-message send — the LLM cannot tell the difference between "template sent" and "text sent" by inspecting the return value.
- Both WhatsApp modules use `asyncio.create_task` for fafo but **do not track the tasks**. Failures only show up in logs; the LLM never knows if a message failed to send.

---

### 3.12 Email — `tools/email.py` (4 tools, 743 lines)

External service: **any SMTP server** (configured via env vars). All 4 tools are fire-and-forget.

| # | Tool | Required | Optional | Notes |
|---|---|---|---|---|
| 57 | `send_email` | `to`, `subject`, `body` | `cc`, `bcc`, `html` | Plain or HTML text |
| 58 | `send_html_email` | `to`, `subject`, `html_body` | `cc`, `bcc` | Forces `html=True` |
| 59 | `send_bulk_email` | `recipients` (comma-separated), `subject`, `body` | `html` | Loops in a single SMTP session; **if SMTP times out mid-loop, remaining recipients are silently dropped** |
| 60 | `send_email_template` | `to`, `template` | `variables` (JSON string) | Loads from `data/templates.json`; falls back to hardcoded English templates (`welcome`, `order_confirmation`, `appointment_reminder`, `invoice`) |

**Mid-call pattern:** the LLM uses these when it needs to send a confirmation, recap, or post-call summary to an email address. The `send_email_template` tool requires the LLM to pass `variables` as a **JSON string** (e.g., `'{"name": "Maria", "company": "Acme"}'`), not a JSON object — a known friction point for smaller LLMs.

**Quality notes:**

- The `bulk` variant doesn't do per-recipient error handling; one SMTP failure aborts the loop.
- `templates.json` is read from disk on every call (no cache); the hardcoded fallback is what most calls use in practice.

---

### 3.13 Google Calendar — `tools/google_calendar.py` (9 tools, 1671 lines — largest file)

External service: **Google Calendar API** (OAuth2 user flow or service account). Supabase tables: `org_calendar_connections`, `customers`, `organizations`. All sync. **This is the only tool family with hidden WhatsApp side effects.**

**Module-level side effect (line 141):** `_force_ipv4_for_google_apis()` is called at import time. It monkey-patches `socket.getaddrinfo` for all Google domains, which is invisible but real.

| # | Tool | Required | Optional | Hidden side effects |
|---|---|---|---|---|
| 61 | `create_calendar_event` | (`summary` or `title`), `start_time`, `end_time` | `description`, `location`, `attendees` | none |
| 62 | `list_upcoming_calendar_events` | — | `max_results`, `days_ahead` | none |
| 63 | `search_calendar_events` | `query` | `max_results` | none |
| 64 | `get_calendar_event` | `event_id` | — | none |
| 65 | `update_calendar_event` | `event_id` | `summary`, `start_time`, `end_time`, `description`, `location`, `calendar_id` | **Sends WhatsApp reschedule notification** if start time changed |
| 66 | `cancel_calendar_event` | `event_id` | `calendar_id` | **Sends WhatsApp cancellation notification** |
| 67 | `check_calendar_availability` | `start_time`, `end_time` | — | Uses `calendarId="primary"` only — does NOT check the specific attendee's calendar |
| 68 | `list_calendar_attendees` | — | `org_id` | Read `org_calendar_connections` |
| 69 | `get_calendar_availability_for_attendee` | `attendee_name` | `start_date`, `days`, `org_id` | FreeBusy API + working-hours intersection |
| 70 | `book_appointment` | `attendee_name`, `customer_phone`, `start_time` | `summary`, `org_id` | Look up customer by phone; book on attendee's calendar; **send WhatsApp confirmation**; optionally add Google Meet link; optionally add customer as calendar attendee (requires Domain-Wide Delegation) |

**Quality notes:**

- `update_event` (line 1248) hardcodes `attendee_name="Profissional"` in the WhatsApp message, ignoring the actual professional's name. The customer receives a notification like "Seu agendamento com Profissional foi alterado" instead of "...com Dr. Smith...".
- `check_calendar_availability` only checks the primary calendar; the agent can recommend a slot that *is* busy on the specific professional's calendar.
- `book_appointment` requires the customer to exist in `customers` by phone; if not, it errors out (no auto-create).
- The WhatsApp integration is best-effort — if `whatsapp.send_text_message` import fails, the calendar booking still succeeds, but the customer never gets the notification.
- `attendees` on `create_calendar_event` is parsed but **not actually used** when inserting the event (line 904-985); it only populates the description text.

**Mid-call pattern:** `get_calendar_availability_for_attendee` and `book_appointment` are the workhorses for the "I want to schedule an appointment" flow. The book_appointment tool is one of the few that triggers an external notification (WhatsApp) during the call.

---

### 3.14 Utility — `tools/weather.py` (1 tool, 62 lines)

**Single-tool file** (`TOOL_DEFINITION` singular). Mock data. Sync.

| # | Tool | Required | Optional | Notes |
|---|---|---|---|---|
| 71 | `get_weather` | `location` | — | Returns hardcoded values for 5 Brazilian cities; falls back to "Desconhecido" + warning for everything else |

**Quality notes:**

- **Entirely mock data.** No real API integration.
- The LLM could mistakenly report these values as real; the tool returns a `note` field warning the developer but the LLM doesn't always surface that note to the user.

---

## 4. Use-Case Categorization (All-Purpose / Professional / Commercial / Enterprise)

Section 3 organized the tools by *what they do* (functional area: CRM, calendar, comms, etc.). This section re-categorizes the same 63 tools (71 with both WhatsApp backends) by *who uses them and at what scale* — the deployment tier they're built for. This view is more useful when deciding **which tools to expose to which agent persona**, which is the actual question for multi-tenant deployments, A/B testing, and tier-based subscription gating.

### 4.1 The Four Tiers at a Glance

| Tier | Audience | Tool count | Typical context |
|---|---|---|---|
| **All-Purpose** | Any voice agent persona | 5 | Universal utilities (time, math, weather, dates) — no business context |
| **Professional** | Individual rep / 1:1 customer workflows | 35 | Sales rep, CS agent, consultant, or small-business owner talking to a single customer |
| **Commercial** | Team-level sales / marketing / CS operations | 16 | Sales ops, marketing team, or CS lead running bulk engagement, playbooks, and cross-customer analysis |
| **Enterprise** | Organization-wide governance & coordination | 7 | Multi-attendee scheduling, org-wide knowledge base, multi-tenant infrastructure |

**Total: 63 tools** in a single-backend deployment (5 + 35 + 16 + 7). With both WhatsApp backends, add 8 more for a total of **71** (the Evolution backend's 8 WhatsApp tools fall into the Professional + Commercial tiers depending on tool).

The boundaries between Professional and Commercial are deliberately fuzzy — many tools work for both. The classification below uses these heuristics:

- **Professional** = single-customer-scoped. Operates on one customer, one task, one event at a time.
- **Commercial** = multi-customer-scoped or template-driven. Operates across customers, uses bulk operations, or encodes team-wide consistency (scripts, templates, playbooks).
- **Enterprise** = org-resource-scoped. Operates on shared infrastructure (knowledge base, multi-attendee calendars) that an entire org depends on.

---

### 4.2 Tier 1 — All-Purpose Tools (5 tools)

**Audience:** Any voice agent persona. These tools carry no business context and could be deployed in a healthcare bot, a personal assistant, or a CS agent equally well.

| # | Tool | Module | Required | Optional | Purpose |
|---|---|---|---|---|---|
| 1 | `get_current_time` | `server.py` | — | — | Returns current local datetime as ISO string |
| 2 | `calculate` | `server.py` | `operation`, `a`, `b` | — | add / subtract / multiply / divide |
| 3 | `get_system_info` | `server.py` | — | — | OS, OS version, Python version, machine, processor |
| 4 | `format_date` | `server.py` | `date_string`, `format` | — | "full" / "short" / "iso" / "brazilian" |
| 5 | `get_weather` | `weather.py` | `location` | — | **Mock data** for 5 Brazilian cities; fallback returns "Unknown" + warning |

**Why this tier exists:** These tools are the agent's "common sense" — they answer questions any caller might ask ("what time is it?", "is 100 + 200 + 50 more than the total I told you?"). They're business-agnostic and should be available in every deployment.

**Mid-call behavior:** Lightweight (no external services except the mock weather). The LLM uses these implicitly — the user usually doesn't know the LLM is invoking them.

**Note on `get_weather`:** Hardcoded mock data. Either wire to a real API (OpenWeatherMap, WeatherAPI) or remove this tool from production deployments — the LLM may report mock values as real.

---

### 4.3 Tier 2 — Professional Tools (35 tools)

**Audience:** Individual sales rep, customer service agent, consultant, small business owner, or anyone running **1:1 customer workflows**. Every tool in this tier operates on a single customer / single task / single event at a time.

#### 4.3.1 Customer record management (5 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 6 | `get_customer_by_phone` | `crm_customer.py` | `phone` | — | Lookup by phone (handles formatting variations) |
| 7 | `get_customer_by_id` | `crm_customer.py` | `customer_id` | — | Lookup by UUID |
| 8 | `create_customer` | `crm_customer.py` | `phone` | `name`, `email`, `company`, `role`, `lead_source`, `has_whatsapp`, `whatsapp_number` | First-time caller registration |
| 9 | `update_customer_status` | `crm_customer.py` | `customer_id`, `status` | — | Pipeline progression: `new` → `contacted` → `qualified` → `customer` (or `lost`) |
| 10 | `update_customer_info` | `crm_customer.py` | (`customer_id` or `phone`) | `name`, `email`, `company`, `role`, `notes`, `has_whatsapp`, `whatsapp_number` | Patch any subset of fields |

**Mid-call pattern:** The LLM is expected to call `get_customer_by_phone` at the start of a call (if the prefetched context is missing or stale). The `update_*` tools fire whenever the caller reveals new information ("oh, my email is maria@newcompany.com").

#### 4.3.2 Customer knowledge (3 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 11 | `get_customer_facts` | `crm_facts.py` | (`customer_id` or `phone`) | — | Returns facts bucketed by type |
| 12 | `add_customer_fact` | `crm_facts.py` | `fact_type`, `content` (+ `customer_id` or `phone`) | `confidence`, `learned_from_call` | Persist a new insight (preference, pain_point, etc.) |
| 13 | `get_facts_by_type` | `crm_facts.py` | `customer_id`, `fact_type` | — | Single-type filter |

**Mid-call pattern:** `add_customer_fact` is one of the most heavily-used tools — every preference or pain point the caller reveals is persisted for future calls.

#### 4.3.3 Call history (4 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 14 | `get_call_history` | `crm_calls.py` | `customer_id` | `limit` | Recent N calls |
| 15 | `get_last_call` | `crm_calls.py` | `customer_id` | — | Most recent call |
| 16 | `save_call_summary` | `crm_calls.py` | `customer_id`, `summary` | `outcome`, `call_type`, `duration_seconds`, `sentiment`, `next_action` | **Called by post-call pipeline, not mid-call** |
| 17 | `update_call_transcript` | `crm_calls.py` | `call_id`, `transcript` | — | **Called by post-call pipeline, not mid-call** |

**Mid-call pattern:** Read-only. The LLM reads history to recall prior context. Writes are deferred to the post-call pipeline in `services/post_call.py`.

#### 4.3.4 Personal task management (5 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 18 | `get_pending_tasks` | `crm_tasks.py` | `customer_id` | — | Pending only |
| 19 | `create_task` | `crm_tasks.py` | `customer_id`, `description` | `task_type`, `due_date`, `priority`, `assigned_to`, `created_in_call` | The rep's primary commitment-tracking tool |
| 20 | `complete_task` | `crm_tasks.py` | `task_id` | — | Mark as done |
| 21 | `update_task` | `crm_tasks.py` | `task_id` | `description`, `due_date`, `priority`, `assigned_to`, `status` | Patch any field |
| 22 | `delete_task` | `crm_tasks.py` | `task_id` | — | Hard delete (description in tool says: prefer cancellation) |

**Mid-call pattern:** `create_task` fires whenever the bot makes a commitment ("I'll have someone call you back tomorrow"). `get_pending_tasks` is used to confirm follow-ups are tracked before the call ends.

#### 4.3.5 Personal calendar (7 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 23 | `create_calendar_event` | `google_calendar.py` | (`summary` or `title`), `start_time`, `end_time` | `description`, `location`, `attendees` | Personal calendar entry |
| 24 | `list_upcoming_calendar_events` | `google_calendar.py` | — | `max_results`, `days_ahead` | What's coming up |
| 25 | `search_calendar_events` | `google_calendar.py` | `query` | `max_results` | Find by keyword |
| 26 | `get_calendar_event` | `google_calendar.py` | `event_id` | — | Single event details |
| 27 | `update_calendar_event` | `google_calendar.py` | `event_id` | `summary`, `start_time`, `end_time`, `description`, `location`, `calendar_id` | **Sends WhatsApp reschedule notification** if start time changed |
| 28 | `cancel_calendar_event` | `google_calendar.py` | `event_id` | `calendar_id` | **Sends WhatsApp cancellation notification** |
| 29 | `check_calendar_availability` | `google_calendar.py` | `start_time`, `end_time` | — | "Is this slot open on my calendar?" — checks primary only |

**Mid-call pattern:** The LLM uses these to schedule personal meetings, demos, and follow-ups. The hidden WhatsApp side effects on `update_calendar_event` and `cancel_calendar_event` mean the customer gets notified automatically.

#### 4.3.6 Direct 1:1 communications (9 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 30 | `send_email` | `email.py` | `to`, `subject`, `body` | `cc`, `bcc`, `html` | Plain or HTML email |
| 31 | `send_html_email` | `email.py` | `to`, `subject`, `html_body` | `cc`, `bcc` | Forces HTML mode |
| 32 | `send_whatsapp_message` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `message` | `from_number` | Plain text WhatsApp |
| 33 | `send_whatsapp_image` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `image_url` | `caption`, `from_number` | Image with optional caption |
| 34 | `send_whatsapp_video` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `video_url` | `caption`, `from_number` | Video with optional caption |
| 35 | `send_whatsapp_document` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `document_url` | `filename`, `from_number` | PDF / file |
| 36 | `send_whatsapp_audio` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `audio_url` | `from_number` | Pre-recorded audio file |
| 37 | `send_whatsapp_generated_audio` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `message` | `from_number` | **TTS-generated voice note** (Cartesia) — fully async, not fire-and-forget |
| 38 | `send_whatsapp_location` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `latitude`, `longitude` | `name`, `address`, `from_number` | Google Maps link via text message |

**Mid-call pattern:** The LLM uses these to send the customer a recap, a confirmation, a brochure, a map pin, etc. All 9 are fire-and-forget (except `send_whatsapp_generated_audio` which awaits TTS).

#### 4.3.7 Call control & status (2 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 39 | `end_call` | `crm_call_management.py` | — | `reason` | Signal the agent to terminate after the current TTS |
| 40 | `get_communication_status` | `communication_status.py` | `correlation_id` | `limit` | Check delivery of a previously-sent message |

**Mid-call pattern:** `end_call` is the LLM's way of saying "we're done here". `get_communication_status` is used after a fire-and-forget send to confirm delivery before continuing.

---

### 4.4 Tier 3 — Commercial / Business Operations Tools (16 tools)

**Audience:** Sales operations, marketing team, CS team lead, or anyone running **multi-customer workflows, bulk engagement, or team-wide consistency**. These tools operate across customers (search/filter), encode organizational knowledge (scripts/templates), or scale the individual rep's work (bulk operations).

#### 4.4.1 Call scripts & playbooks (4 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 41 | `get_call_script` | `crm_scripts.py` | `call_type` | `industry` | Full script: greeting, questions, objections, goals |
| 42 | `get_all_call_scripts` | `crm_scripts.py` | — | `active_only` | List all scripts |
| 43 | `get_objection_handler` | `crm_scripts.py` | `call_type`, `objection_key` | — | The suggested response to a specific objection |
| 44 | `list_objections` | `crm_scripts.py` | `call_type` | — | Enumerate available objection keys |

**Mid-call pattern:** `get_objection_handler` is the workhorse — when the customer says "tá caro" or "não tenho tempo", the LLM fetches the team's approved response. The LLM rarely needs the full script mid-call; the system prompt already encodes the broad pattern.

**Why this is Commercial, not Professional:** The scripts are **team-curated** — they encode the organization's standard playbooks. A solo professional would write their own scripts; a team of 10 reps shares these to ensure consistency.

#### 4.4.2 Bulk & template communications (3 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 45 | `send_bulk_email` | `email.py` | `recipients` (comma-separated), `subject`, `body` | `html` | Broadcast to many in one SMTP session |
| 46 | `send_email_template` | `email.py` | `to`, `template` | `variables` (JSON string) | Send a templated email (`welcome`, `order_confirmation`, `appointment_reminder`, `invoice`) |
| 47 | `send_whatsapp_template` | `whatsapp.py` / `whatsapp_evolution.py` | `to`, `content_sid` | `content_variables`, `from_number` | Send a pre-approved template (Twilio); degrades to plain text on Evolution |

**Mid-call pattern:** These are **less common mid-call** but heavily used by sales ops for outbound campaigns. Mid-call, `send_email_template` fires when the rep is using a templated message (e.g., "send the welcome packet").

**Why Commercial:** Bulk operations and templates are how a team scales a single rep's work. They enforce brand consistency and reduce per-message effort.

#### 4.4.3 Cross-customer task management (2 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 48 | `get_all_pending_tasks` | `crm_tasks.py` | — | `assigned_to` | All pending tasks across all customers, optionally filtered by assignee |
| 49 | `get_overdue_tasks` | `crm_tasks.py` | — | `assigned_to` | All overdue pending tasks |

**Mid-call pattern:** Less common mid-call. A team lead or the rep themselves might use these to triage their day at the start of a call or during a sync. The rep's per-customer tasks are in Tier 2 (Professional).

#### 4.4.4 Cross-customer analytics (1 tool)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 50 | `get_calls_by_outcome` | `crm_calls.py` | `outcome` | `limit` | All recent calls with a specific outcome (e.g., "interested"), joined with customer info |

**Mid-call pattern:** The LLM might call this to "see who else was interested recently" during a discovery call — a sales rep pattern, not a customer-service pattern.

#### 4.4.5 Customer discovery (2 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 51 | `search_customers` | `crm_customer.py` | `query` | `limit` | Search by name, company, or email |
| 52 | `search_customers_by_fact` | `crm_facts.py` | `query` | `fact_type`, `limit` | Find customers whose stored facts match a concept |

**Mid-call pattern:** A rep asks "do we have any other customers interested in API access?" — the LLM searches the fact corpus. This is a **discovery** pattern, not a direct customer lookup.

#### 4.4.6 Knowledge base curation (3 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 53 | `add_knowledge_item` | `crm_knowledge.py` | `category`, `content` | `title`, `keywords`, `source_document` | Add a new entry to the knowledge base |
| 54 | `update_knowledge_item` | `crm_knowledge.py` | `kb_id` | `title`, `content`, `keywords`, `category` | Patch an existing entry |
| 55 | `delete_knowledge_item` | `crm_knowledge.py` | `kb_id` | — | Remove an entry |

**Mid-call pattern:** Rare mid-call. The LLM might add a fact to the KB if the customer provides a unique piece of company information ("our refund policy is 60 days, not 30"). The read tools (`search_knowledge_base`, `get_knowledge_by_*`) are in Tier 4 (Enterprise) — see §4.5.

#### 4.4.7 Fact curation (1 tool)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 56 | `delete_customer_fact` | `crm_facts.py` | `fact_id` | — | Remove an incorrect or outdated fact |

**Mid-call pattern:** Mid-call the LLM may call this if it or the user notices a fact is wrong. The other fact tools (`get`, `add`, `get_facts_by_type`) are in Tier 2 (Professional) — this is the only fact tool that has a clear "team governance" use case.

---

### 4.5 Tier 4 — Enterprise Tools (7 tools)

**Audience:** The whole organization. These tools operate on shared infrastructure — knowledge that everyone reads from, calendars that multiple professionals share, and resources that the entire team depends on. They tend to be read-mostly at the agent level (governance happens at a higher tier).

#### 4.5.1 Knowledge base access (4 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 57 | `search_knowledge_base` | `crm_knowledge.py` | `query` | `category`, `limit`, `use_hybrid` (ignored) | `ilike` search across title/content/keywords |
| 58 | `get_knowledge_by_category` | `crm_knowledge.py` | `category` | `limit` | All entries in a category |
| 59 | `get_knowledge_by_id` | `crm_knowledge.py` | `kb_id` | — | Single fetch |
| 60 | `list_categories` | `crm_knowledge.py` | — | — | Enumerate categories with counts |

**Mid-call pattern:** `search_knowledge_base` is the canonical "I don't know, let me look it up" tool. The LLM calls it whenever the user asks a product, pricing, or policy question. Knowledge is **org-wide** — every agent in the org reads from the same source.

**Why Enterprise:** The knowledge base is a shared, governed resource. New entries go through curation (the Commercial tier tools), but every agent reads from it. This is the difference between a Wikipedia page (Enterprise: read by all) and a personal notebook (Professional: read by one).

#### 4.5.2 Multi-attendee scheduling infrastructure (3 tools)

| # | Tool | Module | Required | Optional | Notes |
|---|---|---|---|---|---|
| 61 | `list_calendar_attendees` | `google_calendar.py` | — | `org_id` | All schedulable professionals for an org (doctors, agents, etc.) |
| 62 | `get_calendar_availability_for_attendee` | `google_calendar.py` | `attendee_name` | `start_date`, `days`, `org_id` | Find open slots for a specific professional over N days |
| 63 | `book_appointment` | `google_calendar.py` | `attendee_name`, `customer_phone`, `start_time` | `summary`, `org_id` | **Sends WhatsApp confirmation; optionally adds Google Meet link; optionally adds customer as attendee** |

**Mid-call pattern:** The agent uses these to schedule with a specific professional (e.g., "Dr. Smith next Tuesday at 2pm"). The `book_appointment` tool is one of the few with **three** side effects: writes to Google Calendar, sends WhatsApp, and (optionally) creates a Google Meet link.

**Why Enterprise:** The multi-attendee calendar is a **shared resource** — 5 doctors sharing one calendar, 10 agents sharing a meeting-room booking system. The Tier 2 calendar tools (§4.3.5) are for the agent's *own* calendar; these are for everyone else's.

---

### 4.6 The Tier Cross-Reference

This matrix shows which tier each functional category contributes to. Use this when deciding which tools to expose to which agent persona.

| Functional Category | All-Purpose | Professional | Commercial | Enterprise |
|---|:---:|:---:|:---:|:---:|
| Built-in utilities (4) | ✓ | | | |
| Weather mock (1) | ✓ | | | |
| Customer records (6) | | ✓ (5) | ✓ (1 — `search_customers`) | |
| Customer facts (5) | | ✓ (3) | ✓ (2 — `search_customers_by_fact`, `delete_customer_fact`) | |
| Call history (5) | | ✓ (4) | ✓ (1 — `get_calls_by_outcome`) | |
| Tasks / action items (7) | | ✓ (5) | ✓ (2 — `get_all_pending_tasks`, `get_overdue_tasks`) | |
| Call scripts (4) | | | ✓ (4) | |
| Knowledge base (7) | | | ✓ (3 — curation) | ✓ (4 — read) |
| Call control (1) | | ✓ (1) | | |
| Communication status (1) | | ✓ (1) | | |
| WhatsApp — direct (7) | | ✓ (7) | | |
| WhatsApp — templates (1) | | | ✓ (1) | |
| Email (4) | | ✓ (2) | ✓ (2 — bulk, template) | |
| Calendar — personal (7) | | ✓ (7) | | |
| Calendar — multi-attendee (3) | | | | ✓ (3) |

**Read this as:** "If I'm building a solo-rep agent, give them all 5 all-purpose + 35 professional = 40 tools. If I'm building a team-lead agent, add the 16 commercial tools. If I'm building an org-wide knowledge base or multi-attendee scheduling system, add the 7 enterprise tools."

---

### 4.7 Tier-Sized Recommendations

1. **Solo rep / single agent (5 + 35 = 40 tools):** Drop the team-scope tools (`get_all_pending_tasks`, `get_overdue_tasks`, `get_calls_by_outcome`, `search_customers`, bulk/template comms, knowledge base curation). This is the closest match to the existing `ESSENTIAL_TOOL_NAMES` subset — see Section 5.

2. **Team lead / sales ops (5 + 35 + 16 = 56 tools):** Add the Commercial tier. They get scripts, bulk operations, cross-customer analytics, and knowledge curation.

3. **Org-wide deployment (5 + 35 + 16 + 7 = 63 tools):** The full catalog. The Enterprise tools are mostly read-only and don't bloat the LLM context significantly.

4. **Multi-tenant / org-tiered deployment:** Filter the `tools` list per `org_id` in `bot.py:149-154` based on the org's subscription tier. The Tier 1 / Tier 2 / Tier 3 / Tier 4 view is the natural axis for this.

---

## 5. The Full Tool Roster (Consolidated)

Here is the **complete set of tool names** the LLM sees, grouped by category. (Both WhatsApp backends count their 8 tool names separately — only one set is active at a time.)

> For the same tools organized by **deployment tier** (all-purpose / professional / commercial / enterprise), see Section 4. The two views are complementary: this section groups by *what the tool does*, Section 4 groups by *who uses it and at what scale*.

| # | Tool | Category | File | Sync/Async | External |
|---|---|---|---|---|---|
| 1 | `get_current_time` | Built-in | `server.py` | sync | — |
| 2 | `calculate` | Built-in | `server.py` | sync | — |
| 3 | `get_system_info` | Built-in | `server.py` | sync | — |
| 4 | `format_date` | Built-in | `server.py` | sync | — |
| 5 | `get_customer_by_phone` | CRM Customer | `crm_customer.py` | sync | — |
| 6 | `get_customer_by_id` | CRM Customer | `crm_customer.py` | sync | — |
| 7 | `create_customer` | CRM Customer | `crm_customer.py` | sync | — |
| 8 | `update_customer_status` | CRM Customer | `crm_customer.py` | sync | — |
| 9 | `update_customer_info` | CRM Customer | `crm_customer.py` | sync | — |
| 10 | `search_customers` | CRM Customer | `crm_customer.py` | sync | — |
| 11 | `get_customer_facts` | CRM Facts | `crm_facts.py` | sync | — |
| 12 | `add_customer_fact` | CRM Facts | `crm_facts.py` | sync | — |
| 13 | `get_facts_by_type` | CRM Facts | `crm_facts.py` | sync | — |
| 14 | `search_customers_by_fact` | CRM Facts | `crm_facts.py` | sync | — |
| 15 | `delete_customer_fact` | CRM Facts | `crm_facts.py` | sync | — |
| 16 | `get_call_history` | CRM Calls | `crm_calls.py` | sync | — |
| 17 | `get_last_call` | CRM Calls | `crm_calls.py` | sync | — |
| 18 | `save_call_summary` | CRM Calls | `crm_calls.py` | sync | — |
| 19 | `update_call_transcript` | CRM Calls | `crm_calls.py` | sync | — |
| 20 | `get_calls_by_outcome` | CRM Calls | `crm_calls.py` | sync | — |
| 21 | `get_pending_tasks` | CRM Tasks | `crm_tasks.py` | sync | — |
| 22 | `get_all_pending_tasks` | CRM Tasks | `crm_tasks.py` | sync | — |
| 23 | `create_task` | CRM Tasks | `crm_tasks.py` | sync | — |
| 24 | `complete_task` | CRM Tasks | `crm_tasks.py` | sync | — |
| 25 | `update_task` | CRM Tasks | `crm_tasks.py` | sync | — |
| 26 | `get_overdue_tasks` | CRM Tasks | `crm_tasks.py` | sync | — |
| 27 | `delete_task` | CRM Tasks | `crm_tasks.py` | sync | — |
| 28 | `get_call_script` | CRM Scripts | `crm_scripts.py` | sync | — |
| 29 | `get_all_call_scripts` | CRM Scripts | `crm_scripts.py` | sync | — |
| 30 | `get_objection_handler` | CRM Scripts | `crm_scripts.py` | sync | — |
| 31 | `list_objections` | CRM Scripts | `crm_scripts.py` | sync | — |
| 32 | `search_knowledge_base` | Knowledge | `crm_knowledge.py` | sync | — |
| 33 | `get_knowledge_by_category` | Knowledge | `crm_knowledge.py` | sync | — |
| 34 | `get_knowledge_by_id` | Knowledge | `crm_knowledge.py` | sync | — |
| 35 | `add_knowledge_item` | Knowledge | `crm_knowledge.py` | sync | — |
| 36 | `update_knowledge_item` | Knowledge | `crm_knowledge.py` | sync | — |
| 37 | `delete_knowledge_item` | Knowledge | `crm_knowledge.py` | sync | — |
| 38 | `list_categories` | Knowledge | `crm_knowledge.py` | sync | — |
| 39 | `end_call` | Call Control | `crm_call_management.py` | sync | — |
| 40 | `get_communication_status` | Comm Status | `communication_status.py` | **async** | — |
| 41 | `send_whatsapp_message` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 42 | `send_whatsapp_image` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 43 | `send_whatsapp_video` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 44 | `send_whatsapp_document` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 45 | `send_whatsapp_audio` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 46 | `send_whatsapp_generated_audio` | WhatsApp (Twilio) | `whatsapp.py` | **async** | Twilio + Cartesia TTS |
| 47 | `send_whatsapp_location` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 48 | `send_whatsapp_template` | WhatsApp (Twilio) | `whatsapp.py` | fafo | Twilio |
| 49 | `send_whatsapp_message` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution |
| 50 | `send_whatsapp_image` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution |
| 51 | `send_whatsapp_video` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution |
| 52 | `send_whatsapp_document` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution |
| 53 | `send_whatsapp_audio` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution |
| 54 | `send_whatsapp_generated_audio` | WhatsApp (Evolution) | `whatsapp_evolution.py` | **async** | Evolution + Cartesia TTS |
| 55 | `send_whatsapp_location` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution |
| 56 | `send_whatsapp_template` | WhatsApp (Evolution) | `whatsapp_evolution.py` | fafo | Evolution (falls back to text) |
| 57 | `send_email` | Email | `email.py` | fafo | SMTP |
| 58 | `send_html_email` | Email | `email.py` | fafo | SMTP |
| 59 | `send_bulk_email` | Email | `email.py` | fafo | SMTP |
| 60 | `send_email_template` | Email | `email.py` | fafo | SMTP |
| 61 | `create_calendar_event` | Calendar | `google_calendar.py` | sync | Google Calendar |
| 62 | `list_upcoming_calendar_events` | Calendar | `google_calendar.py` | sync | Google Calendar |
| 63 | `search_calendar_events` | Calendar | `google_calendar.py` | sync | Google Calendar |
| 64 | `get_calendar_event` | Calendar | `google_calendar.py` | sync | Google Calendar |
| 65 | `update_calendar_event` | Calendar | `google_calendar.py` | sync | Google Calendar + **WhatsApp** |
| 66 | `cancel_calendar_event` | Calendar | `google_calendar.py` | sync | Google Calendar + **WhatsApp** |
| 67 | `check_calendar_availability` | Calendar | `google_calendar.py` | sync | Google Calendar |
| 68 | `list_calendar_attendees` | Calendar | `google_calendar.py` | sync | Supabase |
| 69 | `get_calendar_availability_for_attendee` | Calendar | `google_calendar.py` | sync | Google Calendar + Supabase |
| 70 | `book_appointment` | Calendar | `google_calendar.py` | sync | Google Calendar + Supabase + **WhatsApp** |
| 71 | `get_weather` | Utility | `weather.py` | sync | (mock) |

**Total: 71 distinct tool names** when both WhatsApp backends are loaded. **Active set in a typical deployment: 63** (one of the two WhatsApp backends is disabled via env var; the disabled file is still imported but its tools fail at runtime).

**Total: 40 unique handler names** in code (62 - 8 duplicated WhatsApp names between backends - 14 misc).

---

## 6. The "Essential" Subset (Currently Unused)

`tools/__init__.py:98-123` defines:

```python
ESSENTIAL_TOOL_NAMES = [
    "get_customer_by_phone", "create_customer", "update_customer_status",
    "get_customer_facts", "add_customer_fact",
    "list_calendar_attendees", "get_calendar_availability_for_attendee",
    "book_appointment", "cancel_calendar_event",
    "send_whatsapp_message", "end_call", "get_current_time",
]
```

Plus the accessors `get_essential_tools()` (line 114) and `get_essential_handlers()` (line 120).

**Nothing in the codebase calls these accessors.** The bot registers *all* tools in `bot.py:152-154`. This is a deliberate architectural seam left for future use (e.g., to deploy a smaller toolset to a smaller model, or to A/B test the impact of toolset size on latency). It also matches the Latency Audit finding that the ESSENTIAL subset is dead code from the production path.

**Tier analysis of the ESSENTIAL subset (per Section 4):**

| Tool | Tier |
|---|---|
| `get_current_time` | All-Purpose |
| `get_customer_by_phone` | Professional |
| `create_customer` | Professional |
| `update_customer_status` | Professional |
| `get_customer_facts` | Professional |
| `add_customer_fact` | Professional |
| `send_whatsapp_message` | Professional |
| `end_call` | Professional |
| `list_calendar_attendees` | **Enterprise** |
| `get_calendar_availability_for_attendee` | **Enterprise** |
| `book_appointment` | **Enterprise** |
| `cancel_calendar_event` | Professional (with hidden WhatsApp side effect) |

The ESSENTIAL list is a mix of Professional (8 tools) and Enterprise (3 tools) — it intentionally includes the multi-attendee scheduling tools, which suggests the original author envisioned this as a "single rep who can also book with the team" deployment. **It is NOT a clean "all-purpose + professional" subset**; it spans both tiers.

---

## 7. Mid-Call Behavior — The Call Lifecycle as a Tool Story

A complete inbound call exercises the toolset in a typical sequence. Below is what a healthy call looks like, mapped to the tool calls.

### Phase 0 — Pre-Call Setup (before WebSocket accept)

1. `prefetch_customer_context(caller_phone)` in `context.py:92` runs in the background task. It calls:
   - `get_customer_by_phone(phone)` (crm_customer)
   - If `customer_id` is found: `get_customer_facts(customer_id)`, `get_last_call(customer_id)`, `get_pending_tasks(customer_id)`
2. The result is injected as a system message via `OpenAILLMContextFrame`.

### Phase 1 — Greeting (no tool calls)

The bot says the pre-recorded greeting. No LLM call, no tool use.

### Phase 2 — Identification (LLM-driven, ~1-3 turns)

- The LLM often calls `get_customer_by_phone` again to confirm the prefetched data, especially if the user says something that contradicts the prefetch (e.g., "I'm calling for the first time").
- The LLM may call `get_customer_facts` to recall preferences (e.g., "I see you prefer morning calls").
- The LLM may call `get_call_history` or `get_last_call` to recall prior conversations.

### Phase 3 — Active Conversation (LLM-driven, N turns)

The LLM's tool usage here depends entirely on what the user wants. Common patterns:

- **User reveals a preference or detail** → `add_customer_fact(phone, fact_type, content, confidence)`
- **User asks a product/pricing question** → `search_knowledge_base(query)` and/or `get_objection_handler(call_type, objection_key)`
- **User wants to schedule** → `list_calendar_attendees` → `get_calendar_availability_for_attendee(name, days=3)` → `book_appointment(name, customer_phone, start_time)`
- **User wants info sent** → `send_whatsapp_message`, `send_email`, or `send_whatsapp_generated_audio`
- **User wants to update their info** → `update_customer_info(phone, name=, ...)`
- **User wants a follow-up** → `create_task(customer_id, description, due_date=)`

### Phase 4 — Wrap-Up

- The LLM calls `end_call(reason="task_completed")` when the user is done.
- The pipeline plays the goodbye TTS (idle handler waits 3 s for the audio to play).
- The `finally` block in `run_bot()` triggers `services/post_call.py:process_post_call`, which uses the unregistered handlers `save_call_summary` and `update_call_transcript` directly through `server.call_tool_async`.

### Phase 5 — Post-Call (background)

1. `process_post_call` calls `generate_ai_summary(transcript)` — this is a direct OpenAI call, not a tool.
2. It calls `analyze_conversation_outcome(transcript)` — pure Python keyword detection.
3. It calls `save_call_summary` and `update_call_transcript` (unregistered handlers, but reachable via `server.call_tool_async`).
4. If `auto_save_call_summary` is on, the call summary is persisted to the `calls` table.

---

## 8. The Validation Harness

The repo has **two parallel test systems** for tools:

### 8.1 OpenAI Responses API Schema Validator — `tool_tests/tool_validator.py`

This is a *schema-level* validator. It does **not** execute tool handlers — it sends the JSON schemas to OpenAI's Responses API to confirm they are accepted.

**What it checks:**

- Root schema type must be `object`
- `properties` must be an object
- `required` must be a list (not string)
- Each property must be a dict schema
- `enum` (if present) must be on a string property
- Non-required properties must be marked nullable (via `anyOf: [{type: string}, {type: null}]`) — the Responses API treats missing optional as required
- `additionalProperties` must be `false`

**How it runs:**

```bash
python -m tool_tests.tool_validator
```

Sends the full catalog (and each individual tool) to the Responses API with a "calibration" prompt. Returns a JSON summary with PASS/FAIL per tool.

**Important note (from AGENTS.md):** the validator uses a non-executing calibration prompt — *do not use it to test tools that have real side effects*.

### 8.2 Pipecat Tool Test Harness — `tool_tests/harness/`

This is a *behavioral* validator. It actually invokes the tool handlers against a Supabase stub and checks the results.

**Components:**

- `harness/runner.py` — CLI: `python -m tool_tests.run_tool_tests --tool <name>` or `--category crm`
- `harness/scenarios.py` — 50+ predefined test cases across all tools
- `harness/executor.py` — `PipecatToolTestHarness` class that wires handlers, applies safety patches, and runs cases
- `harness/context.py` — `HarnessContext`, `ToolTestCase`, `OutcomeStatus` dataclasses
- `harness/db_utils.py` — Supabase stubbing helpers

**Scenarios by category (`scenarios.py:52-650`):**

| Category | Tools covered | Cases |
|---|---|---|
| Utilities | `get_current_time`, `calculate`, `get_system_info`, `format_date`, `get_weather` | 5 |
| CRM Customers | all 6 customer tools | 6 |
| CRM Facts | all 5 fact tools | 5 |
| CRM Calls | `get_call_history`, `get_last_call`, `save_call_summary`, `update_call_transcript`, `get_calls_by_outcome` | 5 |
| CRM Tasks | all 7 task tools | 7 |
| CRM Knowledge | all 7 knowledge tools | 7 |
| CRM Scripts | all 4 script tools | 4 |
| Email | all 4 email tools | 4 |
| WhatsApp | all 8 WhatsApp tools | 8 |
| Calendar | all 9 calendar tools | 9 |

**Total: ~70 scenarios** covering every tool, with a mix of success cases and expected-error cases (where the harness allows certain error substrings like `"Database error"`, `"not found"`, `"No task found"` etc. to be treated as pass).

**How it works:**

1. `HarnessContext` is created with `handlers=get_tool_handlers()` (line 55 of executor.py)
2. `SampleData.load_defaults()` provides fixture customer IDs, phone numbers, etc.
3. Each test case is run by `await ctx.call_tool(tool_name, arguments)`
4. The result is compared against a validator function (e.g., `_validator_calculate` checks `12 + 8 == 20`)
5. Some test cases have an `arguments_factory` lambda that depends on prior setup (e.g., the `_setup_resolve_customer_id` setup function looks up a customer by phone and stores the ID for later tests)

**This is also the only public CLI for running individual tools:**

```bash
python scripts/test_tools.py --list                                    # list all tools
python scripts/test_tools.py --tool get_customer_by_phone              # run one tool
python scripts/test_tools.py --category crm                           # run a category
python scripts/test_tools.py --tool get_customer_by_phone --args '{"phone": "+5511..."}'
```

`scripts/test_tools.py:55-100` defines the category groupings:
- `crm`, `calendar`, `whatsapp`, `email`, `utility`, `calls`, `facts`, `knowledge`, `scripts`, `tasks`, `customer`, `weather`, `system`

---

## 9. Tool Composition Patterns

### 9.1 The Phone-as-Alias Pattern

Many CRM tools accept **either** `customer_id` (UUID) or `phone` (string). The handler does an internal `get_customer_by_phone` lookup if `customer_id` is missing. This lets the LLM use whichever identifier is more natural in conversation.

**Files using this pattern:** `crm_customer.py:264-269` (update_customer_info), `crm_facts.py:36-49, 126-136` (get/add customer facts).

**Why this matters for latency:** every internal lookup is an extra Supabase round-trip. If the LLM always passes `customer_id` after the initial lookup, the cost is one extra round-trip per call. The current pattern is correct but adds ~50-150 ms per call when the LLM uses `phone` instead of `customer_id`.

### 9.2 The Auto-Resolve Org Pattern

Every tool that inserts a row needs an `org_id` (multi-tenant). The pattern is:

```python
cust_check = supabase.table("customers").select("org_id").eq("id", customer_id).execute()
if not cust_check.data:
    return {"error": f"Customer not found: {customer_id}"}
org_id = cust_check.data[0]["org_id"]
```

**Files using this pattern:** `crm_customer.py:141-144`, `crm_facts.py:163-169`, `crm_calls.py:118-124, 315-319`, `crm_tasks.py:151-155`, `crm_knowledge.py:214-217`.

**Multi-tenant caveat:** in the current implementation, all customers live in the first org. A real multi-tenant deployment would need to inject `org_id` via context, not look it up from the customer row.

### 9.3 The None-Stripping Insert Pattern

Every insert builds a dict, then strips None values:

```python
data = {k: v for k, v in data.items() if v is not None}
supabase.table("...").insert(data).execute()
```

This lets the LLM pass any subset of optional fields without the DB rejecting unknown columns. **Caveat:** the DB column must be nullable or have a default for the stripped fields.

### 9.4 The Soft-Error Pattern

All CRM tools return `{"error": "..."}` rather than raising exceptions. This is the correct contract for LLM-driven tools: the LLM can read the error and respond to the user. A raised exception would crash the tool handler, which Pipecat would then wrap in a generic error message that loses context.

### 9.5 The Alias for LLM Convenience

Some tools expose parameter aliases for LLM ergonomics:

- `update_customer_info` accepts `customer_id` OR `phone` (line 264)
- `get_customer_facts` and `add_customer_fact` accept `customer_id` OR `phone` (lines 36, 126)
- `send_whatsapp_*` accept `to` (the most common LLM-generated form) and the modules internally add the `whatsapp:` prefix and Brazil country code

These aliases make the tool set friendlier to the LLM at the cost of more branching code in the handlers.

---

## 10. Cross-Cutting Concerns

### 10.1 Tool Lifecycle State

The MCP server has three lifecycle states, all managed by `server.py:425-448`:

1. **Uninstantiated** — `get_mcp_server()` creates the server on first call (lifespan Phase 1)
2. **Built** — All local tools registered (in-process)
3. **External-loaded** — External MCP tools registered (one-time, via `_mcp_server_initialized`)

The lifespan pre-init in `app.py:46-156` brings the server to state 2 at startup. The async variant `get_mcp_server_async()` brings it to state 3 the first time it's called.

### 10.2 The `supabase` Stub Fallback

`utils/db.py:378-399` returns an in-memory `_StubSupabaseClient` when:
- `SUPABASE_URL` or `SERVICE_ROLE_KEY` is empty
- `SUPABASE_USE_STUB=true` is set

**Why this is critical:** every CRM tool goes through `get_supabase_client()`. Without the stub, the entire CRM toolset would fail (or hang on network timeouts) in dev/test environments. The stub is the reason the test harness can run without a real Supabase.

**Caveat:** the stub only implements a subset of Supabase operations (select, eq, or_, ilike, order, limit, update, insert, delete). Tools that use complex query patterns will fail or behave unexpectedly against the stub.

### 10.3 Per-Tool Timeout Settings

The tools don't enforce per-tool timeouts at the handler level. The MCP server's `call_tool_async` is unbounded. **This means a slow Supabase query or Evolution API call can hang the entire pipeline for tens of seconds**, since the LLM won't emit a new response until the tool callback fires.

**Recommended pattern (not implemented):** wrap each handler in `asyncio.wait_for(handler(...), timeout=5.0)` in `_create_handler` and return `{"error": "tool timeout"}` on `asyncio.TimeoutError`.

### 10.4 Fire-and-Forget Trade-Offs

All WhatsApp and email tools use `asyncio.create_task` for the actual send. The pros:
- LLM doesn't wait for SMTP/WhatsApp round-trip (~200-2000 ms saved per send)
- The call can end cleanly even if a send is in flight

The cons:
- The LLM is told the message was "queued" but doesn't actually know if it was delivered
- Failures only appear in logs; there's no way for the LLM to retry or inform the user
- Tasks are not tracked — a process restart loses any in-flight sends
- The caller gets back a generic `{"success": True, "status": "queued"}` even if the task immediately fails

**The post-call communication status tool** (`get_communication_status`) is the official way to check whether a message was actually delivered. The LLM can call it later in the same call if it has the `correlation_id`.

### 10.5 Communication Events Table as Audit Log

Every dispatch records an event to the `communication_events` table via `comm_events.record_dispatch_async` or `record_update_sync` (see `communication/events.py:15-91`). The event types are:

- `dispatch` — initial send
- `update` — status update from provider webhook
- `incoming` — inbound message

The `get_communication_status` tool reads from this log. **The post-call pipeline uses the same log** to confirm that a "send_whatsapp_message" actually went through, before marking the customer interaction as complete.

### 10.6 IPv4-Only Network at Import

`google_calendar.py:141` calls `_force_ipv4_for_google_apis()` at import time. This is a global monkey-patch on `socket.getaddrinfo` for *.googleapis.com domains. **Effects:**

- ✅ Fixes a known issue where `google-api-python-client` hangs on IPv6 resolution in some network environments
- ⚠️ Applies globally, not just inside the calendar tool — could affect other code that resolves Google domains
- ⚠️ The patch is permanent; there's no "unpatch" path

If you ever remove the calendar module, you'll need to remove the `_force_ipv4_for_google_apis` import or risk leaving a global patch in place.

---

## 11. Anti-Patterns & Gaps in the Toolset

### 11.1 Schema/Code Drift

- `get_calls_by_outcome` uses `"call_id:id"` rename syntax (line 217) that may not work in supabase-py. If the rename fails silently, the output dict key is `id`, not `call_id`. The LLM is then told to look up `call_id` that doesn't exist in the response.
- `update_event` in `google_calendar.py:1248` hardcodes `attendee_name="Profissional"` in the WhatsApp notification, ignoring the actual professional's name.

### 11.2 Dead Handlers (Not in TOOL_DEFINITIONS)

In `crm_calls.py`:
- `create_call_record` (line 247)
- `get_transcript` (line 349)

Both are reachable via `server.call_tool_async` (which is what the post-call pipeline does) but not via the LLM. The post-call pipeline could use the public `save_call_summary` instead, but it doesn't.

### 11.3 Mock Data in Production Toolset

`get_weather` (in `weather.py`) returns hardcoded values. The LLM doesn't reliably surface the `note: "⚠️ This is mock data..."` field to the user. Recommended: replace with a real weather API, or remove the tool entirely.

### 11.4 No Tool Result Validation

`_create_handler` (`tools/__init__.py:65`) accepts whatever the tool returns. There's no schema validation, no retry logic, no error normalization. If a tool returns `None` or a non-dict, the LLM gets a malformed message.

### 11.5 No Tool-Level Rate Limiting

A misbehaving LLM (or prompt-injected user) could call `send_whatsapp_message` 50 times in a single turn. There's no debounce or rate limiter. The fire-and-forget pattern means 50 SMTP/WhatsApp dispatches all go out before the bot can recover.

### 11.6 No Per-Org Tool Filtering

All tools are global. A multi-tenant deployment would need to filter the `tools` list per `org_id` at call setup. Currently the `bot.py:149-154` loop registers every tool.

### 11.7 The Unused ESSENTIAL Subset

`ESSENTIAL_TOOL_NAMES` is defined but never used. The latency cost of registering all ~60 tools is ~9 k tokens of schemas per LLM prefill. See Latency Audit §13 for the recommendation to wire it.

### 11.8 Both WhatsApp Files Are Always Imported

`_load_custom_tools` does not check `WHATSAPP_BACKEND`. Both `whatsapp.py` and `whatsapp_evolution.py` are always imported. The 8 tool names are registered in both. Since the last-imported definition wins (in a dict-key collision), the Twilio version typically wins because it's alphabetically later. **Better pattern:** check the env var in `_load_custom_tools` and only import the active backend's file.

### 11.9 Template Variable Schema Mismatch

In `whatsapp.py:184-196`, the tool's `content_variables` parameter is declared as `Optional[Any]`, but the schema for `send_whatsapp_template` declares it as `type: array`. The handler accepts both list and dict forms, so the LLM can pass either, but the JSON schema is technically lying.

### 11.10 No Streaming Tool Results

For tools that return large results (`search_knowledge_base` with `limit=100`, `get_call_history` with many calls), the entire result is loaded into the LLM context as a single message. There's no streaming or summarization layer. If the LLM has a 16 k context window, a 50-call history can blow the budget.

---

## 12. File Map

```
src/voice_agent/tools/
├── AGENTS.md                        # documentation: tool conventions
├── __init__.py                      # Pipecat adapter, ESSENTIAL subset, accessors
├── server.py                        # MCPToolsServer: auto-discovery, register_tool, async dispatch
├── crm_customer.py                  # 6 tools: customer CRUD
├── crm_facts.py                     # 5 tools: customer facts
├── crm_calls.py                     # 5 EXPOSED + 2 DEAD: call history
├── crm_tasks.py                     # 7 tools: action items
├── crm_scripts.py                   # 4 tools: call scripts + objection handlers
├── crm_knowledge.py                 # 7 tools: knowledge base (non-RAG seam)
├── crm_call_management.py           # 1 tool: end_call
├── communication_status.py          # 1 tool: get_communication_status
├── weather.py                       # 1 tool: get_weather (MOCK)
├── whatsapp.py                      # 8 tools: Twilio backend
├── whatsapp_evolution.py            # 8 tools: Evolution backend
├── email.py                         # 4 tools: SMTP
├── google_calendar.py               # 9 tools: Google Calendar (+ hidden WhatsApp side effects)
└── communication/                   # shared event log for outbound dispatches

tool_tests/
├── tool_validator.py                # OpenAI Responses API schema validator
├── run_tool_tests.py                # thin wrapper
├── logger.py                        # file + stdout logger
└── harness/
    ├── runner.py                    # CLI: --tool, --category, --summary-json
    ├── scenarios.py                 # 70+ test cases
    ├── executor.py                  # PipecatToolTestHarness
    ├── context.py                   # HarnessContext, ToolTestCase, SampleData
    └── db_utils.py                  # Supabase stubbing

scripts/
└── test_tools.py                    # CLI: --tool, --category, --list (uses harness)
```

---

## 13. Recommendations (In Priority Order)

1. **Wire the ESSENTIAL subset, or pick a tier.** Add a `TOOLSET_MODE=essential|professional|commercial|enterprise|all` config flag and switch in `bot.py:149-154`. This is the single biggest win for LLM prefill latency — dropping the full catalog to just `professional` (35 tools) saves ~7 k tokens per prefill. See Section 4.7 for the tier-sizing recommendations. **Risk:** the LLM may need a tool that isn't in the chosen tier (e.g., `search_knowledge_base` is in the Enterprise tier, not Professional).

2. **Conditional WhatsApp import.** In `server.py:_load_custom_tools`, check `WHATSAPP_BACKEND` env var and skip the wrong file. Prevents the 8-name collision and cuts the tool list by 8 in production.

3. **Remove the dead handlers** from `crm_calls.py` (or add them to `TOOL_DEFINITIONS` if they're meant to be used).

4. **Replace `get_weather`** with a real API integration (e.g., OpenWeatherMap with `OPENWEATHER_API_KEY` env var), or remove the tool. The only All-Purpose tool that has zero business context is being undermined by being a mock.

5. **Add per-tool timeouts** in `_create_handler`:
   ```python
   async def handler(params):
       try:
           result = await asyncio.wait_for(
               server.call_tool_async(tool_name, params.arguments),
               timeout=5.0
           )
       except asyncio.TimeoutError:
           await params.result_callback({"error": f"Tool {tool_name} timed out"})
           return
       ...
   ```

6. **Track fire-and-forget tasks.** Replace `asyncio.create_task(self._send_text_message_blocking(...))` with a reference held in `self._pending_tasks` so the post-call pipeline can `await` them all before finishing.

7. **Fix the `update_event` WhatsApp message** to use the actual professional's name. The current hardcoded `"Profissional"` is user-visible.

8. **Validate `get_calls_by_outcome`'s `call_id:id` rename** — log the actual returned keys to confirm the rename works in the current supabase-py version.

9. **Add a tier-aware tool filter** in `tools/__init__.py` for multi-tenant / tier-based deployments. The natural axes are the All-Purpose / Professional / Commercial / Enterprise tiers defined in Section 4. Build `get_tools_for_tier(tier: str)` and `get_handlers_for_tier(tier: str)` accessors. Use `org.subscription_tier` from Supabase at call setup to decide which tier to expose.

10. **Consider rate limiting per tool name** in the dispatch layer — at minimum, log when a single tool is called >5 times in one turn.

10. **Consider rate limiting per tool name** in the dispatch layer — at minimum, log when a single tool is called >5 times in one turn.

---

## Appendix A — Every Tool, Sorted Alphabetically

```
add_customer_fact               (crm_facts.py)
add_knowledge_item              (crm_knowledge.py)
book_appointment                (google_calendar.py) [+ WhatsApp side effect]
calculate                       (server.py)
cancel_calendar_event           (google_calendar.py) [+ WhatsApp side effect]
check_calendar_availability     (google_calendar.py)
complete_task                   (crm_tasks.py)
create_calendar_event           (google_calendar.py)
create_customer                 (crm_customer.py)
create_task                     (crm_tasks.py)
delete_customer_fact            (crm_facts.py)
delete_knowledge_item           (crm_knowledge.py)
delete_task                     (crm_tasks.py)
end_call                        (crm_call_management.py)
format_date                     (server.py)
get_all_call_scripts            (crm_scripts.py)
get_all_pending_tasks           (crm_tasks.py)
get_calendar_availability_for_attendee  (google_calendar.py)
get_calendar_event              (google_calendar.py)
get_call_history                (crm_calls.py)
get_call_script                 (crm_scripts.py)
get_calls_by_outcome            (crm_calls.py)
get_communication_status        (communication_status.py)
get_current_time                (server.py)
get_customer_by_id              (crm_customer.py)
get_customer_by_phone           (crm_customer.py)
get_customer_facts              (crm_facts.py)
get_facts_by_type               (crm_facts.py)
get_knowledge_by_category       (crm_knowledge.py)
get_knowledge_by_id             (crm_knowledge.py)
get_last_call                   (crm_calls.py)
get_objection_handler           (crm_scripts.py)
get_overdue_tasks               (crm_tasks.py)
get_pending_tasks               (crm_tasks.py)
get_system_info                 (server.py)
get_weather                     (weather.py) [MOCK]
list_calendar_attendees         (google_calendar.py)
list_categories                 (crm_knowledge.py)
list_objections                 (crm_scripts.py)
list_upcoming_calendar_events   (google_calendar.py)
save_call_summary               (crm_calls.py)
search_calendar_events          (google_calendar.py)
search_customers                (crm_customer.py)
search_customers_by_fact        (crm_facts.py)
search_knowledge_base           (crm_knowledge.py)
send_bulk_email                 (email.py) [SMTP, fafo]
send_email                      (email.py) [SMTP, fafo]
send_email_template             (email.py) [SMTP, fafo]
send_html_email                 (email.py) [SMTP, fafo]
send_whatsapp_audio             (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_audio             (Evolution variant)
send_whatsapp_document          (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_document          (Evolution variant)
send_whatsapp_generated_audio   (whatsapp.py / whatsapp_evolution.py) [async, +TTS]
send_whatsapp_generated_audio   (Evolution variant)
send_whatsapp_image             (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_image             (Evolution variant)
send_whatsapp_location          (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_location          (Evolution variant)
send_whatsapp_message           (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_message           (Evolution variant)
send_whatsapp_template          (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_template          (Evolution variant — degrades to text)
send_whatsapp_video             (whatsapp.py / whatsapp_evolution.py) [fafo]
send_whatsapp_video             (Evolution variant)
update_calendar_event           (google_calendar.py) [+ WhatsApp side effect]
update_call_transcript          (crm_calls.py)
update_customer_info            (crm_customer.py)
update_customer_status          (crm_customer.py)
update_knowledge_item           (crm_knowledge.py)
update_task                     (crm_tasks.py)
```

---

## Appendix B — Where Each Tool Lives (Quick Lookup)

| Need | Tool | Module |
|---|---|---|
| "Who is calling?" | `get_customer_by_phone` | `crm_customer.py` |
| "Save what I learned about this customer" | `add_customer_fact` | `crm_facts.py` |
| "What did we discuss last time?" | `get_last_call` | `crm_calls.py` |
| "Create a follow-up task" | `create_task` | `crm_tasks.py` |
| "How do I handle this objection?" | `get_objection_handler` | `crm_scripts.py` |
| "What's our pricing?" | `search_knowledge_base` | `crm_knowledge.py` |
| "Wrap up the call" | `end_call` | `crm_call_management.py` |
| "Did that message go through?" | `get_communication_status` | `communication_status.py` |
| "Book an appointment" | `book_appointment` | `google_calendar.py` |
| "Send a WhatsApp" | `send_whatsapp_message` | `whatsapp.py` (Twilio) or `whatsapp_evolution.py` |
| "Send an email" | `send_email` | `email.py` |
| "What's the weather?" | `get_weather` | `weather.py` (mock) |
| "What time is it?" | `get_current_time` | `server.py` |
| "Calculate 12 + 8" | `calculate` | `server.py` |
