# Tool Validation Harness

## OVERVIEW
This directory contains a local tool-schema validator and a separate scenario harness for the compatibility Pipecat tool handlers. Neither is the production control-plane tool gateway, and neither certifies live integrations.

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Convert/check tool schemas | `tool_validator.py` | Converts MCP definitions to strict Responses function schemas and reports local issues |
| Build or execute scenarios | `harness/scenarios.py`, `harness/executor.py` | Declarative cases and handler invocation, setup, validation, teardown |
| Harness types and fixtures | `harness/context.py` | `ToolTestCase`, shared context, outcome values, synthetic sample records |
| Harness command routing | `harness/runner.py`, `run_tool_tests.py` | CLI options and dispatch to schema checks and scenario execution |
| Validator regressions | `../tests/test_tool_validator.py` | Uses fake clients, mocked HTTP transport, synthetic events, and network denial |
| Verification scope | `../docs/development/PROJECT_VERIFICATION.md` | Gate meanings and limits on readiness claims |

## PATHS AND SIDE EFFECTS
- The root verification script runs `PYTHONPATH=src python -m tool_tests.tool_validator`. This loads the tool catalog and checks converted schema shape locally. It does not create an OpenAI client or send a provider request.
- Remote provider calibration is a distinct, explicit path: `run_tool_tests.py --remote-schema` requests an OpenAI Responses API schema smoke. It can incur network traffic and cost; do not invoke it without explicit authorization and suitable credentials.
- `run_tool_tests.py` without `--skip-schema` runs local schema checks and then invokes scenario handlers. Do not recommend or run it as a harmless schema check. Inspect the selected cases and environment first.
- The harness switches the tool environment to testing, creates a temporary directory, and patches email, WhatsApp/Twilio, and Google Calendar clients. Those patches are test aids, not a universal sandbox for every handler.
- `HarnessContext.call_tool` invokes loaded handler functions directly. CRM-backed handlers may reach the configured database; scenarios include writes with synthetic identifiers or content, but that does not make a production or shared database safe. Use isolated disposable fixtures and explicit approval before invoking scenarios that may write.
- `scripts/run_harness.py` is another scenario entry point. Its CRM, communication, calendar, and `all` suites execute handlers, not schema-only checks.

## COMPONENT ROLES
- `tool_validator.py` loads tool definitions, converts optional parameters to strict nullable properties, checks schema constraints, and only creates its provider client inside the remote validation path.
- `runner.py` parses tool filters and schema options, then assembles and executes the selected cases.
- `executor.py` loads handlers, applies temporary integration stubs, runs each case's setup and argument factory, invokes the handler through the context, assesses expected outcomes, and restores patches.
- `scenarios.py` defines utility, CRM, email, WhatsApp, calendar, task, call, and knowledge cases. It can generate unique IDs and synthetic CRM inputs; inspect cases before selecting them.
- `context.py` defines case/result contracts, default sample values, and the adapter used to invoke handlers. A fixture value is not evidence of isolated backing services.

## TESTING AND EVIDENCE
- Validator tests in `../tests/test_tool_validator.py` replace settings and provider clients, deny real socket connections, and use mock streams/transports. They verify local behavior and request handling without live provider traffic.
- Root verification coverage of schema conversion/calibration does not prove that tool execution succeeds against CRM, email, calendar, or messaging services.
- Harness scenario success, expected failure, or stub response is not live CRM, email, calendar, production, or provider certification. Follow the evidence boundaries in `../docs/development/PROJECT_VERIFICATION.md` and the readiness matrix before making readiness claims.
- Keep changes here focused on harness behavior and its fixtures. Production tool policy and catalog ownership live under `../src/voice_agent/tools/` and are documented separately.
