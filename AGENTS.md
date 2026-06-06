# AGENTS.md — Triple-Hybrid RAG

Operational guidance for AI coding agents working in this repository.
Every line should answer: "Would an agent likely miss this without help?"

## Repository Identity

- **What it is**: Triple-hybrid RAG library (Lexical + Semantic + Graph) with multimodal
  embeddings, advanced retrieval (HyDE, Self-RAG, Agentic RAG, etc.), governance, vault
  export, web intelligence, and analytics.
- **Language / runtime**: Python 3.12+. `src/` layout. `hatchling` build backend.
- **CLI**: `thr` (entry point in `pyproject.toml` → `triple_hybrid_rag.cli:main`).
- **Package manager**: `uv` (lockfile: `uv.lock`). **Never use `pip` directly.**
- **Storage**: PostgreSQL 16 + pgvector. Local port **54332** (not 5432) to avoid conflicts.
- **Graph backend**: PuppyGraph (Bolt 7697, HTTP 8192, Web UI 8091) is optional; SQL
  fallback (`graph/sql_fallback.py`) is the local no-infra default.
- **Dashboard**: FastAPI backend (`dashboard/backend/`, port 8009) + React/Vite frontend
  (`dashboard/frontend/`, port 5173). Optional component — leave it alone for core work.
- **No CI workflows** exist in `.github/workflows/`. The repo is not gated by an external CI;
  agents must run lint/typecheck/test locally.

## Build & Run

```bash
# Install
uv sync                     # core dependencies only
uv sync --group dev         # adds pytest, ruff, mypy
uv sync --extra full        # adds ML (sentence-transformers, torch) + OCR (pytesseract)
uv sync --extra ml          # ML only
uv sync --extra ocr         # OCR only

# Infrastructure
docker compose up -d        # PostgreSQL + pgvector + PuppyGraph

# Lint, format, typecheck (run on changed files; ruff before mypy before pytest)
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy src/

# Tests
uv run pytest                                          # all (skips ignored — see below)
uv run pytest tests/test_fusion.py -v                  # one file
uv run pytest tests/test_fusion.py::test_fuse_assigns_rrf_scores -v  # one test
uv run pytest tests/test_chunker.py::TestHierarchicalChunker::test_chunker_initialization -v
uv run pytest --cov=triple_hybrid_rag tests/           # with coverage

# CLI
uv run thr ingest <file> --tenant default --collection general [--ocr-mode qwen|deepseek|off|auto]
uv run thr retrieve "query" --tenant default [--collection X] [--top-k N]
uv run thr-dashboard                                    # start backend + frontend together
```

**Test discovery caveats** (from `pyproject.toml` `[tool.pytest.ini_options]`):
- `addopts` permanently **ignores** `tests/test_config_migration.py`,
  `tests/test_runtime_config_audit.py`, `tests/test_feature_flags.py`. Don't add new
  tests there expecting them to run; fix the ignore or rename/move the test.
- `pythonpath = "src"` — import as `from triple_hybrid_rag.x import y`.
- `filterwarnings = ["ignore::DeprecationWarning"]` — DeprecationWarnings are silenced.

## Project Structure

```
src/triple_hybrid_rag/      # Main library package (hatchling wheel target)
  config.py                 # RAGConfig(BaseSettings), get_settings(), reset_settings()
  types.py                  # SearchResult, Document, Chunk, Modality, ...
  rag.py                    # RAG orchestrator (used by CLI)
  cli.py                    # thr CLI (currently: ingest, retrieve only)
  dev.py                    # thr-dashboard combined runner
  providers.py              # Provider registry / factories
  contracts.py              # Cross-module protocol contracts
  capabilities.py           # Capability lifecycle registry
  rollback.py               # Rollback planning
  policy.py                 # Tenant / security policy
  observability.py          # OpenTelemetry tracing
  prometheus_metrics.py     # In-memory metrics registry
  mcp_adapter.py            # MCP read-only tools adapter
  mcp_contract.py           # MCP protocol types
  citations.py              # Citation assembly
  provenance.py             # Provenance chain tracking
  workflows.py              # Workflow DSL
  object_storage.py         # Object storage abstraction
  web_search.py             # Web search helpers
  code_*.py                 # Code-aware ingestion/retrieval primitives
  memory*.py                # Memory backends (zep, mem0, graphiti, compression)
  core/                     # embedder, reranker, chunker, fusion, entity extraction,
                            # jina_embedder, jina_reranker, local_vrag_*, embedding_cache,
                            # query_planner, rate_limiter, loop_manager
  ingestion/                # loaders, ingest (Ingestor), ocr, pipeline, semantic_chunker,
                            # pipelined ingestion, feed_ingestion, answer_to_corpus
  retrieval/                # hyde, self_rag, agentic_rag, corrective_rag, splade,
                            # diversity, caching, batching, observability, strategies,
                            # adaptive_fusion, context_compression, query_router
  graph/                    # Knowledge graph: schema, sql_fallback, backends (dual-DB
                            # router), claim_chains, blind_voting, cascade_reeval, voting
  pipeline/                 # PipelineBuilder (fluent API) + enhanced RAG orchestrator
  evaluation/               # Retrieval metrics (NDCG, MRR, Recall) + LLM-as-Judge
  agents/                   # Workforce agents, adversarial protocol, bias system,
                            # orchestration loop, dual-platform executor, tool registry
  analytics/                # Monte Carlo, Bayesian, EVT, HMM, game theory, copula,
                            # information theory, network analytics, time series
  export/                   # Vault (Obsidian), wiki, governance, lint, index/log
  governance/               # eval_gates, config_governance, doctor, lint, schema,
                            # graph_check, provenance_check, stale_claims, framework
  web/                      # fetcher, bluesky_jetstream, prediction_markets,
                            # institutional_monitor
  mcp/                      # MCP server primitives
  memory/                   # selective_forgetting, zep_adapter
  infrastructure/           # ipc (file-based), docker_runtime
  integration/              # project_oracle
tests/                      # All test_*.py files (see "Testing" below)
scripts/                    # Standalone validation scripts (NOT pytest) — see below
dashboard/
  backend/                  # FastAPI single-file main.py + session_store.py + tests/
  frontend/                 # React 19 + Vite 7 + TS 5.9 + reactflow + react-force-graph-2d
                            # (NOTE: README claims "reagraph" — that dep is NOT installed)
  htmx/                     # Server-rendered partials (optional routes, imported by main.py)
  certs/                    # Self-signed SSL (auto-fallback to HTTP if missing)
database/schema.sql         # Source of truth for tables/indexes/functions
infrastructure/puppygraph/  # schema.json + PuppyGraph-specific config
docs/                       # FEATURE_LEDGER, ARCHITECTURE, DATABASE_MIGRATIONS, ...
.env, .env.example          # **A real .env is checked in.** Do not commit secrets to it.
.opencode/oh-my-openagent.json  # Repo-local OpenCode agent model + category config
skills/triple-hybrid-rag/SKILL.md  # Operational skill for Hermes-compatible agents
```

## Infrastructure Gotchas

- **PostgreSQL port is 54332** (not 5432). `database/schema.sql` is mounted into
  `docker-entrypoint-initdb.d/` and runs only on first container creation.
- **Docker volume paths in `docker-compose.yml` are hardcoded to `/mnt/raid0/...`**.
  Edit `docker-compose.yml` to match your machine before first `docker compose up`,
  or set `docker compose down -v` and recreate.
- **PuppyGraph is optional.** Default local graph behavior is SQL fallback in
  `src/triple_hybrid_rag/graph/sql_fallback.py`. Don't assume the Bolt port (7697)
  is reachable in tests.
- **Dashboard SSL**: certs at `dashboard/certs/{key,cert}.pem`. Generate with:
  ```bash
  mkdir -p dashboard/certs && cd dashboard/certs
  openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes \
    -subj "/C=US/ST=Local/L=Local/O=Dev/CN=localhost"
  ```
  Backend falls back to HTTP if certs are missing. Frontend Vite is also HTTPS.
- **Dashboard backend has its own `requirements.txt`** and `tests/` directory — most of
  its deps are already in the root `pyproject.toml`; the `requirements.txt` is essentially
  a frozen reference. `dashboard/backend/venv/` is gitignored (separate virtualenv).

## Code Style

- **ruff**: line length 100, E501 ignored. Select: `E, F, W, I, N, UP, B, C4`.
  Target Python 3.12. Three import groups separated by blank lines: stdlib / third-party
  / local. Absolute imports only. Many modules use `from __future__ import annotations`.
- **mypy**: `python_version = "3.12"`, `warn_return_any = true`,
  `warn_unused_configs = true`, **`ignore_missing_imports = true`** (third-party stubs
  not required). Add a `pyright: ignore` comment when needed.
- **Type annotations**: every function signature has parameter and return types.
  Use `typing` generics (`List[str]`, `Optional[X]`, `Dict[K, V]`, `Tuple[...]`).
  Dataclass fields and `__init__` instance variables are always annotated.
- **Naming**: functions/methods `snake_case`; private helpers `_underscore_prefix`;
  classes `PascalCase`; constants `UPPER_SNAKE_CASE`; test files `test_<module>.py`;
  test classes `Test<Component>`; test functions `test_<behavior>`.
- **Error handling**: `try/except` + `logger.error/warning` + graceful fallback
  (e.g., return zero vectors on embedding failure). `tenacity` `@retry` for external
  API + DB. **No custom exception classes** — use stdlib with descriptive messages.
- **Docstrings**: Google style with `Args:`, `Returns:`, `Raises:`. Module-level
  docstring with feature bullets on core modules. Module logger: `logger = logging.getLogger(__name__)`.
  F-strings for log messages.
- **Architecture patterns**:
  - Classes for stateful services with init/close lifecycle (embedders, rerankers, pools).
  - Dataclasses for data containers with `@property` computed fields (`types.py`).
  - Factory functions for provider selection (e.g., `get_embedder()` in `core/embedder.py`).
  - Singleton for config: `get_settings()`; use `reset_settings()` in tests.
  - Every service class accepts `Optional[RAGConfig] = None`, defaulting to `get_settings()`.
- **Async**: pervasive `async/await`. `asyncpg` for DB pools; `httpx.AsyncClient` with
  lazy init for HTTP; `aiohttp` for batch ops; `asyncio.Semaphore`/`Lock` for
  concurrency control.
- **Configuration**: single `RAGConfig(BaseSettings)` in `config.py` using
  `SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")`.
  Field defaults via `Field(default=..., description=...)`. See `.env.example`
  (~280 lines, every feature flag).

## Testing

- **Framework**: pytest + `pytest-asyncio==1.3.0` (do not upgrade without testing).
  `asyncio_mode = "auto"` — no `@pytest.mark.asyncio` decorator needed.
- **There IS a shared `tests/conftest.py`** (ignore the older "no conftest" claim).
  It registers VCR options (`--record-mode`, `--block-network`) and **auto-attaches
  pytest markers** based on file path and stem:
  - `tests/contracts/` or `*_contract.py` → `contract`
  - `tests/integration/` → `integration`
  - `tests/security/` or `*security*`/`*safety*` → `security`
  - `tests/mcp/test_mcp_smoke.py` → `slow`; other `tests/mcp/` → `contract`
  - `*_e2e.py` or `*e2e*` → `e2e` + `slow`
  - `*jina_e2e*`, `*live*`, `*live_provider*`, `*vector_stores_live*` → `requires_api_key` / `requires_docker`
  Use `pytest -m contract`, `-m "not slow"`, `-m "not requires_api_key"`, etc.
- **Subdirectories** to be aware of: `tests/contracts/` (shared fakes: `fake_providers.py`,
  `fake_stores.py`, `api_helpers.py` — **these are library fakes, not pytest tests**),
  `tests/integration/`, `tests/security/`, `tests/mcp/`, `tests/parity/`,
  `tests/cassettes/` (VCR cassettes, has its own conftest).
- **No `conftest.py`** in the repo root or under `src/` — only inside `tests/` and
  the dashboard backend's own `tests/`.
- **Mocking**: `unittest.mock` (MagicMock, AsyncMock, patch), `monkeypatch`, and the
  fakes in `tests/contracts/fake_providers.py` & `fake_stores.py`. Helper factories
  like `_make_result(text, channel, score)` for building test data.
- **Assertions**: plain `assert`, `pytest.approx` for floats. Instantiate `RAGConfig(...)`
  with inline overrides — never depend on `.env` in tests.
- **E2E**: gate with `pytestmark = pytest.mark.skipif(not os.getenv("KEY"), ...)`. Tests
  should not require running infra (DB, APIs) unless explicitly E2E.
- **`scripts/` are NOT pytest tests** — they are standalone validation scripts
  (`benchmark.py`, `e2e_benchmark.py`, `run_eval_suite.py`, `validate_*.py`,
  `full_pipeline_test.py`, etc.). Run with `uv run python scripts/<name>.py`. Pytest
  discovery is scoped to `tests/` so they are excluded automatically.

## OpenCode & Skill Configuration

- `.opencode/oh-my-openagent.json` is the **agent model + category config** for this
  repo. Don't edit it casually — model choices there override defaults.
- `skills/triple-hybrid-rag/SKILL.md` is the **Hermes-compatible operational skill**
  with detailed safety boundaries, query patterns, and CLI defaults. Read it before
  non-trivial work in this repo. Treat it as guidance, not as permission to bypass
  the user's explicit instructions.
- The plan directories `.sisyphus/plans/`, `.sisyphus/drafts/`, `.sisyphus/notepads/`,
  `.sisyphus/evidence/`, `.omo/plans/`, `.omo/drafts/`, `.omo/notepads/`, `.omo/evidence/`
  are session state. **Do not edit plan files; do not mark plan checkboxes.**

## Safety Boundaries (Apply By Default)

- Treat the repo as **local-first, no-network** unless the task explicitly scopes infra.
  Default to fake providers and local fixtures; don't reach for live Docker, PostgreSQL,
  embedding APIs, or `docker compose up -d` unless asked.
- **No commits, amends, or force-pushes** unless explicitly requested.
- **No new dependencies** without explicit scope (don't touch `uv.lock` or
  `pyproject.toml` for a docs-only or behavior-only task).
- **No live provider calls** (OpenAI, Jina) in unit tests or during routine validation.
  E2E tests that need keys must be skipped when `KEY` env vars are missing.
- **No destructive graph or schema writes** without explicit scope. `thr db-migrate --check`
  is read-only; never run a live migration casually.
- **Redact secrets, tenant data, private document bodies** from logs, traces, and notepads.
- **Tenant isolation** must be preserved on every retrieval, graph, and storage path.
- **Provenance and citation fields** are contract surfaces — don't remove them to
  simplify response objects.
- **Never bypass eval gates** to promote a gated feature; capability lifecycle rules
  in `docs/FEATURE_LEDGER.md` are policy.
- **Existing `.env` is checked in** — do not add or rotate secrets there without
  explicit instruction. Treat it as a working draft, not a public artifact.

## When To Ask

- Task requires secrets that are not available.
- Destructive migration or data deletion requested ambiguously.
- External/sensitive provider use required but not approved.
- Feature promotion conflicts with capability-lifecycle evidence.
- Plan scope and user scope require materially different work.
- Three materially different fix attempts failed and `oracle` could not resolve.
- For routine local validation, do not ask — just run the focused check.
