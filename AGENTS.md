# AGENTS.md - Triple-Hybrid RAG

Operational guidance for future OpenCode sessions in this repository. Every line should answer: "Would an agent likely miss this without help?"

## Repo Identity

- Triple-Hybrid RAG is a Python package for lexical, semantic, and graph retrieval with multimodal ingestion, governance, dashboard, web, memory, and analytics layers.
- Runtime is Python >=3.12, `src/` layout, `hatchling` build backend, package `triple_hybrid_rag`.
- Use `uv`, not `pip`, for project commands. `uv.lock` is the lockfile.
- CLI entry point is `thr = triple_hybrid_rag.cli:main`; dashboard runner is `thr-dashboard = triple_hybrid_rag.dev:main`.
- `src/triple_hybrid_rag/cli.py` currently defines only `ingest` and `retrieve` parser entries.
- Some docs or tests mention governance commands such as doctor, eval-gates, db-migrate, rollback, lint, graph-check, provenance-check, stale-claims, and export-wiki. Verify executable source before using or documenting them.
- RAG orchestrator is `src/triple_hybrid_rag/rag.py`.
- `database/schema.sql` is the schema baseline. `docs/DATABASE_MIGRATIONS.md` describes migration conventions, but schema or data writes are not routine validation.

## Commands Agents Usually Need

```bash
# Install
uv sync
uv sync --group dev
uv sync --extra ml
uv sync --extra ocr
uv sync --extra full

# Python checks, choose focused paths
uv run ruff check <paths>
uv run ruff format --check <paths>
uv run mypy <paths>

# Tests
uv run pytest
uv run pytest tests/test_fusion.py -v
uv run pytest tests/test_fusion.py::test_fuse_assigns_rrf_scores -v
uv run python scripts/run_test_group.py --group unit
uv run python scripts/run_test_group.py --group contract
uv run python scripts/run_test_group.py --group integration
uv run python scripts/run_test_group.py --group dashboard
uv run python scripts/run_test_group.py --group all-safe
uv run python scripts/run_test_group.py --group ci

# Current CLI surface
uv run thr ingest <file> --tenant default --collection general [--ocr-mode qwen|deepseek|off|auto]
uv run thr retrieve "query" --tenant default [--collection X] [--top-k N]

# Dashboard runner, inspect before starting services
uv run thr-dashboard --print-command
uv run thr-dashboard
```

- Run `uv run thr-dashboard` only when Docker, npm, and dashboard scope are intended. It starts Docker Compose `postgres`, waits for DB readiness, runs `npm install` if `dashboard/frontend/node_modules` is missing, then starts backend and frontend.
- For dashboard frontend scope only, run these from `dashboard/frontend`: `npm run dev`, `npm run build`, `npm run lint`, `npm run test`, `npm run test:e2e`.
- Scripts under `scripts/` are not pytest-discovered because pytest `testpaths` is `tests`. Run scripts with `uv run python scripts/<name>.py`.
- Local search found no `.github/workflows`, `Makefile`, `justfile`, or `.pre-commit-config.yaml`; do not assume a hidden CI/task runner.

## Testing Quirks

- `pyproject.toml` sets `testpaths = ["tests"]`, `pythonpath = "src"`, `asyncio_mode = "auto"`, `asyncio_default_fixture_loop_scope = "function"`, and ignores `DeprecationWarning`.
- Pytest `addopts` currently ignores only `tests/test_feature_flags.py`.
- `tests/conftest.py` registers `--record-mode` and `--block-network`. With `--block-network`, socket and DNS calls are blocked.
- Read `tests/cassettes/record_modes.md` before recording or rewriting provider cassettes.
- `tests/conftest.py` auto-adds markers from paths and names: contracts get `contract`; integration gets `integration`; security or safety gets `security`; e2e gets `e2e` and `slow`.
- `tests/mcp/test_mcp_smoke.py` gets `slow`; other `tests/mcp/` tests get `contract`.
- `jina_e2e`, `live`, and live test names get `requires_api_key`; `vector_stores_live` and `live_provider_harness` get `requires_docker`.
- Tests often instantiate `RAGConfig(_env_file=None)`. Unit tests should not depend on workspace `.env` values.
- Use fake providers, fixtures, and marker selection before reaching for Docker, DBs, browsers, or external APIs.

## Config And Providers

- `RAGConfig` in `src/triple_hybrid_rag/config.py` reads `.env` and `triple-hybrid-rag.toml` with `extra="ignore"` and `case_sensitive=False`.
- `rag_config_toml_path` says TOML values override `.env` values when both are present.
- Defaults include Jina cloud providers for embeddings and reranking, so routine validation must avoid live provider calls unless scoped.
- Default database URL points to local PostgreSQL pgvector on port `54332`, not `5432`.
- Default `rag_graph_backend` is `puppygraph`, but graph code also has SQL fallback in `src/triple_hybrid_rag/graph/sql_fallback.py`. Verify task-specific backend assumptions.
- `src/triple_hybrid_rag/graph/backends.py` says PostgreSQL is the required graph baseline and optional SDK-backed graph stores require explicit client injection.

## Infrastructure Gotchas

- `docker-compose.yml` exposes PostgreSQL pgvector at `54332`, PuppyGraph Bolt at `7697`, PuppyGraph HTTP at `8192`, and PuppyGraph Web UI at `8091`.
- `docker-compose.yml` has hardcoded bind mounts under `/mnt/raid0/triple-hybrid-rag/...`. Do not start Compose casually on a new machine.
- `database/schema.sql` is mounted into PostgreSQL init as `01_schema.sql` and only runs on first container creation.
- Dashboard backend is `dashboard/backend/main.py` on port `8009`. It uses HTTPS when `dashboard/certs/key.pem` and `dashboard/certs/cert.pem` exist, otherwise HTTP.
- Dashboard frontend is `dashboard/frontend` on port `5173`.
- `dashboard/frontend/package.json` installs React 19, Vite 7, TypeScript 5.9, `reactflow`, and `react-force-graph-2d`.
- Reagraph docs may exist, but `dashboard/frontend/package.json` does not install `reagraph`.

## OpenCode, Plans, And Local Files

- `.gitignore` ignores `.env` and `.opencode/`. Do not claim `.env` is checked in.
- Local search found `.opencode/oh-my-openagent.json.bk`, not `.opencode/oh-my-openagent.json`. Do not rely on repo-local OpenCode config unless the file exists.
- `skills/triple-hybrid-rag/SKILL.md` exists and is useful operational guidance, but it contains stale CLI-command claims. Trust executable source first.
- `.sisyphus/` and `.omo/` are session, plan, notepad, and evidence state. Do not edit plan files or mark plan checkboxes.

## Safety Boundaries

- Treat this repo as local-first and no-network by default.
- Do not run live OpenAI, Jina, embedding, OCR, reranker, browser, or provider probes unless the task explicitly scopes them.
- Do not run `docker compose up`, DB writes, schema writes, dashboard services, `npm install`, or external provider checks unless task scope requires them.
- Do not add dependencies for docs-only or behavior-only tasks. Do not touch `uv.lock` or `pyproject.toml` without explicit dependency scope.
- Preserve tenant isolation on retrieval, graph, auth, dashboard, and storage paths.
- Preserve provenance, citation, evidence, and redaction fields. They are contract surfaces, not cleanup targets.
- Redact secrets, tenant data, private document text, provider tokens, and API keys from logs, traces, docs, and notepads.
- Stop and ask for missing secrets, destructive data or schema changes, sensitive provider use, or feature promotion that conflicts with `docs/FEATURE_LEDGER.md` or `docs/ARCHITECTURE_DECISION_LEDGER.md`.

## Validation Posture

- Trust executable sources over prose: `pyproject.toml`, CLI parsers, package manifests, source files, and tests beat README or skill claims.
- Run the narrowest relevant check first, then widen only when needed.
- For Python code changes, prefer `ruff check`, `ruff format --check`, `mypy`, and focused pytest paths before broader suites.
- For docs-only changes, verify ASCII, line count, stale command claims, and links or paths touched by the edit.
