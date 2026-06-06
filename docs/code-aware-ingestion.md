# Code-Aware Ingestion V1

Code-aware ingestion is an opt-in scaffold for reading source repositories as data. It is disabled by default and does not replace normal document ingestion.

## Scope And Status

- Default posture: off with `RAG_CODE_INGESTION_ENABLED=false` and `RAG_CODE_INGESTION_MODE=disabled`.
- Explicit mode: CLI callers must pass `thr ingest <repo> --code-aware` and configure both `RAG_CODE_INGESTION_ENABLED=true` and `RAG_CODE_INGESTION_MODE=code`.
- Capability status: `code_aware_ingestion` is scaffold-only and runtime-unselectable until dependency, license, policy, and eval evidence are approved.
- Normal ingestion remains document-oriented and does not include `.py`, `.ts`, `.tsx`, `.js`, or `.jsx` in the default extension set.

## Configuration

- `RAG_CODE_ALLOWED_ROOTS` is required for backend-local scans and limits source reads to approved roots.
- `RAG_CODE_MAX_FILES`, `RAG_CODE_MAX_FILE_BYTES`, `RAG_CODE_MAX_TOTAL_BYTES`, `RAG_CODE_MAX_ARCHIVE_UNCOMPRESSED_BYTES`, and `RAG_CODE_MAX_DEPTH` enforce hard caps.
- `RAG_CODE_IGNORE_GLOBS` augments built-in ignores for `.git`, `node_modules`, `dist`, `build`, `vendor`, virtualenvs, `__pycache__`, minified bundles, and maps.
- Root `.gitignore` entries are honored for local and uploaded archive snapshots. Negated re-includes remain ignored in v1.
- `RAG_CODE_PARSER_DEPENDENCY_MODE=contract_only` and `RAG_CODE_PARSER_FALLBACK_MODE=skip` document that unapproved parsers do not run.

## Supported Languages And Parser Statuses

- Scanner-recognized languages are Python, TypeScript, and JavaScript for `.py`, `.ts`, `.tsx`, `.js`, and `.jsx`.
- Python uses the standard-library AST parser and may emit module, class, function, and method symbols with source spans.
- TypeScript and JavaScript are scanner-supported but parser-degraded in v1; they do not emit synthetic symbols.
- Ruby and other languages are unsupported and remain manifest-only.
- Parse statuses are `parsed`, `degraded`, `unsupported`, `parse_error`, `skipped_ignored`, `skipped_binary`, `skipped_oversize`, and `skipped_secret`.

## Security Policy

- Source files are read as bytes/text data only. The scanner, chunker, graph builder, retrieval provenance, blast-radius reports, and wiki export must not import source packages, execute source code, run package managers, run builds, run tests, start watchers, or make network calls.
- Backend-local scans reject paths outside allowed roots, symlinks, traversal, absolute archive members, archive links, nested unsafe members, binary files, oversize files, excessive depth, excessive file count, and excessive total bytes.
- Secret paths such as `.env*`, private keys, and `credentials.json` are manifest-only `skipped_secret` entries with no checksum or raw content. Secret-like content markers are skipped before downstream chunking, graph writes, retrieval, or export.
- Vendor, generated, build, and dependency directories are ignored conservatively and may appear only as skipped aggregate counts in export surfaces.
- Tenant isolation is encoded into code graph IDs and store queries. Live Postgres deployments must keep the same application tenant checks and request-bound RLS-equivalent transaction context used by other tenant-bearing tables.

## Graph Schema

- Code graph data is stored only in the `rag_code_*` namespace: `rag_code_files`, `rag_code_modules`, `rag_code_symbols`, and `rag_code_edges`.
- Node types are `code_file`, `code_module`, and `code_symbol`.
- Relation types are limited to `defines`, `imports`, and `depends_on`.
- Code symbols are not written to `rag_entities`, and code dependencies are not written to `rag_relations`.
- External or unresolved imports are retained as module metadata and are not materialized as fake nodes.

## Retrieval Metadata

- Code retrieval is gated by explicit code mode plus the code-aware ingestion eval gate.
- Parsed code citations include repo-relative path, line range, parser status, source checksum, evidence IDs, symbol kind, qualified name, and `symbol_precise=true`.
- Degraded or unsupported code citations are file-precision only with `symbol_precise=false`; symbol-specific claims are cleared.
- Non-code retrieval citation and provenance behavior is unchanged when code-aware ingestion is disabled.

## Blast Radius

- Blast-radius reports are deterministic and static over the tenant-scoped code graph snapshot.
- Reports list impacted files, symbols, resolved local dependencies, unresolved imports, parser coverage, skipped/degraded limitations, and a stable report hash.
- Reports never claim runtime behavior, call impact, dynamic dispatch, test failures, package impact, or production traffic impact.

## Code Wiki Export

- Code wiki export emits deterministic `code/*` logical files only when code graph records exist.
- Public pages include file tree, module index, symbol index, dependency summaries, parser coverage, and static blast-radius pages.
- Secret and ignored scanner entries appear only as aggregate safe skipped counts. Raw secret bodies, backend absolute paths, ignored dependency paths, and provider internals must not be emitted.
- Exports are pure bundle construction over snapshots and do not mutate corpus, review, graph, eval, or provider state.

## API Surface

- V1 currently exposes code-aware behavior through internal service seams, CLI gating, retrieval metadata, blast-radius service objects, and wiki export snapshots.
- No mutation API, dashboard editor, source browser writeback, MCP tool, or live parser service is approved for code-aware ingestion v1.

## Explicit Deferrals

- No live watchers or background repository sync.
- No editing, refactoring, patch generation, branch management, or PR generation.
- No source execution, package manager commands, build hooks, test hooks, or repository install steps.
- No full LSP replacement, cross-reference engine, type checker, call graph, or dynamic analysis.
- No broad language parser support beyond Python parsing plus scanner-level TypeScript and JavaScript recognition.
- No live external parser service or new parser dependency until dependency and license review is recorded.
