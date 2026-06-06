# Open-Source RAG Inspiration Report

Source list: `docs/karpathy_gist_github_repositories.xlsx`  
Scope: 154 GitHub repositories from the Karpathy LLM-wiki/RAG thread.  
Purpose: planning input for future implementation work in Triple-Hybrid RAG.

This report keeps only repositories with enough quality signal and transferable value for this codebase. It filters out thin prompt packs, personal experiments, README-only prototypes, narrow Claude/Obsidian plugins, and repos that duplicate stronger candidates.

## Current System Fit

Triple-Hybrid RAG already has:

- PostgreSQL-first lexical, semantic, and SQL graph retrieval.
- Canonical ingestion with receipts, provenance hooks, resumable stages, and evidence links.
- Citation/evidence/trace metadata in retrieval responses.
- Tenant policy, provider safety checks, runtime budgets, and eval gates.
- React/FastAPI dashboard for ingestion, RAG Studio, graph, providers, evals, traces, and feedback.

Future integrations should preserve these constraints:

- Keep Postgres as the baseline store.
- Add advanced features behind flags, eval gates, policy gates, and rollback paths.
- Preserve tenant IDs, source spans, checksums, evidence IDs, citations, and trace IDs.
- Prefer adapter seams and planning surfaces over wholesale external stack adoption.

## Highest-Priority Repositories

### 1. tobi/qmd

URL: https://github.com/tobi/qmd

Brief description: Local Markdown/code search engine with hybrid BM25 + vector retrieval, LLM reranking, CLI, SDK, and MCP support.

Best ideas to borrow:

- Hybrid search route combining lexical, vector, and optional rerank.
- MCP tools such as `query`, `get`, `multi_get`, and `status`.
- Path/context metadata attached to retrieval results.
- AST-aware code chunking for codebase ingestion.

Integration targets:

- Retrieval service.
- MCP/API surface.
- CLI developer workflow.
- Code-aware ingestion.

Caution: Node/Bun/local-model stack is opinionated; treat it as a design reference rather than a dependency.

### 2. Tencent/WeKnora

URL: https://github.com/Tencent/WeKnora

Brief description: Full knowledge-base platform with auto-built wiki mode, typed graph, retrieval, observability, and enterprise ingestion surfaces.

Best ideas to borrow:

- Wiki Mode generated from ingested knowledge.
- Typed graph and hybrid retrieval UX.
- IM/browser/document ingestion patterns.
- Observability-first query tracing.

Integration targets:

- Dashboard RAG Studio.
- Ingestion connectors.
- Graph explorer.
- Retrieval trace/eval panels.

Caution: Large multi-service stack. Borrow architecture and UI patterns, not runtime dependencies.

### 3. basicmachines-co/basic-memory

URL: https://github.com/basicmachines-co/basic-memory

Brief description: Markdown-based local AI memory and second-brain system with MCP tools, schema validation, and CLI/dashboard-oriented workflows.

Best ideas to borrow:

- MCP read/write surface for local memory.
- `schema_infer`, `schema_validate`, and `schema_diff` style tools.
- Local Markdown memory with database-backed query support.
- htop-like CLI/dashboard status view.

Integration targets:

- MCP tools.
- CLI governance commands.
- Provenance validation.
- Dashboard health/status panels.

Caution: AGPL-3.0 and cloud/telemetry posture need legal and policy review before reuse.

### 4. atomicmemory/llm-wiki-compiler

URL: https://github.com/atomicmemory/llm-wiki-compiler

Brief description: Compiler for turning source material into interlinked Markdown with incremental rebuilds, linting, MCP support, and review workflows.

Best ideas to borrow:

- Two-phase raw-to-wiki compile pipeline.
- Incremental hash-based rebuilds.
- Review queue before accepting generated wiki changes.
- Claim-level provenance and lint rules.

Integration targets:

- Canonical ingestion stages.
- Evidence/provenance repository.
- Eval gates for generated knowledge.
- MCP/admin tools.

Caution: Best fit is curated, high-signal corpora; avoid overfitting broad document ingestion to a wiki-only workflow.

### 5. abbacusgroup/Cortex

URL: https://github.com/abbacusgroup/cortex

Brief description: Formal local knowledge graph and MCP system for contradictions, supersession chains, and ontology-backed graph reasoning.

Best ideas to borrow:

- Contradiction and supersession modeling.
- Ontology-backed graph validation.
- Graph-boosted hybrid retrieval.
- Canonical MCP HTTP server pattern.

Integration targets:

- SQL graph schema extensions.
- Candidate fact promotion.
- Retrieval graph boosting.
- Provenance and verification dashboard.

Caution: Heavier ontology/graph footprint than the current Postgres SQL graph. Keep SQL graph baseline intact.

### 6. axoviq-ai/synthadoc

URL: https://github.com/axoviq-ai/synthadoc

Brief description: Raw-to-wiki-to-schema engine with CLI, REST, MCP, audit trail, contradiction/orphan detection, and queued jobs.

Best ideas to borrow:

- Ingest-time synthesis layer.
- Contradiction and orphan detection.
- Audit trail for generated knowledge.
- Hook and queue patterns for background processing.

Integration targets:

- Ingestion workflow stages.
- Graph promotion workflow.
- Eval gates.
- Security/provenance checks.

Caution: AGPL and opinionated local-first design. Use as a planning reference unless licensing is cleared.

### 7. Houseofmvps/codesight

URL: https://github.com/Houseofmvps/codesight

Brief description: Deterministic codebase wiki generator with AST-derived structure, blast-radius analysis, and MCP/tool profiles.

Best ideas to borrow:

- Deterministic codebase wiki generation.
- Symbol-aware index pages such as overview/auth/db/module maps.
- Blast-radius analysis for code changes.
- Tool profiles for Claude, Cursor, Codex-style agents.

Integration targets:

- Code/document ingestion.
- Developer CLI.
- Dashboard codebase view.
- Evaluation fixtures for code RAG.

Caution: Strongest for code and structured notes; less relevant to arbitrary PDFs and mixed corpora.

### 8. Hawksight-AI/semantica

URL: https://github.com/Hawksight-AI/semantica

Brief description: Semantic layer and explainable knowledge graph with provenance, temporal snapshots, SHACL/OWL export, policy checks, and explorer UI.

Best ideas to borrow:

- Provenance-first knowledge graph model.
- Temporal snapshots for graph state.
- Explainable reasoning paths.
- Policy checks around semantic graph actions.

Integration targets:

- Graph schema and graph explorer.
- Provenance UI.
- Security policy explanations.
- Eval and verification surfaces.

Caution: Broad platform. Extract temporal/provenance concepts selectively.

### 9. swarmclawai/swarmvault

URL: https://github.com/swarmclawai/swarmvault

Brief description: Agent/wiki vault with raw, wiki, and schema layers plus context packs, approval bundles, graph viewer, and hybrid search.

Best ideas to borrow:

- `raw/` -> `wiki/` -> `schema` content layers.
- Context packs for task-scoped retrieval.
- Approval bundles before durable writes.
- Integrated graph viewer and hybrid FTS + embedding search.

Integration targets:

- Ingestion review flow.
- Context packing.
- Graph dashboard.
- MCP/CLI workflows.

Caution: Large surface area. Borrow workflow concepts, not the whole product architecture.

### 10. silverbulletmd/silverbullet

URL: https://github.com/silverbulletmd/silverbullet

Brief description: Mature browser-based programmable Markdown workspace and personal knowledge management app.

Best ideas to borrow:

- Live Markdown editor and preview UX.
- Outliner/navigation patterns.
- Object/query model for structured notes.
- Programmable workspace concepts.

Integration targets:

- Dashboard document viewer/editor.
- Query result annotation UX.
- Knowledge-base navigation.

Caution: Use as UI inspiration only. It is a broad PKM platform, not a RAG backend.

### 11. tagspaces/tagspaces

URL: https://github.com/tagspaces/tagspaces

Brief description: Mature offline file/tag manager with sidecar tagging, fuzzy search, desktop/web clients, and extension modules.

Best ideas to borrow:

- Offline file browser UX.
- Sidecar tag metadata.
- Fuzzy search and faceted navigation.
- Cross-platform local document management patterns.

Integration targets:

- Dashboard source browser.
- Collection/tag management.
- Ingestion file organization.

Caution: AGPL/dual-license and heavy desktop stack. Treat as UX reference.

## Secondary Candidates

### ractive/hyalo

URL: https://github.com/ractive/hyalo

Brief description: CLI for searching and maintaining Markdown knowledge bases.

Best ideas to borrow: dry-run mutations, link repair, frontmatter linting, snapshot index.

Integration targets: ingestion linting, CLI, dashboard validation.

Caution: Vault-centric; not a full RAG engine.

### GuiminChen/crate

URL: https://github.com/GuiminChen/crate

Brief description: File-first Python CLI with compile, ask, search, lint, ingest, and Obsidian-friendly workflows.

Best ideas to borrow: incremental raw-to-wiki compile, `compile/ask/search/lint/index` command set, AI PR review pattern.

Integration targets: ingestion CLI, eval workflow, repository hygiene.

Caution: Provider/key matrix and docs style may not fit directly.

### duct-tape-and-markdown/freelance

URL: https://github.com/duct-tape-and-markdown/freelance

Brief description: Workflow engine for AI coding agents with SQLite-backed memory, YAML workflow graphs, and provenance checks.

Best ideas to borrow: stage gates, strict context caps, local hook trust model, provenance-checked memory.

Integration targets: workflow jobs, CLI, provenance, security.

Caution: Local script hooks need sandboxing.

### tashisleepy/knowledge-engine

URL: https://github.com/tashisleepy/knowledge-engine

Brief description: Obsidian Markdown wiki plus Memvid bridge with hashing, drift checks, linting, reports, and dashboard concepts.

Best ideas to borrow: drift checks, health tab, tool inventory, idempotent session/report flows.

Integration targets: dashboard, provenance, ingestion health, CLI reports.

Caution: Opinionated personal-ops framing; validate implementation claims before adoption.

### dkushnikov/obsidian-seed

URL: https://github.com/dkushnikov/obsidian-seed

Brief description: Discovery wizard for creating personalized Obsidian vaults and reader-context schemas.

Best ideas to borrow: onboarding/discovery wizard, generated memory files, age-marked TODO/session logs.

Integration targets: dashboard onboarding, collection setup, provenance workflow.

Caution: Methodology more than production tool.

### dkushnikov/mnemon

URL: https://github.com/dkushnikov/mnemon

Brief description: Raw-to-wiki-to-frontend extraction pipeline using reader context and source preservation.

Best ideas to borrow: archive originals, keep extracted Markdown, connect reader intent to extraction policy.

Integration targets: ingestion, source preservation, retrieval metadata.

Caution: Tightly coupled to Claude Code and qmd.

### qiuyanxin/sp-context

URL: https://github.com/qiuyanxin/sp-context

Brief description: Team context CLI with doctor, push, search, get, governance checks, and hook integration.

Best ideas to borrow: `doctor`, `schema`, `gc`, progressive loading, BM25/CJK search.

Integration targets: CLI governance and retrieval diagnostics.

Caution: No embeddings or graph layer.

### MauricioPerera/llm-wiki-kit

URL: https://github.com/MauricioPerera/llm-wiki-kit

Brief description: Git-native Obsidian-compatible LLM wiki kit with ingest, query, hierarchical indexes, and explicit supersession.

Best ideas to borrow: git-native substrate, hierarchical indexes, three-layer retrieval, supersession records.

Integration targets: ingestion, retrieval, provenance, eval, CLI.

Caution: Early prerelease; no mature UI/MCP yet.

### kytmanov/obsidian-llm-wiki-local

URL: https://github.com/kytmanov/obsidian-llm-wiki-local

Brief description: Offline/local Ollama LLM Wiki for Obsidian with conservative compile/review/approve loops.

Best ideas to borrow: rejection feedback, selective recompile, manual-edit protection, source traceability.

Integration targets: ingestion review, provenance, eval, security.

Caution: Intentionally capped for smaller vaults; no vector DB focus.

### roomi-fields/rtfm

URL: https://github.com/roomi-fields/rtfm

Brief description: Local-first docs/context retrieval tool with metadata-first retrieval and progressive disclosure.

Best ideas to borrow: progressive disclosure, Obsidian vault mode, file version history, metadata-first routing.

Integration targets: retrieval, ingestion, MCP, CLI.

Caution: Best when file/paragraph selection is the bottleneck.

### AgriciDaniel/claude-obsidian

URL: https://github.com/AgriciDaniel/claude-obsidian

Brief description: Claude Code plugin for raw/wiki/schema Obsidian workflows, hot cache, linting, autoresearch, and canvas generation.

Best ideas to borrow: hot cache, vault linting, autoresearch workflow, canvas visualization.

Integration targets: dashboard workflow, CLI, provenance, MCP.

Caution: Claude Code and Obsidian shaped.

### EtienneChollet/ontomics

URL: https://github.com/EtienneChollet/ontomics

Brief description: Code ontology builder using tree-sitter, TF-IDF, embeddings, and MCP tools.

Best ideas to borrow: concept/naming/behavior clustering, local cached index, domain-pack export.

Integration targets: code graph, ontology, retrieval, CLI.

Caution: Code-vocabulary oriented, not document-RAG oriented.

## Recommended Feature Backlog

### A. MCP Surface

Add an MCP-compatible tool layer around existing canonical services.

Potential tools:

- `thr_query`
- `thr_get_chunk`
- `thr_multi_get`
- `thr_graph_neighbors`
- `thr_schema_validate`
- `thr_provenance_check`
- `thr_eval_gate_status`
- `thr_ingestion_status`

Inspired by: `qmd`, `basic-memory`, `Cortex`, `codesight`, `swarmvault`.

### B. Ingestion Review Queue

Add a review queue for generated candidate facts, claims, relations, and wiki summaries before durable graph promotion.

Core states:

- `draft`
- `pending_review`
- `approved`
- `rejected`
- `superseded`

Inspired by: `llm-wiki-compiler`, `synthadoc`, `obsidian-llm-wiki-local`, `swarmvault`.

### C. Claim-Level Provenance

Extend evidence links and candidate facts with claim-level metadata.

Fields to consider:

- `claim_id`
- `source_document_id`
- `source_span_id`
- `source_checksum`
- `compiler_model`
- `extraction_strategy`
- `confidence`
- `review_status`
- `supersedes_claim_id`
- `contradicts_claim_id`

Inspired by: `Cortex`, `semantica`, `synthadoc`, `llm-wiki-compiler`.

### D. Deterministic Wiki/Index Export

Generate stable Markdown/JSON exports from existing Postgres state.

Possible exports:

- Document summaries.
- Entity pages.
- Relation pages.
- Collection index.
- Trace/eval reports.
- Graph neighborhood snapshots.

Inspired by: `codesight`, `llm-wiki-compiler`, `swarmvault`, `WeKnora`.

### E. Dashboard UX Upgrade

Improve the dashboard with planning and review surfaces.

Potential screens:

- Ingestion approval queue.
- Claim/relation review panel.
- Source browser with tags and collections.
- Graph temporal/supersession view.
- Citation/evidence inspector.
- Markdown preview/editor for generated wiki pages.

Inspired by: `WeKnora`, `silverbullet`, `tagspaces`, `semantica`, `swarmvault`.

### F. Code-Aware Ingestion Mode

Add optional codebase ingestion with AST-aware chunking and symbol graph extraction.

Potential outputs:

- Symbol nodes.
- File/module nodes.
- Dependency edges.
- Blast-radius reports.
- Codebase wiki pages.

Inspired by: `qmd`, `codesight`, `ontomics`.

### G. Governance CLI

Add CLI commands for validation and debugging.

Potential commands:

- `thr doctor`
- `thr lint`
- `thr graph-check`
- `thr provenance-check`
- `thr eval-gates`
- `thr export-wiki`
- `thr stale-claims`

Inspired by: `hyalo`, `crate`, `sp-context`, `basic-memory`, `freelance`.

### H. Contradiction And Supersession Chains

Add first-class contradiction/supersession records for candidate facts and graph relations.

Use cases:

- Detect conflicting extracted claims.
- Mark newer documents as superseding old claims.
- Show conflict status in RAG Studio.
- Prevent low-confidence facts from entering graph retrieval.

Inspired by: `Cortex`, `synthadoc`, `semantica`, `WeKnora`.

## Repositories Filtered Out

Most repositories in the spreadsheet were intentionally not included as implementation candidates.

Common reasons:

- Thin prompt or skill packs with little reusable implementation.
- Personal Obsidian/vault experiments.
- README-first prototypes with sparse code/tests.
- Narrow Claude Code or Obsidian plugin assumptions.
- Off-target apps such as trading terminals, journals, or generic note apps.
- Duplicate concepts already represented by stronger repositories above.
- License/provenance ambiguity.

Examples filtered out for these reasons include many small `llm-wiki` variants, community demos, personal wiki templates, notebook-memory experiments, and narrow platform-specific tools.

## Planning Notes

Recommended implementation order:

1. Add MCP tool surface for existing retrieval, graph, provenance, and eval services.
2. Add ingestion review queue for generated claims/facts/relations.
3. Extend provenance with claim-level status, supersession, and contradiction metadata.
4. Add deterministic wiki/index export from Postgres state.
5. Upgrade dashboard with review, evidence, source browser, and graph-temporal views.
6. Add optional code-aware ingestion behind a disabled-by-default capability gate.
7. Add governance CLI commands and eval fixtures.

Every item should be feature-flagged where it affects behavior, wired through eval gates when it changes retrieval quality, and documented with a rollback path.
