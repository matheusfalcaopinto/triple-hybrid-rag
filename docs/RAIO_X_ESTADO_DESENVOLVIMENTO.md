# Raio-X do Estado de Desenvolvimento — Triple-Hybrid RAG

> Gerado em **2026-09-11** a partir de evidências locais: git, sessões Codex (`~/.codex/sessions`),
> estado dos agentes (`~/.codex`), planos e notepads (`.omo/`, `.omx/`, `.sisyphus/`), docs de estado
> (`docs/FEATURE_*`, `docs/IMPLEMENTATION_VALIDATION_2026-09-08.md`) e inspeção do código fonte.
> Este documento é diagnóstico (read-only): não promove status, não edita ledgers e não declara features concluídas.
> Versão visual: [docs/progress-diagram.html](progress-diagram.html) (diagrama de progresso autossuficiente, offline).

---

## 1. Resumo executivo

- **Projeto**: Triple-Hybrid RAG v1.0.0 (Beta) — RAG lexical + semântico + grafo, multimodal, com dashboard web, memória, analytics, agentes/workflows e camada de governança. Python ≥3.12, layout `src/`, hatchling, `uv`.
- **Último commit**: `42311ba` (2026-06-12) — `feat(frontend): integrate explainability components into RAG Studio + unit tests`. Branch local `main` (= `feat/task`), **3 commits à frente de `origin/main`** (que está em `14a19e3`).
- **Estado real do código**: uma rodada gigante de conclusão foi executada em **2026-09-07/08** e **NÃO foi commitada**: 8.709 entradas no `git status` (225 untracked + 430 modificados + 8.054 deletados), com **+84.444 inserções** em arquivos tracked e ~139 mil linhas em arquivos novos. O código em disco é muito mais avançado que o git.
- **⚠️ Índice git sujo**: **8.053 deleções já estão staged** no índice (1.674.622 linhas removidas — `venv/`, `__pycache__/*.pyc` e logs; um `git add -A` prévio). Qualquer commit descuidado grava essa mega-deleção junto.
- **Interrupção (créditos)**: a última sessão Codex (2026-09-08, 07:02→07:46 locais) estava construindo o inventário de contratos de aceite (`.sisyphus/evidence/acceptance-contract-inventory-20260908/build_report.py`) quando parou, depois de confirmar um **bug real nos gates** (`required_metrics=[]` libera capability sem métricas). O `task_complete` final veio sem mensagem (sessão encerrada).
- **Validação registrada**: suíte local verde no snapshot final de 08/09 (`all-safe` 3309 passed; `dashboard` 385 passed; security 64 passed; ruff/mypy limpos; frontend lint/test/build OK; 83 e2e; wheel v13 instalável fora do checkout; provas browser Ops/Vault/MCP/TLS/rate v9, Analytics v11/v12, Admin-config v12, budget real com Ollama local).
- **Pendência central**: dos **166 recursos** do escopo (IDs 74 e 130 excluídos), **todos os 166 estão com `validation_state: pending`** — implementados e com interfaces estritamente verificadas, mas sem aceite feature-a-feature (evidência vinculada por tenant/capability/config/modelo/corpus/schema/code).
- **Dois planos têm tarefas abertas**: o plano de junho (RAG Studio Explainability — tasks 15, 17–23 e F1–F4) e o plano de setembro (conclusão dos 166 IDs — fase de aceite).

---

## 2. Como o trabalho foi feito (linha do tempo das iterações)

### Fase 0 — Fundação (jan 2026)
- `b97c18d` (2026-01-16) "Initial commit: Triple Hybrid RAG implementation". Base RAG (lexical/semântico/grafo), PuppyGraph.
- Jan 2026: TUI Rich, fix Cypher, reasoning_effort, dashboard HTTPS, Jina AI (embeddings+reranking), E2E com imagens reais, fix tenacity no OCR, redesign de configuração. ⚠️ `b1fc32c` (2026-01-18) **commitou o `venv/` inteiro (7.268 arquivos)** — origem da mega-deleção atual.

### Fase 1 — Evolução incremental (mai–jun 2026, commitada)
- Mai: GraphViewer com presets/`useGraphConfig` (ec74996…612fb62).
- Junho: auditoria (`029c271` — 9 tarefas de api-contract-fix; snapshot `04db50c` — 486 arquivos, +162k/−2k), plano `massive-remediation` (34e0ab8 — 18 issues em 5 waves; `07b8474` fix DB pool/tenant PATCH), auth completa com TDD (35212d2…faae77c: bcrypt+PyJWT, users/tenants/memberships/sessions), provider profiles por kind (f3f5375…7ed61ae).

### Fase 2 — RAG Studio Explainability (11–12 jun 2026, parcialmente commitada, **parou por saldo**)
- Plano: `.omo/plans/rag-studio-explainability-rebuild.md` (24 tasks + F1–F4, 4 waves).
- Commits: `745754d` (Wave 0 — ledger #123 corrigido p/ PARTIAL, tipos, fallback SSE→`/v1/query`, formatScore, RedactedText), `92c548b` (Wave 1 — componentes), `42311ba` (Wave 2 — integração + testes de unidade).
- **Interrupção**: tasks 15 e 17 retornaram `Insufficient Balance` (créditos) durante delegação → marcadas `[~]` junto com 18–23 e F1–F4. Registrado em `.omo/notepads/rag-studio-explainability-rebuild/issues.md`. Task 16 foi verificada completa.

### Fase 3 — Rodada de conclusão dos 166 recursos (07–08 set 2026, **NÃO commitada**, parou por créditos)
- Sessões Codex Desktop paralelas (~50 rollouts em `~/.codex/sessions/2026/09/07-08/`), dirigidas por um plano único: **"Plano de correção e conclusão do Triple-Hybrid RAG"** (enviado como prompt "PLEASE IMPLEMENT THIS PLAN").
- O plano definiu 10 frentes (governança, durabilidade/acesso, ingestão, recuperação, grafo, modelos/providers, memória/exportação, web, agentes/workflows, analytics, dashboard/MCP, operação/homologação) com **sequência: contratos → migrações → ingestão/recuperação/modelos → recursos avançados → frontend acompanhando**.
- Resultado visível: 21 subpacotes novos/expandidos em `src/triple_hybrid_rag/` (agents, api, chat, evaluation, memory, testing…), migrações `V001`–`V013`, CLI de 2 comandos → ~60 subcomandos, backend do dashboard de ~5k → ~15,5k linhas, matriz de 166 features com 502 bindings de interface, doc de rastreio `docs/FEATURE_COMPLETION_TRACKING.md`.
- Documento-síntese da rodada: `docs/IMPLEMENTATION_VALIDATION_2026-09-08.md` (honesto: prova superfícies e fluxos, **não** declara os 166 aceitos).

### Fase 4 — Rodada de verificação/resume (11 set 2026, EM ANDAMENTO no snapshot)
- Sessões Codex paralelas (root + verificadores) retomaram a rodada de setembro com fases A/B/C de verificação. Documento-síntese: `docs/IMPLEMENTATION_VALIDATION_2026-09-11.md` (verdict: **PARTIAL**).
- Checkpoint `156c6251…` (superseded): all-safe **3404 passed**, dashboard **414 passed**, mypy 317 arquivos, ruff/format limpos, wheel 2,07 MB fora do checkout, PG live 5 passed, loop nativo restart, tenant-B denial.
- Correções de hoje: fingerprint `code_revision()` (ancestors venv/node_modules/.git/certs), IPC ack, aliases de capability, prova Temporal real (12 passos + kill -9), seleção de tenant durável em browser (logout revocation red→green), AuthContext (8 testes) e TenantContext (7 testes).
- Bloqueio atual: matriz **stale** na tentativa de NEWFREEZE `b4641039…`; backend pré-freeze com **10 falhas em test_session_state.py**. Evidências em `.sisyphus/evidence/verification-resume-20260911/`.
- As sessões de hoje incluem também projetos alheios (ex.: HorseCare em `~/.codex/sessions/2026/09/11/rollout-2026-09-11T15-58-36-*.jsonl`).

---

## 3. Ponto exato da interrupção (última sessão de codificação)

Sessão Codex: `~/.codex/sessions/2026/09/08/rollout-2026-09-08T07-02-55-01a08078-*.jsonl` (10:02–10:46 UTC = 07:02–07:46 de São Paulo).

O que a sessão fazia (em ordem):
1. Inspecionou `feature_acceptance.py`, `capabilities.py`, `harness.py`, matriz de implementação.
2. Varreu TODO/NotImplementedError/`scaffold` no código.
3. Gerou `registry-snapshot.json` (114 KB) com estado do registry.
4. Reproduziu e confirmou **2 defeitos reais** no resolvedor público de gates:
   - `required_metrics=[]` + `pass: true` → capability habilitada **sem nenhuma métrica** (`reproduce_empty_gate_metrics.json`);
   - nomes canônicos (`ndcg/mrr/recall`) sem valores → corretamente rejeitado (`eval_gate_required_metrics_invalid`).
5. Estava escrevendo `build_report.py` — o relatório final do inventário de contratos de aceite — quando a sessão terminou (`task_complete` sem mensagem final).

Trabalho paralelo que terminou instantes antes (via `.omx/logs/turns-2026-09-08.jsonl`):
- `feature_acceptance_import.py` implementado e com 4 issues de revisão corrigidas;
- pacotes de aceite **ID161** (strategy acceptance) e **ID165** (IPC) preparados; ID165 com "validation-only import passed" para o hash congelado;
- runner `tool-admin-config-v12` finalizado (prova admin/wizard).

**Nada disso foi commitado.**

---

## 4. Estado do código fonte (inventário)

### Dimensões
| Item | Contagem |
| --- | ---: |
| Arquivos `.py` em `src/` | 254 |
| Subpacotes em `src/triple_hybrid_rag/` | 21 (agents, analytics, api, auth, chat, compat, core, evaluation, export, governance, graph, infrastructure, ingestion, integration, mcp, memory, pipeline, resources, retrieval, testing, web) |
| Módulos top-level | 48 |
| Arquivos de teste em `tests/` | 323 (303 no topo + `contracts/` 13, `mcp/` 3, `integration/` 2, `parity/`, `security/`, `cassettes/`, `fixtures/`) |
| Testes em `dashboard/backend/tests/` | 36 (incl. 2 live) |
| Testes `*_live.py` | 27 em `tests/` + 2 em backend |
| Specs e2e Playwright (`dashboard/frontend/e2e`) | 28 |
| Scripts em `scripts/` | 24 |
| `dashboard/backend/main.py` | 15.559 linhas |
| `capabilities.py` | 7.103 linhas |
| `config.py` | 2.455 linhas |
| Migrações `database/migrations/` | V001–V013 |

### Novos módulos da rodada de setembro (não existiam em HEAD)
- `src/triple_hybrid_rag/agents/` — adversarial_runtime, bias_calibration, budgeted_provider, dag_workflow, execution_binding, human_review, orchestration_runtime, session_budget, workforce_runtime.
- `src/triple_hybrid_rag/api/` — routers públicos (adversarial, graph operations, governance, memory, orchestration, web monitoring, workforce…).
- `src/triple_hybrid_rag/chat/` — serviço de chat agentico.
- `src/triple_hybrid_rag/evaluation/` — feature_acceptance, feature_acceptance_import, gate_binding, runtime_runner.
- `src/triple_hybrid_rag/memory/` — base, types, graphiti_factory.
- `src/triple_hybrid_rag/testing/` — cassettes, parity.
- Top-level novos: `agent_skill.py`, `cli_dag.py`, `cli_evaluation.py`, `cli_feedback.py`, `cli_graph.py`, `cli_ingestion.py`, `cli_operations.py`, `cli_quality.py`, `cli_vault.py`, `cli_workflows.py`, `dashboard_server.py`, `feedback.py`, `mcp_server.py`, `migrations.py`, `session_backends.py`, `temporal_worker.py`, `workflow_controls.py`, `core/embedding_validation.py`, `core/provider_readiness.py`, `graph/fact_promotion_db.py`, `web/safe_http.py`, `analytics/repository.py`.
- Dashboard backend: `adversarial_runtime.py`, `budget_runtime.py`, `chat_runtime.py`, `docker_runtime_api.py`, `dual_platform_runtime.py`, `fact_review_runtime.py`, `graph_operations_runtime.py`, `graph_runtime.py`, `operational_status.py`, `orchestration_runtime.py`, `provider_runtime.py`, `workflow_controls_runtime.py`, `workforce_multimodal.py`, `workforce_runtime.py`, `workforce_visual_provider.py`.
- Frontend: `AdversarialPanel.tsx`, `AutonomousLoopPanel.tsx`, `FeedbackControls.tsx`, `MemoryPage.tsx`, `OperationsGovernancePage.tsx`, `WorkforcePanel.tsx` (+ `App.test.tsx`, `AgentTenantScopedPanels.test.tsx`, `useApi.test.ts`) e 11 specs e2e novos (advanced-ingestion(-real), agent-flows-real, analytics-real, graph-operations-real, interface-audit, operations-governance(-real), providers-structured-real, real-auth-flow, table-aware-ingestion).
- Componentes de junho do plano Explainability presentes na working tree: `EvidenceCard`, `CitationPanel`, `GraphPathSummary`, `TraceDetailPanel`, `RedactedText` + `utils/formatScore.ts`, `utils/redact.ts` (com testes).

### CLI real (muito além do que o AGENTS.md descreve)
- Entry points (`pyproject.toml`): **`thr`**, **`thr-dashboard`**, **`thr-mcp`**.
- **52 comandos de topo** registrados (verificado executando o parser): admin-bootstrap, agent-report, budget-report, code-ingest/ingest-code, dag (validate/submit/execute/status), db-migrate, doctor, eval, eval-gates, export (wiki/vault/answer), export-wiki, feed-ingest, feedback (submit), 19× graph-* (queue-status, provider-status, extract, fact-promote, ontology-suggest, claim-dispute, contradictions, credibility-score, importance-score, temporal-decay, validate-granger, cascade-reevaluate, event-append, event-replay, evidence-localize, provenance-url-health, vote-tally, investigation-enqueue/next/status, graph-check), ingest, investigate, investigate-next, lint, loop (status/start), model (status/swap), operations (e2e/tenant/redact/observability/trace/rate/request-id/config/toml/openapi), provenance-check, quality (cassette/parity), retrieve, rollback, skill, stale-claims, vault-governance, vault-lint, workers (start/status), workflows (status/jobs/job-status/submit/cancel/retry).
- **Todos os comandos de governança citados no AGENTS.md existem de verdade** (doctor, eval-gates, lint, graph-check, provenance-check, stale-claims, export-wiki, db-migrate, rollback) — a nota do AGENTS.md de que o CLI "só define ingest e retrieve" está obsoleta. O mesmo vale para o claim do AGENTS.md sobre `addopts` (não existe `addopts` no pyproject; `tests/test_feature_flags.py` existe e roda normalmente).
- Extras (`optional-dependencies`): ml, ocr, agents, memory, observability, graph, web, analytics, supabase, mcp, structured, full.

### Migrações nativas versionadas
`V001__baseline` · `V002__provenance_and_durable_state` · `V003__tenant_isolation` (RLS) · `V004__tenant_references_and_corpus_revisions` · `V005__occurrence_retrieval` · `V006__code_and_citation_contracts` · `V007__authentication_session_lookup` · `V008__audit_and_workflow_idempotency` · `V009__workflow_leases_and_analytics` · `V010__langgraph_checkpoints` · `V011__identity_administration_role` · `V012__retrieval_source_metadata` · `V013__rate_limit_buckets`.

---

## 5. Testes e gates

### Grupos de teste (`scripts/run_test_group.py`)
| Grupo | Seleção |
| --- | --- |
| `unit` | exclui contract/integration/e2e/security/slow/live/docker/gpu/browser |
| `contract` | marker `contract` |
| `integration` | marker `integration` |
| `dashboard` | contract ∪ integration em `dashboard/backend/tests` |
| `all-safe` / `ci` | exclui security/slow/live/docker/gpu/browser |

Markers registrados: `contract`, `integration`, `security`, `e2e`, `slow`, `requires_api_key`, `requires_docker`, `requires_gpu`, `requires_browser`, `test_recompute_after_event`. (`tests/conftest.py` adiciona marcadores por caminho/nome e registra `--record-mode`/`--block-network`.)

### Gates e avaliação (implementados em setembro)
- `evaluation/feature_acceptance.py` — contrato de manifest `feature-acceptance-manifest/v1` (valid input, invalid input, tenant A/B, flag-off, dependency-unavailable, durable restart, métricas obrigatórias); validação local sem tocar DB.
- `evaluation/feature_acceptance_import.py` — importação validada + persistência explícita (caminho de produção, revisado 2x na última sessão).
- `evaluation/gate_binding.py` — binding de gate por tenant/config/modelo/corpus/schema/code revision; invalida gates após mudança de fingerprint.
- `evaluation/runtime_runner.py` + `harness.py` — executa o runtime candidato com flags/config reais (smoke suite local-only; não constrói providers de produção).
- Budgets de runtime: `src/triple_hybrid_rag/policy.py` (`RuntimeBudget`, `RuntimeBudgetEnforcer`) + `agents/budget_enforcer.py`, `agents/session_budget.py`, `agents/budgeted_provider.py` (não existe `runtime_budgets.py`; o teste `tests/test_runtime_budgets.py` cobre os budgets via `policy.py`).
- `governance/` — doctor, lint, graph-check, provenance-check, eval-gates, stale-claims, export-wiki (com `read_only_db` e preflight read-only).
- `scripts/validate_feature_ledger.py` e `resources/feature_ledger.json` — validação determinística do ledger.

### Resultados registrados no snapshot final de 08/09 (`.sisyphus/evidence/completion-final-20260908/summary.log`)
| Verificação | Resultado |
| --- | --- |
| `all-safe` (block-network) | **3309 passed**, 30 skipped, 330 deselected (133s) |
| `dashboard` (block-network) | **385 passed**, 16 skipped |
| `pytest -m security --block-network` | **64 passed** |
| ruff check (src + dashboard/backend) | passou |
| ruff format --check | 311 arquivos formatados |
| mypy (src + dashboard/backend) | Success: no issues (311 arquivos) |
| OpenAPI v1 export/check | passou (projeção 251 KB) |
| Frontend `npm run lint -- --max-warnings=0` | passou |
| Frontend vitest | 11 arquivos, **126 testes** |
| Frontend `npm run build` | passou (1128 módulos) |
| Playwright e2e não-live | **83 passed**, 1 skipped |
| Wheel v13 fora do checkout | build + install + import + UI 200 + entrypoints OK (`thr`, `thr-dashboard`, `thr-mcp`) |

> Snapshot intermediário (`completion-current-20260908/validation-summary.json`) registrava ~30 falhas (claim_chain_api, dual_platform, governance, gpu_telemetry) que foram corrigidas até o snapshot final — evidência da iteração de correção da rodada.

### Verificação executada hoje (2026-09-11) na working tree
| Verificação | Resultado |
| --- | --- |
| mypy `src` | **Success: no issues found in 254 source files** |
| ruff check (src, dashboard/backend, scripts, tests, excl. fixture `broken.py`) | **1 erro**: `dashboard/backend/tests/test_api_contracts.py:1483` — definição não usada/redefinição de teste |
| `all-safe` com `--block-network` | **3372 passed, 4 failed, 30 skipped, 334 deselected** (289s). As 4 falhas são testes que abrem conexão com DB local e são barrados pelo `--block-network` (`DNS resolution attempted`): `test_canonical_ingestion_durability.py` ×2, `test_session_budget.py` ×1, `test_table_aware_canonical_ingestion.py` ×1 — i.e., conflito teste-DB vs bloqueio de rede, não regressão de código |
| Frontend `dist/` | build de 2026-09-08 06:59, posterior a todo o código-fonte TSX — build atualizado |

> Comparação: no snapshot de 08/09 o `all-safe` tinha 3309 passed; hoje tem 3372 (+63 testes) — a suíte cresceu depois do snapshot final.

### Provas browser/API com backend+frontend+PostgreSQL reais (sintéticos, isolados, porta 55439/8019/5183)
- **Ops/Vault/MCP/TLS/rate v9**: login 200, página Operations & Governance, MCP `read_only:true` (11 tools, 0 mutáveis), rate-limit durável por tenant/subject/session/endpoint/ip, vault snapshot com frontmatter válido, materialização confirmada, tenant B isolado.
- **Analytics v11 + v12 read-existing**: copula válido persiste `completed`; entradas inválidas (copula sem paired samples, causal com `nodes:[]`) retornam 422 e persistem `failed`; tenant B recebe 404; leitura nativa no PG confirma 3 rows tenant A / 0 tenant B.
- **Admin-config/wizard v12**: admin 200, tenant sintético criado, wizard estrangeiro 403 antes de writes, member 403 `admin_role_required`, `/v1/admin/models` + save/readback LLM OK, wizard deploy `applied` sem mutar env nem iniciar serviços, audit tenant-scoped, reset direcionado. Limite conhecido: rotas admin/wizard ainda expõem `openai_model`/`local_vrag_llm_model`/`rag_embed_model` (persistência rejeita).
- **Budget real**: `rootbasebudget-real.json` — chat HTTP real via Ollama local (`gemma3:270m-it-qat` em 127.0.0.1:11435) + PostgreSQL 55439: budget bloqueou antes do efeito, 24 tokens, tenant diferente → `session_not_found`, custo 0.0.
- **Workforce/checkpointing**: retomada pós-restart observada (job `v8-workforce-mtsghoac`, reopen/resume `completed`, results_success), 114+2 testes de checkpoint LangGraph passando.
- **Jina live opt-in**: embedding (2 strings) + rerank sintéticos contra `api.jina.ai` passaram.

---

## 6. Estado do catálogo de features (166 IDs)

### Ledger (`docs/FEATURE_LEDGER.md`, versão 2)
168 registros; **excluídos: 74 (simulação social) e 130 (migração D3)**. Rótulos legados: `DONE` 66 · `PARTIAL` 37 · `GATED` 18 · `SCAFFOLD` 12 · `ABSENT` 35. ID 123 (`dashboard_rag_studio`) corrigido para `PARTIAL` na Wave 0 de junho.

### Matriz de implementação (`docs/FEATURE_IMPLEMENTATION_MATRIX.md` + `resources/feature_implementation_matrix.json`, gerada 2026-09-08T10:37Z)
| Dimensão | Valor |
| --- | ---: |
| Registros (não excluídos) | 166 |
| **Validation pending** | **166** |
| Validation strict-passed | 0 |
| Source estrito verificado | 166 |
| Testes estritos verificados | 163 |
| Interfaces declaradas estritamente verificadas | 166/166 (0 lacunas) |
| Exigem prova de durable restart | 64 |
| Com dependências runtime | 43 |
| Com flags runtime | 16 |
| Com requisito de métricas | 2 (IDs 135/136) |

> Bindings estáticos (502) provam superfície pública, **não** comportamento. O aceite exige evidência por capability: tenant, config, modelo, corpus, schema revision, code revision, casos válidos/inválidos, tenant A/B, flag off, dependência indisponível e restart/persistência.

### Sequência aprovada (a ordem que o Codex estava usando — `docs/FEATURE_COMPLETION_TRACKING.md`)
1. Estabilizar contratos compartilhados, migrações, fronteiras de tenant, proveniência e persistência de eval-gates. ✅ (feito)
2. Roteirizar ingestão/recuperação/providers pelos serviços canônicos preservando contratos públicos. ✅ (feito)
3. Completar grafo avançado, agentes, analytics, memória, web, dashboard e MCP atrás de flags/políticas. ✅ (feito)
4. Rodar testes específicos, invalid-input, dependency-missing, tenant A/B, restart, eval-gates. ✅ em grande parte (broad suites verdes; aceite feature-a-feature pendente)
5. **Promover somente com evidência explícita vinculada.** ⏳ **EM ANDAMENTO quando parou.**

---

## 7. Tarefas pendentes (o que faltava quando os créditos acabaram)

### A. Rodada de setembro — aceite e fechamento (onde parou)
1. **Corrigir o bug de gate confirmado**: `required_metrics=[]` habilita capability sem métricas (reprodução em `.sisyphus/evidence/acceptance-contract-inventory-20260908/reproduce_empty_gate_metrics.json`). Gatefix exige novo fingerprint/wheel (`IMPLEMENTATION_VALIDATION` avisa).
2. **Terminar o inventário de contratos de aceite** (`build_report.py` inacabado) — distinguir bug de gate dos contratos de avaliação pendentes.
3. **Importar/vincular as provas reais por capability** via `feature_acceptance` (`thr eval --acceptance-manifest` + import), sem promoção automática. Prioridades sem credencial externa (matriz): provider structured output, operations governance, vault, Docker, MCP, TLS, rate limits, dual-platform (browser+PG reais); restart/persistência para as 64 features duráveis; bindings reais de eval-gate (não texto estático).
4. **Concluir gate import/publish/readback para IDs 161 e 165** (pacotes preparados; só citar como aceito após publish+readback próprios).
5. **Reexecutar broad/static** após qualquer mudança posterior ao fingerprint final (`code_revision=6905bdb…`/`542f5aa…` são hashes de working tree, não commits).
6. **Commits**: nada da rodada está versionado (ver seção 9).
7. Provider live pendentes: sem credencial/serviço → validação permanece pendente (só Jina tem prova live).

### B. Plano de junho — RAG Studio Explainability (`.omo/plans/rag-studio-explainability-rebuild.md`)
Feito: Tasks 0–14 e 16 (waves 0–2, commitadas). Pendentes: **15** (aplicar RedactedText em todos os campos), **17** (edge cases: AbortController, citações órfãs, cap 50 evidências, depth 5 grafo, SSE race, grafo desabilitado, troca de tenant), **18–20** (Playwright E2E evidence+citation, graph+trace, score-consistency), **21** (lint/typecheck/build), **22** (docs/ledgers de volta a DONE), **23** (regressão QueryInterface/ClaimEvidencePage/SSE) e **F1–F4** (auditoria final). Nota: o build do frontend estava com erros de tipo pré-existentes (types/index.ts — `UserPublic`, `TenantSummary`, D3GraphViewer etc.).

### C. Itens de saúde do repositório (recomendados)
- `venv/` está **trackeado no git** (milhares de arquivos; apagado em disco → `D` em massa). Remover do tracking e commitar as deleções junto com o `.gitignore` já atualizado.
- `__pycache__/*.pyc` trackeados (deletados em disco). Mesmo tratamento.
- `docker-compose.yml` tem bind mounts absolutos `/mnt/raid0/triple-hybrid-rag/...` (não subir Compose em máquina nova).
- `dashboard/backend/main.py` com 15,5k linhas — candidato a fatiamento futuro.
- `AGENTS.md`/`README.md`/`docs/api-reference.md`/`SKILL.md` modificados na rodada (descrevem o estado novo; commitá-los junto).

---

## 8. Riscos e pontos de atenção

1. **Índice git sujo (CRÍTICO)**: 8.053 deleções staged. Qualquer `git commit` sem `git reset` grava 1.674.622 linhas deletadas (venv+pyc+logs) junto com o trabalho. **Primeiro passo seguro: `git reset` (mixed) antes de qualquer commit.**
2. **Trabalho não versionado**: 8.709 entradas no working tree (225 novas + 430 modificadas). Qualquer incidente de disco perde a rodada inteira de setembro.
3. **Fingerprints órfãos**: `code_revision=6905bdb…` (matriz) e `542f5aa…` (wheel v13) não correspondem a nenhum commit git (verificado com `git cat-file` — inexistentes) — aceites vinculados a esses hashes exigem re-execução após o commit.
4. **3 commits locais não publicados** (`745754d`, `92c548b`, `42311ba`) vs `origin/main`; `origin/HEAD` aponta para `vector-rag` (raiz divergente).
5. **Bug de gate `required_metrics=[]`** confirmado e não corrigido — afeta a credibilidade de qualquer promoção por gate até o fix.
6. **Aceite pendente em 166/166** — nenhuma feature pode ser declarada "concluída" sem o fluxo de evidência vinculada.
7. **Providers opcionais sem prova live** (SDK ausente ≠ serviço real): permanecerão pending até credencial/serviço.
8. `venv/` (7.268 arquivos) está commitado no histórico desde `b1fc32c` — removê-lo do tracking é correto, mas infla o commit de limpeza.
9. Testes live/env-gated dependem de PostgreSQL sintético 55439 (`thr_completion`) e Ollama 11435 que podem não existir em outra máquina — provas são snapshot-locais.

---

## 9. Estado do git em números

| Métrica | Valor |
| --- | ---: |
| HEAD | `42311ba` (2026-06-12) |
| Total de commits | 47 (2026-01-16 → 2026-06-12) |
| Remote | `https://github.com/matheusfalcaopinto/triple-hybrid-rag.git` |
| Branches locais | main (= feat/task), master, jina-migration, cleanup, audit-snapshot-2026-06-06, massive-remediation-plan, vector-rag |
| `origin/HEAD` | `origin/vector-rag` — branch default no GitHub é `vector-rag` (raiz divergente: 11 commits do projeto anterior "Voice Agent v5 Pipecat", 47/11) |
| Commits locais à frente de origin/main | 3 (`745754d`, `92c548b`, `42311ba` — nunca pushados) |
| Entradas em `git status --porcelain` | **8.709** = 225 `??` + 430 `M` + 8.054 `D` (medição antes de criar este relatório, que soma +1 untracked) |
| ⚠️ Deleções staged no índice | **8.053 arquivos, 1.674.622 linhas** (venv + pyc + logs) — índice sujo |
| ‑ untracked (225 entradas) | 43 em `src/` (pacotes novos `api/`, `chat/`, `resources/`, `testing/` + 9 `cli_*.py`, `mcp_server.py`, `agent_skill.py`, `dashboard_server.py`, `migrations.py`, `session_backends.py`, `temporal_worker.py`, `workflow_controls.py`, `feedback.py`…) · 88 em `tests/` · 31 `dashboard/backend/` · 21 `dashboard/frontend/` · 13 `database/migrations/` (V001–V013) · 5 `docs/` (FEATURE_ACCEPTANCE/COMPLETION_TRACKING/IMPLEMENTATION_MATRIX/IMPLEMENTATION_VALIDATION/LOCAL_VALIDATION) · 3 `storage/` · estado de agentes |
| ‑ tracked modificados (430 M) | `src/` 147 · `tests/` 169 · `dashboard/` 75 · `scripts/` 22 · `docs/` 8 · raiz (`.gitignore`, `AGENTS.md`, `README.md`, `pyproject.toml`, `uv.lock`, `schema.sql`, `docker-compose.yml`, `SKILL.md`) |
| ‑ deletados reais (fora venv/pyc/logs) | 1 arquivo-fonte: `src/triple_hybrid_rag/memory.py` (migrado para o pacote `memory/`); 533 `__pycache__/*.pyc` e 248 logs `.playwright-mcp/` trackeados |
| Linhas em arquivos novos (untracked, sem estado de agentes) | ~138.751 em 238 arquivos |
| `dist/` | vazio (só `.gitignore`); wheels v1.0.0 apenas em `.sisyphus/evidence/wheel-final-*-20260908/dist/` |
| Tags | nenhuma |

---

## 10. Próximos passos recomendados (sequência sugerida)

1. **Destravar o índice (CRÍTICO)**: `git reset` (mixed) para tirar as 8.053 deleções do index sem tocar no working tree; depois `git restore --staged` seletivo conforme a estratégia abaixo.
2. **Commit imediato (backup)**: separar em fases coerentes — (a) limpeza: deleção de `venv/`, `__pycache__/*.pyc`, logs `.playwright-mcp` + `.gitignore` atualizado (commit próprio, fácil de reverter); (b) núcleo Python da rodada (`src/`, `database/migrations/`, `database/schema.sql`); (c) testes e scripts; (d) dashboard; (e) docs e state files. Verificar `git diff --stat` antes de cada commit e NÃO commitar `.env`, nem conteúdo privado de `.sisyphus/*.jsonl`.
3. **Gatefix**: corrigir `required_metrics=[]` (reprodução pronta em `.sisyphus/evidence/acceptance-contract-inventory-20260908/`), adicionar teste de regressão, reexecutar all-safe + security + wheel.
4. **Fechar o inventário**: rodar/adaptar `build_report.py` para publicar o relatório de contratos de aceite e a lista exata de pendências por ID.
5. **Aceite por capability**: executar o fluxo `thr eval --acceptance-manifest … --artifact-root …` + import para as features prioritárias sem credencial externa (começar pelas 64 com durable restart e pelas provas browser já executadas v9/v11/v12), importando as evidências `.sisyphus/evidence/tool-*-v*` existentes em vez de re-rodar tudo.
6. **Concluir IDs 161/165** com publish + readback próprio (os pacotes já existem em `.sisyphus/evidence/feature-acceptance-id{161,165}-20260908/`).
7. **Retomar o plano de junho** (tasks 15, 17, 18–23, F1–F4 do RAG Studio Explainability) — o build do frontend tem erros de tipo pré-existentes que precisam ser resolvidos primeiro.
8. **Push** dos commits locais e da rodada; alinhar `origin/HEAD` (hoje aponta para `vector-rag`).
9. **Revisar pendências de credencial**: decidir com o usuário quais providers opcionais terão prova live (custo/segredos), mantendo os demais pending.

---

## 11. Índice de referências (arquivos-chave para se localizar)

- **Planos**: `.omo/plans/rag-studio-explainability-rebuild.md` (junho, tasks 15/17–23/F1–F4 abertas) · `.omo/plans/*.md` (histórico de planos) · `.sisyphus/plans/web-server-real-implementation.md` (Plan #2) · prompt completo do plano de setembro em `~/.codex/sessions/2026/09/07/rollout-2026-09-07T19-48-49-*.jsonl`.
- **Estado/rules**: `docs/FEATURE_COMPLETION_TRACKING.md` (sequência aprovada + evidência coordenada) · `docs/FEATURE_IMPLEMENTATION_MATRIX.md` (166×interfaces) · `docs/FEATURE_ACCEPTANCE.md` (contrato de aceite) · `docs/IMPLEMENTATION_VALIDATION_2026-09-08.md` (validação da rodada) · `docs/IMPLEMENTATION_VALIDATION_2026-09-11.md` (verificação de hoje, EM ANDAMENTO) · `docs/LOCAL_VALIDATION.md` (comandos de validação) · `docs/FEATURE_LEDGER.md` + `docs/RESEARCH_ADOPTION_MATRIX.md` (catálogo) · `docs/ARCHITECTURE_DECISION_LEDGER.md` (decisões) · `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` (dívidas web) · `docs/DATABASE_MIGRATIONS.md`.
- **Evidências**: `.sisyphus/evidence/completion-final-20260908/summary.log` · `tool-ops-v9/` · `tool-analytics-v11/` · `tool-analytics-v12-read-existing/` · `tool-admin-config-v12/` · `wheel-final-v13-20260908/` · `feature-acceptance-id161|165-20260908/` · `acceptance-contract-inventory-20260908/` (trabalho interrompido) · `rootbasebudget-real.json`.
- **Sessões**: `.omo/notepads/rag-studio-explainability-rebuild/{issues,learnings}.md` · `.omx/logs/turns-2026-09-07|08.jsonl` · `.omx/state/subagent-tracking.json` · `~/.codex/sessions/2026/09/{07,08}/`.
- **Código âncora**: `src/triple_hybrid_rag/capabilities.py` (registry/gates) · `cli.py` + `cli_*.py` (CLI) · `dashboard/backend/main.py` (monólito API) · `src/triple_hybrid_rag/rag.py` (orquestrador) · `database/migrations/` (V001–V013) · `pyproject.toml` (entry points/extras).
