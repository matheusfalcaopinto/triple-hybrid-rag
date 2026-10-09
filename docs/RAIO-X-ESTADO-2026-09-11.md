# Raio-X do estado do projeto `voice-agent-v5` — 2026-09-11

Relatório de localização pós-sessão Codex (créditos esgotados em 2026-09-08 ~07:44 UTC-3).
Todos os fatos abaixo foram verificados nesta sessão contra o working tree atual.

---

## 1. Resumo executivo (TL;DR)

- O repositório **não é mais só "backend skeleton + frontend mock"**: é um **candidato a produto
  localmente testável** — control-plane FastAPI completo, frontend React operacional, runtime
  raiz compatível e integração por contrato com o call-engine **OpenCall** (`hermes-call-engine`,
  repo irmão em `/mnt/nvme1tb/repos/hermes-call-engine`).
- **Nada do trabalho recente está commitado.** HEAD = `2961acb` (branch `vector-rag`,
  "Initial commit: Triple Hybrid RAG"). Tudo desde então vive no working tree: 488 entradas
  dirty (~292 arquivos modificados/deletados + ~200 untracked). O "commit" mais recente é o
  estado ANTES da remoção do RAG.
- O **RAG embutido foi removido intencionalmente** (plano `.sisyphus/plans/rag-removal-stabilization.md`,
  10/10 tasks + 4 revisões F1–F4 concluídas). Sobrou apenas o seam `search_knowledge_base`
  (facade textual, `provider_available: false`). RAG externo é trabalho futuro (backlog).
- A sessão do Codex morreu **no meio da implementação do reparo "C09B"** (correção dos dois
  CLIs manuais). Estado medido agora: **948 root tests pass, 8 skip, 1 FAIL**; **backend
  1075 pass, 210 skip**; **frontend 73 pass + tsc + build OK**. A única falha é um guard de
  sessão fechada em `scripts/test_tools.py` — correção pequena e localizada.
- Decisões pendentes do usuário: **destino do git** (`origin` aponta para
  `matheusfalcaopinto/triple-hybrid-rag`, repositório errado) e **escopo de lançamento**
  (onboarding/recovery incluídos ou não).

---

## 2. Arquitetura (decisão mantida)

| Papel | Repo/Path | Responsabilidade |
|---|---|---|
| Produto/control-plane | este repo, `backend/src/control_plane/` | auth/RBAC, tenants, agentes, CRM, tool gateway, campanhas, projeção de chamadas, handoff queue, API keys, relatórios, SSE/API |
| Call-engine | `hermes-call-engine` (OpenCall) | provider (Twilio/Meta), media, lifecycle, event log, runtime Pipecat — autoridade operacional |
| Runtime raiz compat | `src/voice_agent/` | caminho legado: Pipecat standalone, ferramentas MCP, webhooks Twilio/WhatsApp (fail-closed por padrão) |
| Frontend | `frontend/frontend-mookup/` | React/Vite operacional (dashboard, agents, calls, leads, campaigns, handoffs, reports, API keys...) |
| Contratos | `contracts/call-engine/v1|v2/` | schema JSON de comandos/eventos + fixtures valid/invalid + manifests sha256 |
| Banco | `database/schema.sql` + `database/migrations/` | Supabase (textual, sem vetores) |
| Infra | `infrastructure/staging/`, `monitoring/` | compose de staging, Grafana/Prometheus |

Fontes de verdade: `DESIGN.md`, `docs/architecture/`, `AGENTS.md` (raiz e por camada),
`docs/opencall-migration-and-maturity-assessment.md`.

---

## 3. Estado do Git — ⚠️ ponto mais crítico

```
branch: vector-rag @ 2961acb "Initial commit: Triple Hybrid RAG implementation"
main:    c6243ab "docs: add RAG implementation plan and update architecture"
remote:  origin -> https://github.com/matheusfalcaopinto/triple-hybrid-rag.git  (REPO ERRADO)
tags:    nenhuma | stash: nenhum | CI: nenhum .github/workflows
working tree: 488 entradas; git diff --stat = 292 files, +21.674 / −46.941
```

- Histórico de commits: base Pipecat (804be01) → frontend/backend (1f28e00) → VAD (31899f9) →
  TTS/português (59658ed) → latency/fire-and-forget (842c575) → docs (c6243ab) → RAG halfvec
  (9d11585) → RAG2 (991baf9, e9fa790) → 100% RAG2 (eda2e1f) → **2961acb (Triple Hybrid)**.
  Depois disso, TUDO foi feito sem commit (remoção do RAG + produto P0/P1 inteiro).
- Recomendação imediata: **não commitar/push até decidir o destino**; a evidência histórica
  (ledger, linha ~862) registra que o agente já tinha perguntado isso ao usuário.
- Migrations de backend: só `.gitkeep` é tracked; as 14 revisões Alembic são untracked.
  `uv.lock`, `backend/uv.lock`, `frontend/package.json`+lock também são untracked.

---

## 4. Como o Codex trabalhava (a "ordem" da sessão)

Camadas de planejamento encontradas (todas preservadas no disco):

1. **Ultragoal** `.omx/ultragoal/brief.md` + `goals.json`: 16 histórias duráveis
   P0.0–P0.6, P1.1–P1.6 + auditoria final (o agregado nunca foi declarado completo).
2. **Plano mestre** `.omx/plans/voice-agent-v5-p0-p1-p2-plan.md`: escopo selecionado,
   tabelas de capability × gate, condição de parada.
3. **Ledger de conclusão** `.omx/plans/finish-project-20260905.md`: requisitos C01–C15 com
   estado + evidência exigida + checkpoint incremental por sessão (histórico completo).
4. **Ciclo por reparo** (R06 → R07 → R02 → R05A → C09A → C09B): PRD + test-spec →
   aprovação sequencial Architect → Critic (hash SHA256 do plano pinado) → handoff JSON →
   testes RED primeiro (pai) → implementação (executor) → gates → revisões independentes
   (code-reviewer + architect sobre bytes congelados) → evidência datada em
   `docs/certification/` → atualização do ledger.
5. **Plano imediatamente anterior à morte da sessão**: `.omx/plans/c09b-cli-execution-20260908.md`
   (aprovado, hash `a49b4b9c...`) com handoff `.omx/plans/c09b-cli-execution-handoff-20260908.json`.

Regra de ouro do processo: *nenhuma capability sobe para "production" sem evidência datada;
suite verde não substitui certificação live; cada fechamento exige revisão independente sobre
bytes congelados (manifest SHA256).*

---

## 5. Estado por camada (raio-x do código)

### 5.1 Runtime raiz — `src/voice_agent/` (caminho compat, não canonical)
- Ferramentas MCP auto-descobertas em `src/voice_agent/tools/` (CRM, calendar, email, WhatsApp).
- `crm_knowledge.py` = facade não-RAG (`search_knowledge_base` → `provider_available: false`).
- Isolamento de escopo CRM standalone (R02) implementado: `tools/_crm_scope.py`,
  `tools/_execution.py`, `tools/policy.py`; sessão de execução com fences de incerteza (R05A).
- Entrada `voice_agent.app:app` corrigida; `app.py` (1.358 linhas) é dívida de manutenção conhecida.
- Legado WhatsApp transport: limite de suporte/remoção ainda não decidido.

### 5.2 Backend control-plane — `backend/src/control_plane/`
- Routers: agents, auth, calls, campaigns, dashboard, establishments, ingest, integrations,
  leads, reports, runtimes, users, webhooks, **+ novos** api_keys, capabilities, external,
  internal_tools, simulations. `/rag` **removido**.
- Serviços: `call_engine.py` (client v2), `call_service.py` (projeção idempotente com lock,
  ingest paginado 100/100, replay), `campaign_service.py` (dialer progressivo com leases),
  `handoff_fallback_service.py`, `simulation_service.py`, `tool_gateway.py` (tenant-scoped,
  audit-before-side-effect, idempotência), `crm_adapter.py` (PostgREST), `outbound_policy.py`,
  `post_call_service.py`, `api_key_service.py`, `capabilities.py` (registry honesto).
- Migrations: 14 revisões untracked em `backend/src/control_plane/migrations/versions/`.
- Problemas conhecidos (não regressões novas): tickets SSE/handoff/simulação **em memória**
  (R03), TwiML legado do backend **quebrado** (R04, XML inválido + URL loopback), convites de
  usuário apenas `pending` (sem e-mail), forgot/reset-password indisponível.

### 5.3 Frontend — `frontend/frontend-mookup/` (ativo; backup intocado)
- ~88 arquivos fonte, 31 arquivos de teste; API base `${VITE_API_BASE_URL}/api/v1`.
- Browser smoke real-API (login, telas operacionais, import CSV, API-key lifecycle, exports,
  cross-tenant rejection, membership admin); regressões visuais 390/768/1440px; lazy-loading.
- `useSSE` com reconciliação/reconnect; `useWebRTCSignaling` (fake media — não é certificação
  de mídia real). Rotas não suportadas falham fechado.
- `package.json`/lock e `tsconfig.json` existem localmente mas **não estão tracked**.

### 5.4 Banco — `database/`
- `schema.sql`: baseline Supabase textual (sem pgvector). Migrações RAG **deletadas**
  (política fresh-baseline). Novas migrations aditivas: `20260824_add_crm_tool_idempotency.sql`,
  `20260907_fix_crm_tool_idempotency_conflict_targets.sql`, `demo_smoketest_seed.sql` + `AGENTS.md`.

### 5.5 Contratos — `contracts/call-engine/`
- v1 e v2 com `openapi.yaml`, schemas de eventos, fixtures valid/invalid e `manifest.sha256`
  (verificados agora: OK).

---

## 6. Tasks: o ledger C01–C15 (kanban do Codex)

| ID | Requisito | Estado | Pendência principal |
|---|---|---|---|
| C01 | Auth/profile/tenant selection | Implementado local | convites sem entrega/aceite; release gates |
| C02 | Realtime UI tenant-safe | Reparado local | tickets process-local; certificação mais ampla |
| C03 | Frontend ↔ contratos API | Implementado local | live/error coverage |
| C04 | Signaling via proxy | HTTP/WS verificado | WebRTC/Coturn live pendente |
| C05 | Idempotência/autorização de comandos | Local verificado (R07 ok) | live external failure; fallback crash/history |
| C06 | Deploy de banco reprodutível | Migração/seed local ok | snapshot/rollback em produção |
| C07 | Superfícies legadas seguras | R02 bounded fechado | managed CRM delivery + R05B abertos |
| C08 | Dependências reprodutíveis | Lock alinhado | release snapshot |
| C09 | Static+tests como gates | R05A/C09A APPROVE; C09B em andamento | wider typing (25/27 erros), CI, release |
| C10 | Engine real integra com produto | Consumer v2 ok | **producer handoff continuity (R01) ABERTO** |
| C11 | Twilio PSTN/WhatsApp certificados | **ABERTO** | credenciais/evidência live reais |
| C12 | Handoff/simulador/CRM E2E | Simulador bounded fechado | mídia/audio negociado, live/Supabase |
| C13 | Campanhas/API keys/reports operacionais | Local verificado | deployed pacing/soak |
| C14 | Operação/deploy | Preflight corrigido | deployed health, métricas, soak, topologia |
| C15 | Repo/docs descrevem o produto | AGENTS corrigidos | **destino git + release tracked + CI** |

Nenhum C está 100% fechado; os "fechamentos" são bounded-locais com revisão independente.
O backlog deliberado fora de escopo está em `docs/remaining-backlog.md` (HA/DR, providers
extras, RAG externo, MCP/SDK público, email/calendário, password reset, CI obrigatório, live).

---

## 7. Findings do closeout (R01–R07) e status atual

| Finding | Severidade | Status |
|---|---|---|
| R01: eventos de handoff do produtor podem deixar gap permanente de projeção | HIGH | **ABERTO** — planos/prd existem (`producer-handoff-continuity-*`) |
| R02: CRM legado não isolava tenant | HIGH (condicional) | **FECHADO bounded** — `docs/certification/root-crm-isolation-2026-09-08.md` (COMMENT/CLEAR) |
| R03: tickets process-local (SSE/handoff/sim) | MEDIUM (deploy) | **ABERTO** |
| R04: TwiML legado do backend inválido/loopback | MEDIUM (legacy) | **ABERTO** — conter ou aposentar |
| R05: timeout ≠ cancelamento em ferramentas legadas | MEDIUM | R05A fechado (`root-tool-timeout-2026-09-08.md`, APPROVE/CLEAR); **R05B durable recovery ABERTO** |
| R06: replay explícito sobrescrevia estado mais novo | MEDIUM | **FECHADO** — `replay-consistency-closure-2026-09-07.md` |
| R07: incerteza em writes CRM canônicos | MEDIUM | **FECHADO** — `crm-write-uncertainty-closure-2026-09-07.md` (com reprodução PostgreSQL) |

Follow-ups de frontend do closeout: pin de URL de handoff/simulation (MEDIUM defesa),
Google Fonts/Unsplash (LOW privacidade), refetch duplicado CallsActive+useSSE (LOW), scaffolding
dormente (LOW).

---

## 8. Ponto exato de parada: C09B em implementação (75–95% feito)

**O que é C09B:** reparo dos 2 CLIs manuais (`scripts/test_tools.py`, `scripts/pipecat_chat.py`)
que chamavam handlers por kwargs crus (5 defeitos: 1 HIGH, 4 MEDIUM — callback/session
mismatch, histórico de chat perdido, cliente SDK não fechado, exit 0 falso, dotenv no import).

**Sequência registrada:** investigação → probe offline (8 observações) → plano rev2 aprovado
por Architect + Critic (hash `a49b4b9c...`) → handoff JSON → RED do pai (31 falhas de
command-path) → implementação do executor **interrompida pela falta de créditos**.

**O que já existe no working tree (implementação parcial):**
- `scripts/_callback_bridge.py` (novo, bridge estrito não-owner) — completo;
- `scripts/test_tools.py` e `scripts/pipecat_chat.py` — reescritos (sessão owned, cliente
  SDK owned, dotenv atrás de `main()`, IDs exatos, exit codes);
- `tests/test_script_cli_boundaries.py` (novo, 96 testes) — **95 passam, 1 falha**;
- `tests/test_crm_scope_call_sites.py` — atualizado (passa).
- mypy `--strict` nos 4 arquivos C09B: **passa** (0 novos diagnósticos; wider baseline
  continua 25 scripts / 27 escopo completo).

**A única falha (fix pequeno):**
`tests/test_script_cli_boundaries.py::test_tool_tester_rejects_closed_execution_session_without_entry`
— depois de `close()`, `test_tool()` em `scripts/test_tools.py:236` chama `initialize()`,
que lança `RuntimeError` (linha 166). O teste espera um payload controlado
(`success: false`, `error: "tool_execution_session_closed"`, `operation_status/effect_status:
"unknown"`) sem entrar no handler.

**O que restava do C09B** (segundo o plano):
1. o fix acima (guard de sessão fechada retornando resultado controlado);
2. rodar a matriz de aceite AC1–AC9 + gates completos (root/backend/static) com o guard de
   dotenv/owned-dir do plano;
3. criar o manifest C09B final (hash dos arquivos) preservando os manifests históricos
   (16 R05A + 7 C09A);
4. revisão final independente: code-reviewer APPROVE + architect CLEAR sobre bytes idênticos;
5. atualizar o ledger C01–C15 / handoff.

---

## 9. Gates e como executá-los

```bash
# Ambiente (use sempre os venvs corretos; TMPDIR em disco com espaço — "/" está 96% cheio!)
export TMPDIR=/tmp

# Portões principais (do repo root):
bash scripts/verify_p0_p1.sh root        # pytest root + tool_validator + checksums + diff --check
bash scripts/verify_p0_p1.sh backend     # pytest backend
bash scripts/verify_p0_p1.sh frontend    # npm test + tsc + build  (precisa Playwright/Chrome)
bash scripts/verify_p0_p1.sh static      # ruff + mypy root/backend
bash scripts/verify_p0_p1.sh integration # Docker opt-in (Postgres/Redis/nginx/product-engine)
bash scripts/verify_p0_p1.sh opencall    # suite do repo irmão (862 testes)
bash scripts/verify_p0_p1.sh all         # make verify

# Frontend isolado:
cd frontend/frontend-mookup && npm ci
PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright \
CHROME_EXECUTABLE_PATH=/usr/bin/google-chrome npm test && npx tsc --noEmit && npm run build
```

- Todo pytest runtime exige o guard de isolamento (unsets de Supabase/integrações + diretório
  owned) descrito em `.omx/plans/c09b-cli-execution-20260908.md` (Verification commands).
- Integrações opt-in falham (não skipam) se o pré-requisito faltar; Docker usa `--pull never`.
- Documentação completa dos gates: `docs/development/PROJECT_VERIFICATION.md`.
- Release/live **não** fazem parte destes gates (pré-requisitos separados no mesmo doc).

---

## 10. Resultados verificados AGORA nesta sessão (2026-09-11)

| Gate | Resultado medido | Último registro do agente |
|---|---|---|
| Root pytest | **948 passed / 8 skipped / 1 FAILED** (10s) | 853/8/0 (C09A final) |
| Backend pytest | **1075 passed / 210 skipped** (86s) | 1075/210 (C09A final) |
| Frontend `npm test` | **73 passed / 0 skipped** | 70/0 (ledger C02) |
| Frontend tsc + build | **OK** (build ~190ms) | OK |
| Ruff root + backend | **OK** | OK |
| mypy `--strict` (4 arquivos C09B) | **OK** | — |
| mypy wider (scripts / src+scripts+tool_tests) | 25 / 27 erros (baseline, sem novos) | idem |
| Contract manifests v1/v2 | **OK** | OK |
| `git diff --check` | **OK** | OK |
| `tool_tests.tool_validator` | **schema OK** | OK |

Ou seja: a única coisa vermelha no repositório é o guard de sessão fechada do C09B.
O delta root (853→948 = +95) bate exatamente com os 95 testes novos do C09B que passam.

---

## 11. Próximos passos recomendados (ordem)

1. **Não commitar/push ainda.** Resolver o destino git (o `origin` atual é o repo errado).
   Considerar um commit de segurança do estado atual depois disso.
2. **Terminar C09B** (30 min de trabalho): fix do guard de sessão fechada em
   `scripts/test_tools.py` (~linhas 166/236) → rodar AC1–AC9 e gates completos com o guard
   de dotenv → criar manifest C09B → revisões independentes (code-reviewer + architect) →
   atualizar ledger.
3. **Fechar R01 (producer handoff continuity)** — já tem PRD/test-spec aprovados
   (`.omx/plans/prd-producer-handoff-continuity-20260907.md` + test spec); é o maior risco
   de integração HIGH em aberto. Depois R03 (tickets compartilhados ou topologia
   single-process explícita), R04 (aposentar/conter TwiML legado) e R05B (recuperação durável).
4. **Decidir escopo de lançamento:** onboarding (convites com entrega/aceite) e account
   recovery estão honestamente pendentes (`pending` / "unavailable") — decidir se entram.
5. **Release candidate reprodutível (C15/C08/C09):** capturar intencionalmente migrations,
   contracts, `uv.lock`s, frontend manifests/lock; CI obrigatória (root+backend+frontend+
   OpenCall); corrigir destino do git.
6. **Certificação live por capability (C11/C12/CRM/API-keys/reports/soak)** com as 9
   evidências exigidas no plano mestre — sem credenciais/approvals, nada sobe para production.
7. Manter a disciplina do processo: cada item com critérios de aceite + testes RED/GREEN +
   evidência datada + revisão independente (o padrão que o agente seguia).

---

## 12. Mapa de referências (onde está o quê)

| O que | Onde |
|---|---|
| Plano mestre P0/P1/P2 | `.omx/plans/voice-agent-v5-p0-p1-p2-plan.md` |
| Brief ultragoal (16 histórias) | `.omx/ultragoal/brief.md` (+ `goals.json`) |
| Ledger C01–C15 + checkpoints | `.omx/plans/finish-project-20260905.md` |
| Plano C09B aprovado (próximo passo) | `.omx/plans/c09b-cli-execution-20260908.md` |
| Handoff do ponto de parada | `.omx/plans/c09b-cli-execution-handoff-20260908.json` |
| Execução C09B (RED, mypy) | `.omx/context/c09b-cli-execution-20260908.md` |
| Review que originou C09B | `docs/certification/cli-tool-boundary-2026-09-08.md` |
| Closeout do repositório (R01–R07) | `docs/certification/repository-closeout-review-2026-09-07.md` |
| Fechamentos R02/R05A/R06/R07/C09A | `docs/certification/root-crm-isolation-*.md`, `root-tool-timeout-*.md`, `replay-consistency-*.md`, `crm-write-uncertainty-*.md`, `script-annotations-*.md` |
| Backlog deliberado | `docs/remaining-backlog.md` |
| Gates + comandos | `docs/development/PROJECT_VERIFICATION.md` |
| Matriz de readiness | `docs/certification/p1-readiness-matrix.md` |
| Relatório P0/P1 | `docs/certification/p0-p1-implementation-report.md` |
| Runbooks operacionais | `docs/runbooks/` |
| ADR call-engine boundary | `docs/adr/0001-call-engine-boundary.md` |
| Remoção do RAG (plano+evidência) | `.sisyphus/plans/rag-removal-stabilization.md` + `.sisyphus/evidence/` |
| Planos históricos de sessões anteriores | `.omo/plans/` (hermes-*), `.omx/plans/` |
| Revisões por rodada (r1–r6) | `.omx/context/` |
| Perguntas em aberto do produto | `.omx/plans/open-questions.md` |
