# OpenCall -> voice-agent-v5: análise comparativa, migração e maturidade

Data da análise: 2026-08-24.

## Atualizacao de implementacao - 2026-08-24

Esta analise foi escrita antes da implementacao P0/P1. Para o estado atual do
codigo, use `docs/certification/p0-p1-implementation-report.md` como fonte
canonica. O corpo detalhado abaixo da secao "Corpo historico da avaliacao"
esta preservado como registro historico e pode conter observacoes que ja foram
enderecadas no P0/P1 local.

Resumo do estado atual:

- P0/P1 local fake/control-plane integration esta implementado e testado, mas
  a certificacao externa continua aberta; nao e production-certified.
- Evidencia local final desta rodada: root 230 testes/5 warnings, backend
  138 testes/2 warnings, frontend `tsc --noEmit` + 2 testes SSE static +
  build + `npm audit` 0 vulnerabilidades, e OpenCall 826 testes/2 warnings.
- Clean PostgreSQL 16 com Alembic do backend e do OpenCall passou em
  `upgrade head`, downgrade da ultima migration aplicavel e novo
  `upgrade head`.
- O staging validator passou somente com env temporario completo; isso prova a
  forma do compose sob aquele env, nao reproducibilidade a partir de arquivo
  versionado ausente.
- O backend agora possui contrato call-engine v1, inbox idempotente, adapter
  fake/http/disabled, projection/replay, SSE tickets, recording proxy, durable
  post-call jobs, capability registry e metricas Prometheus.
- O control-plane reserva outbound antes de chamar engine/provider, guarda a
  chave publica de idempotencia por tenant e deriva um UUIDv5 interno para o
  contrato do OpenCall. CP/OpenAPI estao alinhados para o fluxo P0/P1:
  `202` mantem a chamada em `dispatching` e `call.created` finaliza
  `dispatched`.
- O frontend ativo exige login, usa ticket SSE opaco, busca transcript paginado,
  baixa recording pelo proxy autenticado e removeu da jornada Calls as promessas
  sem backend de custo, busca, live transcript local, export e intervencao. No
  snapshot atual, rotas diretas de agent creation/knowledge/test ficam
  indisponiveis quando mock mode esta desligado; outras rotas secundarias devem
  continuar avaliadas dinamicamente antes de qualquer release.
- O OpenCall permanece como call-engine separado e passou a conter a parte
  operacional de outbound idempotente, replay/conflict, media/session,
  recording/post-call e token de midia opaco one-time persistido como hash. A
  migration head atual e `0011`, com rollback/reselect apos `IntegrityError`
  para race multi-process e teste PostgreSQL concorrente.
- A janela provider-aceitou/DB-nao-confirmou agora tem recuperacao local
  testada por token opaco HMAC, hash persistido e validacao de Twilio signature
  contra a URL completa. Replay em `placing` retorna `202 pending`; replay apos
  falha retorna `422/503`. `media-start` autenticado pode reconciliar SID antes
  do status callback somente para Twilio outbound `CREATED` em
  `placing/reserved`; rollback preserva token em mismatch, ausencia ou colisao.
  Isso ainda nao e certificacao live.
- O legacy `/v1` outbound e `/v2` sao race-safe somente quando
  `Idempotency-Key` esta presente. O modo sem chave foi preservado por
  compatibilidade e nao esta certificado.
- Revisao adversarial local pre-lancamento encontrou exposicao do placement
  token em log; a correcao usa redacao generica de query e regressao `caplog`.
  Re-review passou sem HIGH/CRITICAL.
- O runtime Twilio legado do root fica fail-closed por default e nao e o caminho
  de lancamento P0/P1.
- Continuam pendentes como gates de producao: Twilio live, browser smoke,
  soak/SLO, upgrade em snapshot representativo, registry/image promotion, CRM
  tools no call path ativo do OpenCall, evidencia live/observacao de producao
  para a reconciliacao provider-aceitou/DB-nao-confirmou e remocao/ocultacao de qualquer
  preview secundario promovido para a jornada principal.
- Divida P1 nao bloqueante para o resultado local: o envelope `ServiceError`
  serializado pelo FastAPI em `detail` diverge do OpenAPI e bloqueia strict
  contract certification ate alinhamento de schema/handler.
- Dividas atuais: root Ruff 93 source issues; backend Ruff passa, mas mypy tem
  115 erros em 22 arquivos; OpenCall Ruff passa em `src`, mas `src+tests` tem
  67 debitos (62 `E402`, 4 `F841`, 1 `F541`); basedpyright P0 scoped passa
  com 0 errors/warnings; frontend build passa com warning de chunk de
  685.94 kB; broker/tickets SSE seguem in-memory single-process;
  `localStorage` para JWT mantem risco de XSS; nao ha CI consolidado; artefatos
  locais, incluindo quatro imagens `p0p1-final` reportadas, continuam untracked
  ate commit.
- P2 permanece somente planejado; RAG externo, WhatsApp, OmniVoice/local speech,
  MCP/SDK externo, escala multi-provider e demais expansoes nao foram
  implementados por esta rodada.

Escopo analisado:

- Projeto principal: `/mnt/nvme1tb/repos/voice-agent-v5`
- Projeto adicional/derivado: `/mnt/nvme1tb/repos/hermes-call-engine`
- Frontend ativo: `frontend/frontend-mookup`
- Frontend backup: não considerado como fonte de produto, exceto por presença no status do git.

Observação de controle: os dois repositórios já estavam com worktree suja antes desta análise. As conclusões abaixo preservam essa condição e não atribuem automaticamente todos os diffs existentes a esta rodada.

## Corpo historico da avaliacao

As secoes abaixo foram escritas antes da implementacao P0/P1 local. Leia-as
como diagnostico historico e justificativa arquitetural, nao como snapshot
atual completo. Quando houver conflito com o resumo de 2026-08-24 acima ou com
`docs/certification/p0-p1-implementation-report.md`, prevalece o relatorio de
certificacao local mais recente.

## Resultado executivo historico

O `voice-agent-v5` ainda é o produto mais amplo: contém runtime Pipecat/Twilio, ferramentas CRM/calendário/conhecimento, backend SaaS/control-plane, schema Supabase e frontend React/Vite. Porém sua maturidade é desigual. O runtime raiz é a parte mais validada por testes; o backend é um esqueleto funcional com contratos e modelos, mas com endpoints críticos simulados ou incompletos; o frontend é um mockup visual bem avançado com parte do data flow real, mas várias telas ainda operam em modo mock/contrato futuro.

O OpenCall é mais estreito, mas mais maduro como motor de chamadas independente. Ele consolidou avanços que faltavam no `voice-agent-v5`: lifecycle persistido, normalização de status/AMD, separação API/MCP, readiness real com banco/Alembic, modo local/fake testável, eventos/transcrições/gravações por chamada, debug bundle, controles de abuso, proteção de ngrok, retenção/privacidade e uma suíte de testes muito maior.

Recomendação central: não fazer merge bruto do OpenCall para dentro do `voice-agent-v5`. O caminho mais seguro é portar os padrões comprovados em camadas: primeiro lifecycle/AMD/status e contratos de ingestão; depois assinatura de webhooks; depois persistência de eventos/transcrição/gravação; depois seam de runtime/fake agent. A arquitetura com menor duplicação é manter o `voice-agent-v5` como produto/control-plane e usar o OpenCall — ou um módulo extraído dele — como call-engine. Essa recomendação é uma inferência arquitetural; a escolha final depende de implantação, operação e ownership desejados.

## Migração já realizada nesta rodada historica

Foi migrado o núcleo de normalização de lifecycle/AMD do OpenCall para o runtime do `voice-agent-v5`, sem trazer o acoplamento do OpenCall com SQLAlchemy/Postgres.

Arquivos criados/modificados:

- `src/voice_agent/call_lifecycle.py`: novo helper puro para normalizar status Twilio, classificar AMD, voicemail, outcome e failure class. A origem conceitual vem de `opencall_engine/domain/lifecycle.py`, onde o OpenCall já tinha mapas de status/AMD/falhas (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/domain/lifecycle.py:58-103`) e regras de classificação (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/domain/lifecycle.py:147-192`).
- `src/voice_agent/app.py`: `SessionInfo` passou a carregar `provider_status`, `amd_classification`, `outcome_classification`, `voicemail_classification` e `failure_class` (`src/voice_agent/app.py:169-182`); `AppState` ganhou atualização segura desses metadados (`src/voice_agent/app.py:234-262`); `/sessions` expõe esses campos (`src/voice_agent/app.py:324-347`); `/amd-callback` agora classifica e registra AMD (`src/voice_agent/app.py:670-711`); `/call-status` agora classifica status Twilio e falhas (`src/voice_agent/app.py:758-796`).
- `tests/test_call_lifecycle.py`: cobre normalização de status, variantes de AMD com underscore/hífen, voicemail, falhas de provider, status desconhecido e atualização dos webhooks.

Limites desta migração: ela ainda é in-memory. Não trouxe `VALID_STATUS_TRANSITIONS`, persistência, idempotência/deduplicação de callbacks, vínculo obrigatório do WebSocket com uma chamada conhecida nem assinatura Twilio. Portanto ela melhora semântica e observabilidade local, mas não resolve a fonte única de verdade do ciclo de chamada.

Validação da migração:

- `PYTHONPATH=src venv/bin/python -m pytest tests/test_call_lifecycle.py tests/test_voicemail.py tests/test_pipecat_integration.py::TestAppState -q`: 24 passed.
- Suite root completa: superseded pela evidencia final de 230 testes verdes.
- `venv/bin/ruff check src/voice_agent/call_lifecycle.py src/voice_agent/app.py tests/test_call_lifecycle.py`: passed.

## O que era cada projeto no snapshot historico

### voice-agent-v5

É um repositório multi-app:

- Runtime de voz em `src/voice_agent`, com FastAPI, webhooks Twilio, WebSocket de mídia e pipeline Pipecat (`src/voice_agent/app.py:407-480`, `src/voice_agent/app.py:498-610`).
- Pipeline de voz direto com Cartesia STT/TTS, OpenAI LLM e ferramentas registradas no LLM (`src/voice_agent/bot.py:122-154`).
- Recursos de runtime já úteis: prefetch de contexto do cliente (`src/voice_agent/bot.py:90-117`), gravação opcional (`src/voice_agent/bot.py:183-193`, `src/voice_agent/bot.py:442-458`), idle handler/tool muter (`src/voice_agent/bot.py:199-255`) e pós-chamada assíncrono para CRM (`src/voice_agent/bot.py:460-484`).
- Backend/control-plane separado em `backend/src/control_plane`, com autenticação, tenants, agentes, chamadas, campanhas, dashboard, integrações, ingestão e SSE registrados sob `/api/v1` (`backend/src/control_plane/app.py:90-110`).
- Frontend React/Vite em `frontend/frontend-mookup`, com rotas SaaS de dashboard, estabelecimentos, agentes, chamadas, leads, relatórios, settings e help (`frontend/frontend-mookup/src/App.tsx:35-94`).

### OpenCall / hermes-call-engine

É um call-engine autônomo:

- FastAPI independente com state explícito para settings, registry de tools runtime, factory de ConversationAgent, métricas, abuso, latência, tracer e ngrok (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/app.py:61-98`).
- Router focado em calls v1/v2, profiles, inbound, recordings, Twilio e media (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/router.py:20-27`).
- Readiness real com checagem de banco, Alembic e túnel quando ngrok está ativo (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/router.py:36-64`).
- Outbound real com provider, controles de abuso, TwiML, persistência de chamada e tracing de latência (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:355-427`).
- APIs de eventos, transcrição, gravações, debug bundle e encerramento de chamada (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:583-749`).
- Abstração `ConversationAgent`/`ConversationRuntimeCapabilities` e `LocalConversationAgent` para teste/local/fake (`/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/conversation/base.py:58-140`).

## Diferenças funcionais relevantes no snapshot historico

| Área | voice-agent-v5 | OpenCall | Implicação |
| --- | --- | --- | --- |
| Escopo | Plataforma ampla: voz + CRM/tools + backend SaaS + frontend | Motor de chamadas estreito | OpenCall é melhor fonte para robustez de chamadas; voice-agent-v5 é melhor base de produto |
| Pipeline de voz | Pipecat direto no runtime, Cartesia/OpenAI hardwired por settings (`src/voice_agent/bot.py:122-146`) | Runtime abstraído por agent factory/capabilities (`conversation/base.py:58-125`) | Portar seam de runtime/fake melhoraria testes e troca de provider |
| Outbound | Runtime raiz inicia Twilio; backend apenas simula em rota de control-plane (`backend/src/control_plane/api/routers/calls.py:254-293`) | Outbound real com provider e persistência (`api/calls.py:355-427`) | Backend do voice-agent-v5 precisa delegar ao runtime/call-engine ou integrar provider de verdade |
| Lifecycle | Antes desta rodada era log/in-memory fraco; agora tem classificação local | Lifecycle persistido e validado por domínio | Primeira peça migrada; falta persistência e transições |
| Webhooks Twilio | Webhooks aceitam form e montam TwiML sem validação explícita de assinatura (`src/voice_agent/app.py:407-480`) | Webhooks parseiam callback com `X-Twilio-Signature` (`api/twilio_webhooks.py:59-66`, `api/twilio_webhooks.py:171-178`) | Próxima migração P0: validação opcional e enforcement em produção |
| Persistência de eventos | Backend tem ingestão, mas runtime não está claramente integrado a ela (`backend/src/control_plane/api/routers/ingest.py:16-120`) | Calls/events/transcript/recordings são parte da API principal (`api/calls.py:583-749`) | Falta costurar runtime -> backend |
| Readiness | Backend retorna estático `{"status": "ready"}` (`backend/src/control_plane/app.py:75-78`) | Readiness checa DB/Alembic/ngrok (`api/router.py:36-64`) | Migrar readiness real é baixo risco e alto valor |
| Frontend | Existe, builda, navegação ampla; usa mocks/contratos futuros | Não tem frontend relevante | Não há migração visual direta do OpenCall |
| Testes | Estado historico superseded; use o relatorio P0/P1 atual para numeros finais | Estado historico superseded; use o relatorio P0/P1 atual para numeros finais | OpenCall continua sendo a referencia mais madura para call-engine, mas nao esta production-certified |

## Estado historico de maturidade do voice-agent-v5

| Camada | Estado | Implementado / real | Mock / placeholder / parcial | Evidência |
| --- | --- | --- | --- | --- |
| Runtime FastAPI voz | Médio-alto | Webhooks Twilio, media WS, health/metrics/sessions, drain/resume | Estado de sessão ainda in-memory; sem assinatura Twilio explícita; lifecycle persistido ausente | `src/voice_agent/app.py:324-394`, `src/voice_agent/app.py:407-480`, `src/voice_agent/app.py:498-610` |
| Pipeline Pipecat | Médio | STT/TTS/LLM, tools, prefetch, idle, muter, gravação, post-call | Providers hardwired; integração live não validada nesta rodada | `src/voice_agent/bot.py:90-154`, `src/voice_agent/bot.py:183-255`, `src/voice_agent/bot.py:442-484` |
| Lifecycle/AMD | Médio após migração | Normalização/status/AMD/falhas coberta por testes | Ainda não persiste em banco nem valida transições históricas | `src/voice_agent/call_lifecycle.py:11-176`, `tests/test_call_lifecycle.py:7-96` |
| Ferramentas CRM/calendário/knowledge | Médio | Tool seam e lookup textual de knowledge continuam funcionais sem RAG | Weather é mock; WhatsApp voice util é stub; knowledge não é RAG | `src/voice_agent/tools/crm_knowledge.py:18-88`, `src/voice_agent/tools/weather.py:1-62`, `src/voice_agent/services/whatsapp_voice.py:1-45` |
| Backend/control-plane | Médio | App factory, routers, auth, models, ingest, SSE broker, call-engine adapter, outbound reservation, recording proxy e post-call jobs | Handoff/campaign seguem fail-closed ou desabilitados; reset password e integrações secundárias ainda não são caminho de lançamento | `backend/src/control_plane/app.py:50-110`, `backend/src/control_plane/api/routers/calls.py`, `backend/src/control_plane/workers/worker.py` |
| Backend SSE/ingest | Médio | SSE ticket opaco, ingestão de eventos, inbox idempotente e replay existem | Broker/tickets seguem in-memory single-process; scale multi-replica ainda precisa broker compartilhado ou sticky topology | `backend/src/control_plane/events/sse.py`, `frontend/frontend-mookup/src/api/hooks/useSSE.ts` |
| Frontend | Mockup técnico funcional | React/Vite, rotas, API client, React Query, token refresh, SSE hook | Muitas telas usam mock data, placeholders ou contratos futuros | `frontend/frontend-mookup/package.json:1-28`, `frontend/frontend-mookup/src/App.tsx:35-94`, `frontend/frontend-mookup/src/api/client.ts:26-177`, `frontend/frontend-mookup/src/pages/dashboard/Dashboard.tsx:31-65` |
| Frontend knowledge/MCP | Baixo para integração real | UI existe | Knowledge diz explicitamente que é planejamento mock; MCP simula execução com `setTimeout` | `frontend/frontend-mookup/src/pages/agents/AgentKnowledge.tsx:5-18`, `frontend/frontend-mookup/src/pages/settings/SettingsMCP.tsx:66-93`, `frontend/frontend-mookup/src/pages/settings/SettingsMCP.tsx:141-143` |
| Build/test setup | Misto | Runtime raiz e frontend passaram; OpenCall passou completo | Backend não roda testes por dependência ausente e lint tem dívida grande | Ver seção de validação |

### Segurança e isolamento multi-tenant

Há bloqueadores de produção além dos mocks funcionais:

1. As rotas administrativas do runtime (`/control/drain`, `/control/resume`) e a criação outbound (`/api/outbound-call`) não exigem autenticação (`src/voice_agent/app.py:379-394`, `src/voice_agent/app.py:799-857`).
2. Os webhooks Twilio inbound, AMD e status não validam `X-Twilio-Signature` (`src/voice_agent/app.py:407-480`, `src/voice_agent/app.py:669-711`, `src/voice_agent/app.py:758-796`). O OpenCall centraliza essa validação em `src/opencall_engine/providers/twilio.py:261-289` e a aplica nos callbacks.
3. No backend, o detalhe da chamada valida membership, mas transcript, recording e tool logs consultam apenas `call_id`, sem repetir o escopo do tenant (`backend/src/control_plane/api/routers/calls.py:136-237`).
4. As ações start/stop/restart/drain de runtimes aceitam um usuário autenticado sem demonstrar autorização pelo estabelecimento ou papel do usuário (`backend/src/control_plane/api/routers/runtimes.py:126-277`).
5. `decode_access_token` valida assinatura/expiração, mas não exige `type == "access"`; um refresh token assinado pode atravessar essa função (`backend/src/control_plane/auth/jwt.py:70-80`).
6. O fluxo SSE final usa ticket opaco one-time em vez de JWT em URL; o risco restante é o broker/tickets in-memory single-process.

### Persistência, banco e control-plane

O v5 possui duas histórias de dados que ainda não formam uma plataforma única:

- O runtime usa Supabase diretamente para CRM/tools e mantém o lifecycle ativo em `AppState` (`src/voice_agent/app.py:185-263`). Sem configuração, `utils/db.py` troca silenciosamente para um Supabase stub in-memory (`src/voice_agent/utils/db.py:372-390`).
- O control-plane possui modelos SQLAlchemy próprios para usuários, estabelecimentos, agentes, chamadas, eventos, transcrições, gravações, campanhas e integrações (`backend/src/control_plane/db/models/`), mas `backend/src/control_plane/migrations/versions/` contém apenas `.gitkeep`. O Compose não executa uma etapa Alembic antes de iniciar a API.
- O worker importa `AsyncSessionLocal`, símbolo inexistente em `db/session.py`, que só expõe `_async_session_factory` e `get_session` (`backend/src/control_plane/workers/worker.py:13`, `backend/src/control_plane/db/session.py:14-66`). Mesmo após esse reparo, o loop de campanhas apenas registra que “would call lead”.
- O runtime manager cria containers esperando `APP_PORT=8080` e mapeia `8080/tcp`, mas a imagem do runtime escuta em 8000 e não consome `APP_PORT` (`backend/src/control_plane/services/runtime_manager.py:59-100`, `Dockerfile:30-42`).
- A API e o runtime não compartilham hoje um protocolo persistente e testado para `call_started`, transcrição, tool logs, recording e `call_ended`. O endpoint de ingest existe, mas não comprova o fluxo ponta a ponta.

### Ferramentas conversacionais

O catálogo de ferramentas é amplo, mas a governança ainda é prototípica:

- Aproximadamente 63 ferramentas de um backend são expostas de uma vez; `ESSENTIAL_TOOL_NAMES` existe, mas não é usado. Isso adiciona cerca de 9 mil tokens de schemas a cada prefill segundo a auditoria estática local (`TOOLSET_AUDIT.md:24-31`).
- Os dois módulos WhatsApp são importados e registram oito nomes iguais; o último registro vence (`TOOLSET_AUDIT.md:1128-1138`).
- Não há validação de resultado, timeout, rate limit por ferramenta nem filtro por organização (`TOOLSET_AUDIT.md:1116-1126`).
- O harness dedicado está desconectado da implementação atual: ainda importa `voice_agent_v4` e, ignorando a validação de schema, chama handlers com `**kwargs` enquanto o adapter Pipecat atual espera `FunctionCallParams` (`tool_tests/tool_validator.py:10-12`, `tool_tests/harness/context.py:99`, `src/voice_agent/tools/__init__.py:75`).

### Infraestrutura e operabilidade

- O `Dockerfile` raiz executa `pip install .` depois de copiar apenas `pyproject.toml`, antes de copiar o package `src` e o README (`Dockerfile:18-28`). O Dockerfile do backend também não copia o README referenciado pelo pacote antes do install (`backend/Dockerfile:16-21`). São fortes candidatos a falha de build, mas os builds Docker não foram executados nesta rodada.
- O target `make type` referencia módulos e diretórios legados que não existem mais (`Makefile:31-32`).
- Runtime, control-plane, Supabase e frontend possuem stacks/entradas separadas; não existe um Compose único que suba e valide o produto completo.
- `/readyz` do runtime confere apenas presença de configurações e `/readyz` do backend sempre responde ready (`src/voice_agent/app.py:281-303`, `backend/src/control_plane/app.py:75-78`).
- A configuração de monitoramento contém alertas herdados de `voice_agent_v4` e métricas que o endpoint atual não exporta; o histograma de TTFA está definido mas não é alimentado (`monitoring/prometheus/alerts.yml:2`, `LATENCY_AUDIT.md:727-733`).

## Mocks, placeholders e ausências mais importantes no snapshot historico

1. Backend outbound histórico foi substituído no P0/P1 local por reserva durável e adapter fake/http/disabled; o caminho live ainda precisa evidência Twilio/OpenCall.
2. Handoff não transfere chamada na Twilio/OpenCall em P0/P1; permanece fail-closed até capability real.
3. Campaign dialer não é caminho de lançamento; permanece desabilitado/fail-closed até queue/idempotency/schedule/cancel reais.
4. Password reset está incompleto: token não é armazenado/enviado e reset retorna 501 (`backend/src/control_plane/api/routers/auth.py:119-143`).
5. Readiness/staging foram melhorados no P0/P1 local; dashboards, alertas e rollback live ainda precisam evidência antes de produção.
6. Frontend dashboard respeita `VITE_ENABLE_MOCK_DATA` e desliga fetch/SSE quando mock está ativo (`frontend/frontend-mookup/src/pages/dashboard/Dashboard.tsx:31-41`).
7. Frontend knowledge assume provider futuro (`frontend/frontend-mookup/src/pages/agents/AgentKnowledge.tsx:15-18`).
8. Frontend MCP simula comandos localmente (`frontend/frontend-mookup/src/pages/settings/SettingsMCP.tsx:66-93`).
9. Tool weather é demonstração com dados mock (`src/voice_agent/tools/weather.py:1-62`).
10. WhatsApp voice util é stub com `NotImplementedError` (`src/voice_agent/services/whatsapp_voice.py:31-45`).
11. WhatsApp Calling/WebRTC é uma base parcial: o envio de áudio ao peer contém `pass`, portanto não há comprovação ponta a ponta (`src/voice_agent/transports/whatsapp_webrtc.py:247-252`).
12. A busca de knowledge é textual via `ilike`; `use_hybrid` é aceito por compatibilidade, mas não executa RAG, e ausência de provider/configuração vira resposta normalizada de “não configurado” (`src/voice_agent/tools/crm_knowledge.py:18-88`).
13. Integrações backend de email, calendário e WhatsApp retornam IDs/sucessos fabricados em vez de chamar providers (`backend/src/control_plane/services/integration_service.py:168-220`).
14. Convites de usuário e reset de senha não completam envio/armazenamento/validação (`backend/src/control_plane/api/routers/users.py:129`, `backend/src/control_plane/api/routers/auth.py:107-143`).

## Validação historica superseded

A validacao executada no primeiro snapshot historico foi substituida pela
evidencia local final de P0/P1. Use os numeros abaixo e o relatorio
`docs/certification/p0-p1-implementation-report.md` para qualquer decisao atual:

- Root runtime/tool governance: 230 testes passaram; 5 warnings.
- Backend/control-plane: 138 testes passaram; 2 warnings; backend Ruff passa.
- Frontend ativo: `tsc --noEmit`, 2 testes SSE static, build e `npm audit`
  passaram; o build ainda emite warning de chunk de 685.94 kB.
- OpenCall: 826 testes passaram; 2 warnings; Ruff passa em `src`;
  basedpyright P0 scoped passa com 0 errors/warnings.
- Backend e OpenCall: Alembic em PostgreSQL 16 limpo passou por
  `upgrade head` incluindo OpenCall head `0011`, downgrade da ultima migration aplicavel e novo
  `upgrade head`.

Essas suites nao equivalem a certificacao live. OpenCall continua sem status
`production-core` ate haver evidencia datada de Twilio live, browser smoke,
soak/SLO, rollback, promocao de imagens e observacao live do caminho de
recuperacao localmente testado para o caso em que o provider aceita a chamada
mas o engine nao confirma a persistencia em banco.

Dívida estática restante:

- Root Ruff: 93 source issues.
- Backend mypy: 115 erros em 22 arquivos.
- OpenCall `ruff check src tests --statistics`: 67 debitos (62 `E402`,
  4 `F841`, 1 `F541`).

## Limites historicos do OpenCall: o que não deve ser interpretado como avanço pronto para migração

O OpenCall deliberadamente não implementa WhatsApp, RAG, frontend/dashboard, RBAC/tenancy, CRM/calendário, campanhas ou runtime tools via MCP (`README.md:286-302`). Portanto:

- Não é substituto funcional integral do v5.
- Não se deve copiar seu schema inteiro em paralelo aos modelos do control-plane; isso criaria duas fontes de verdade para chamadas.
- Profiles e adapters não devem ser anunciados como multi-provider pronto: só Twilio está ligado ao call path v1 e nenhum adapter tem certificação `production-core`.
- O trabalho atual de OmniVoice/local speech está em uma worktree OpenCall também suja e deve permanecer fora do P0 até haver requisito e certificação próprios.
- O que vale portar primeiro são contratos e propriedades: lifecycle, integridade de callbacks, persistência/idempotência, segurança, readiness, privacidade, fake/local e testes.

## Estado historico dos worktrees analisados

Esta análise descreve snapshots locais não consolidados:

- `voice-agent-v5`: 130 arquivos tracked alterados no início da auditoria, aproximadamente 502 inserções e 40.350 remoções, principalmente pela remoção em andamento do RAG/RAG2/triple-hybrid. Há também arquivos untracked, incluindo os artefatos desta migração.
- OpenCall: 23 arquivos tracked alterados, aproximadamente 973 inserções e 396 remoções, concentrados no trabalho de OmniVoice/local speech.

Antes de qualquer migração estrutural, essas duas linhas de desenvolvimento precisam de baselines separados e revisáveis. Misturar a consolidação da remoção do RAG, hardening do runtime, reparo do backend e migração OpenCall num único commit tornaria regressões difíceis de isolar.

## Anexo historico: síntese do frontend ativo

O frontend ativo está em `frontend/frontend-mookup`. Ele é um mockup React/Vite de alta fidelidade, não apenas wireframe. Existe `package.json`, scripts de `dev/build/preview` e dependências modernas (`frontend/frontend-mookup/package.json:1-28`). A navegação cobre as áreas centrais do SaaS: dashboard, establishments, agents, calls, leads, reports, settings e help (`frontend/frontend-mookup/src/App.tsx:35-94`).

### Fluxo de dados e contratos

| Área frontend | Estado | Evidência |
| --- | --- | --- |
| Config/API base | API base real via `VITE_API_BASE_URL` com fallback local; versão `/api/v1`; flag `VITE_ENABLE_MOCK_DATA` | `frontend/frontend-mookup/src/config.ts:5-25` |
| Cliente HTTP | Implementa localStorage tokens, refresh token, retry após 401, headers Bearer e evento global de logout | `frontend/frontend-mookup/src/api/client.ts:26-177` |
| Auth context | Carrega usuário ao montar, persiste estabelecimento atual, integra logout global e as rotas principais exigem autenticação | `frontend/frontend-mookup/src/contexts/AuthContext.tsx`, `frontend/frontend-mookup/src/App.tsx` |
| Auth service | Chama `/auth/login`, `/auth/register`, `/auth/forgot-password`, `/auth/reset-password`, `/auth/refresh`, mas backend reset password retorna 501 | `frontend/frontend-mookup/src/api/services/auth.ts:19-88`, `backend/src/control_plane/api/routers/auth.py:132-143` |
| Dashboard service | Contrato declarado para endpoints que podem estar ausentes até o control-plane crescer | `frontend/frontend-mookup/src/api/services/dashboard.ts:1-84` |
| API keys service | Contrato declarado para endpoints que podem estar ausentes | `frontend/frontend-mookup/src/api/services/apiKeys.ts:1-55` |
| SSE frontend | Cria `EventSource` com ticket opaco one-time, não com JWT em URL | `frontend/frontend-mookup/src/api/hooks/useSSE.ts` |
| SSE backend | Emite/consome ticket SSE tenant-scoped; broker/tickets ainda são in-memory single-process | `backend/src/control_plane/events/sse.py` |

### Mock, placeholder e contrato futuro

| Tela/serviço | Classificação | Evidência |
| --- | --- | --- |
| Dashboard | Híbrido: hooks reais montados, mas em mock mode não buscam API nem SSE | `frontend/frontend-mookup/src/pages/dashboard/Dashboard.tsx:31-41` |
| Dashboard recent calls | Placeholder de estabelecimento/tier ao mapear dados reais | `frontend/frontend-mookup/src/pages/dashboard/Dashboard.tsx:49-59` |
| Establishments list | Híbrido com fallback mock; CNPJ usa slug como placeholder | `frontend/frontend-mookup/src/pages/establishments/EstablishmentsList.tsx:17-31` |
| Agent knowledge | Mock explícito para provider externo futuro | `frontend/frontend-mookup/src/pages/agents/AgentKnowledge.tsx:5-18` |
| Settings MCP | Simula execução com `setTimeout`; knowledge handoff não tem provider conectado | `frontend/frontend-mookup/src/pages/settings/SettingsMCP.tsx:66-93` |
| Feature previews | Conteúdo de preview e badges mock/futuro | `frontend/frontend-mookup/src/components/FeaturePreviewVisuals.tsx:684-700` |
| Leads import | Validação simulada | `frontend/frontend-mookup/src/pages/leads/LeadsImport.tsx:87` |

### Verificação frontend

| Comando | Resultado | Interpretação |
| --- | --- | --- |
| `npm run build` | Passou com warning de chunk de 685.94 kB | O app empacota e renderiza em build Vite, mas há dívida de bundle |
| `npm exec tsc -- --noEmit` | Passou | Typecheck local do frontend ativo esta verde neste checkpoint |
| `npm run test:sse` | Passou: 2 testes SSE static | Ticket SSE opaco e fluxo estatico de SSE estao cobertos localmente |
| `npm audit` | Passou: 0 vulnerabilidades | Evidencia de auditoria local do npm; nao substitui revisao de supply chain/release |

Conclusão do frontend: maturidade visual alta, maturidade de integração média.
O frontend ativo ja tem typecheck/build/audit locais e removeu promessas falsas
da jornada Calls, mas nao deve ser tratado como cliente validado de produção
ate passar por browser smoke autenticado, configuracao no-mock e evidencia de
rotas suportadas contra backend real.

## Backlog recomendado no snapshot historico

### P0 - desbloqueia decisão de arquitetura e produção

1. Definir boundary: `voice-agent-v5` backend/control-plane chama o runtime raiz, ou OpenCall vira call-engine separado consumido pelo backend. Minha recomendação técnica é manter `voice-agent-v5` como produto e extrair/usar OpenCall como referência de engine, não colar tudo no runtime raiz.
2. Integrar backend outbound call com chamada real: delegar para runtime/OpenCall ou portar provider de OpenCall para uma camada explícita de telephony.
3. Adicionar validação de assinatura Twilio nos webhooks do runtime e backend, com modo dev/test configurável.
4. Persistir lifecycle/eventos/transcrição/gravação via backend ingest; hoje o runtime ainda depende de sessão em memória para parte operacional.
5. Corrigir setup do backend: instalar/declarar `email-validator`, rodar pytest e iniciar uma limpeza ruff em lotes pequenos.

### P1 - transforma mockup em produto integrado

1. Contratos frontend/backend: alinhar shapes de dashboard, calls, agents, SSE, auth refresh e paginação; criar contract tests.
2. Conectar runtime -> backend ingest para `call_started`, `call_ended`, transcript, tool logs, recording e lifecycle/AMD.
3. Migrar readiness real do OpenCall para backend/control-plane e runtime.
4. Introduzir seam de `ConversationAgent`/fake runtime inspirado no OpenCall para testar conversas sem Twilio/Pipecat real.
5. Separar “knowledge textual lookup” de “RAG externo futuro” na UI, para não vender funcionalidade ausente.

### P2 - robustez operacional

1. Portar debug bundle sanitizado, retenção/privacidade e redaction patterns do OpenCall.
2. Portar métricas de latência e capability/profile matrix se a plataforma for multi-provider.
3. Avaliar MCP/control API do OpenCall apenas se houver demanda real de controle externo por ferramentas.
4. Reduzir bundle frontend e adicionar testes de UI críticos.
5. Criar CI com lint/test/build para root, backend e frontend.

## Decisão técnica sugerida no snapshot historico

O próximo rumo mais pragmático é tratar o `voice-agent-v5` como produto principal e o OpenCall como fonte de hardening de call-engine. A primeira migração já feita nesta rodada foi propositalmente pequena e testável. A próxima entrega deveria fechar um vertical slice real:

1. Backend cria chamada real.
2. Runtime recebe webhooks assinados.
3. Runtime emite ingest para backend.
4. Frontend mostra a chamada real via API/SSE.
5. Testes cobrem o fluxo sem credenciais reais usando fake provider/conversation agent.

Esse vertical slice elimina a maior incerteza atual: hoje há muito código funcional isolado, mas o produto completo ainda não está comprovado ponta a ponta.
