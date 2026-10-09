# Resultado da adequação local — 2026-10-08

Estado: **ambiente local operacional; todos os alvos executados e registrados,
com falhas remanescentes identificadas**. Registro de 2026-10-08.
Não houve chamadas reais, conexão com provedores, publicação ou mudança de remoto.

## Implementado

- Backups privados e verificados dos dois repositórios, com Git, alterações,
  arquivos não rastreados, dados e configurações; SHA-256 registrado.
- Ambientes antigos preservados fora dos checkouts; ambientes novos da raiz,
  backend e OpenCall instalados com uv 0.8.3 e os locks existentes.
- Python 3.13.5 na raiz; Python 3.12.11 no backend e engine; Python do OS mantido.
- Frontend reinstalado com npm ci. Manifests e locks dos dois projetos estão
  byte a byte iguais aos arquivos anteriores à adequação.
- Playwright 1.64.0 e Chromium 156.0.8078.4 instalados fora do frontend;
  lançamento headless confirmado.
- Docker Engine 29.9.0, Compose 5.6.0 e Buildx 0.38.0 instalados pelo repositório
  oficial do Docker; GNU Make 4.4.1 disponível após instalar build-essential.
  `util-linux-extra` fornece `sg` para usar o grupo Docker sem refazer a sessão.
- Contexto Docker restaurado para `default`. O `credsStore: desktop` herdado
  foi removido após salvar a configuração em
  `backups/20261008T124927Z/docker-config-before.json`, sob o diretório privado
  de adequação. Nenhuma credencial dessa configuração é reproduzida aqui.
- Configurações locais independentes, tokens novos combinados entre serviços,
  credenciais externas removidas da configuração ativa e preservadas no backup.
- Compose dos dois PostgreSQL e Redis, com volumes próprios, healthchecks e
  publicações apenas em loopback, validado e iniciado. Senhas e URLs locais
  correspondentes conferidas sem imprimir segredos.
- Migrations aplicadas aos bancos novos: head `4d5e6f7a8b9c` no backend e
  `20260604_0011` no engine. Seed sintético existente executado e verificado.
- Quatro unidades systemd de usuário iniciadas: backend, engine, worker e
  frontend. Backend e engine responderam HTTP 200 em `/healthz` e `/readyz`;
  frontend disponível em `http://localhost:5173`.
- As quatro unidades estão `enabled` e `active`, e Docker está habilitado.
  O autostart das aplicações foi configurado para os próximos logins. Foi
  executado o reinício de serviços e containers; não houve reinício do OS.
- Smoke do navegador contra essas aplicações concluído, incluindo o engine
  HTTP em modo fictício e o histórico persistido no PostgreSQL do backend.
- Callback automático do engine, entrega via Redis entre processos e
  persistência dos dois PostgreSQL e do Redis após reinício verificados.
- Caminhos do editor, variáveis de verificação e PATH do uv ajustados.
- Cadastros de worktrees ausentes removidos após backup, nos dois repositórios.

## Verificações executadas

| Verificação | Resultado |
| --- | --- |
| release-inputs | PASS: locks atuais e manifests npm coerentes |
| Raiz | PASS após instalação: 2100 passaram, 10 ignorados; gate saiu com código 0 |
| Backend | 1470 passaram, 303 ignorados, 1 falha funcional |
| Ruff raiz/backend | PASS |
| Mypy backend | PASS: 107 arquivos |
| Mypy raiz | FAIL: 26 erros em 6 arquivos |
| Frontend | 73 passaram, 1 timeout no simulador |
| TypeScript | PASS |
| Build Vite | PASS |
| Validador de ferramentas | PASS |
| Manifests dos contratos v1/v2 | PASS |
| OpenCall | 1234 passaram, 4 falharam após isolamento dos callbacks; código 1 |
| Integração Docker | Proxy: 3 passaram; produto/engine: 23 passaram; PostgreSQL: 565 passaram e 2 falharam; gate código 1 |
| Redis, eventos, API keys e login | Complemento da integração: 45 passaram; código 0 |
| Imagens de release | PASS: 3 passaram; gate saiu com código 0 |
| Serviços locais | Backend e engine: `/healthz` e `/readyz` HTTP 200 |
| Smoke das aplicações locais | PASS: login/recarga, nove telas, simulação textual fictícia e leitura independente no engine HTTP |
| Eventos, Redis e persistência após reinício | PASS: callback automático, EventBroker em outro processo, dois PostgreSQL e Redis AOF; `local-persistence.json` |
| Autostart | Quatro unidades de usuário enabled+active e Docker enabled; boot/login completo não exercitado |

Os 303 skips do backend correspondem às condições das suítes, incluindo os
testes de integração opt-in; não são aceitação dessas integrações.

Na primeira execução, parte dos testes herdou Redis/engine da configuração
de desenvolvimento. O helper agora isola os testes ordinários com engine
fictício e Redis em memória. Definições vazias de credenciais foram retiradas
do arquivo da raiz para não sobrescrever fixtures de testes que carregam
dotenv explicitamente. Essas falhas iniciais não compõem os totais finais.

O isolamento também foi ampliado para OpenCall: `verify` agora zera
`CONTROL_PLANE_INGEST_URL`, `CONTROL_PLANE_SERVICE_TOKEN`,
`CONTROL_PLANE_TOOL_GATEWAY_BASE_URL` e `CONTROL_PLANE_TOOL_GATEWAY_TOKEN`.
Instâncias de teste deixam de herdar os destinos de callback/ferramentas do
`.env` do engine, evitando efeitos sobre o ambiente de demonstração em execução.
O teste do dispatcher passou após esse isolamento, inclusive na suíte completa;
a tabela registra a execução final e o log anterior permanece preservado.

Esses resultados não significam que a suíte completa está verde. As suítes
de backend, frontend e análise estática não foram reclassificadas pelo sucesso
do smoke. O antigo erro de ausência de `make` em
`test_make_type_checks_all_root_production_python_and_propagates_failure` foi
resolvido pela instalação; a nova execução completa da raiz passou.

Falhas conhecidas desde a verificação anterior à instalação de sistema:

- Backend: `test_outbound_requires_published_agent_version_and_sends_prompt`;
  o teste espera o prompt publicado em `command.objective`, mas recebe `None`.
  O código atual envia prompt e hash nos metadados e define `objective=None`;
  o teste mais recente em `test_simulation_model_tool_cycle.py` confirma esse
  contrato. O teste antigo precisa ser alinhado ao comportamento escolhido.
- Frontend: `simulationDurability.browser.test.mjs`, timeout em `sendTextTurn`
  ao recuperar uma interação pendente; reproduzido após isolamento de Redis.
  A análise de `AgentTest.tsx` identificou que `recoverPendingTurn` não limpa
  `simulationBlocked` após recuperar um turno concluído. O botão permanece
  bloqueado; o problema foi reproduzido isolando o callback atual, sem depender
  de Chromium. A correção do produto fica separada desta adequação.
- Mypy raiz: ferramentas, captura STT, Cartesia STT, continuação, pós-chamada
  e bot: 26 erros em 6 arquivos, dentre 138 fontes verificados. Os arquivos são
  `src/voice_agent/tools/server.py`, `src/voice_agent/processors/stt_input_capture.py`,
  `src/voice_agent/services/cartesia_stt.py`,
  `src/voice_agent/processors/call_continuation.py`,
  `src/voice_agent/services/post_call.py` e `src/voice_agent/bot.py`.
  Os seis foram comparados ao backup e permanecem inalterados; o mypy do backend
  passou separadamente, verificando 107 arquivos.
- OpenCall: `test_format_date_all_formats_via_executor` espera sucesso para um
  formato inválido, mas recebe failure; e `test_selected_feature_matrix_has_behavioral_proof_for_every_row`
  aponta ausência de uma prova de teste referenciada pela matriz.

Com Docker disponível, os 258 erros anteriores de preparação desapareceram.
A primeira execução teve 1233 aprovados e 5 falhas, preservadas em
`verification/opencall-before-callback-isolation.log`. Uma delas, no dispatcher,
resultava do callback herdado do `.env`; passou após o isolamento no helper.
A execução final teve 1234 aprovados e quatro falhas:

- Formato de data inválido: o teste antigo espera sucesso; a validação atual
  rejeita os argumentos antes da execução, como os testes de argumentos exigem.
- Matriz de paridade: referência a um teste removido que esperava silenciar
  mídia/DTMF; o teste atual verifica a preservação desses eventos.
- `test_inbound_mcp_e2e`: a fixture `FakeCallProvider` não implementa `end_call`,
  agora exigido pela terminação; MCP traduz a rejeição para HTTP 502. Esse teste
  já usa `Settings(_env_file=None)`, portanto não depende das credenciais locais.
- `test_end_call_cancels_active_call_via_executor`: cria chamada Twilio sem
  injetar provedor fictício de terminação. O serviço retorna
  `termination_provider_unconfigured`; os testes atuais de terminação injetam
  `FakeTerminationProvider` explicitamente. Nenhuma credencial real foi adicionada
  para satisfazer a fixture antiga.

Essas fontes e fixtures não foram modificadas pela adequação.

Na integração PostgreSQL, dois testes de recuperação de simulação falharam:

- `test_postgres_late_turn_finalization_keeps_active_turn_fence` espera
  `pending`, mas recebe `uncertain`. O código atual expira o turno ao perder
  o controle da execução; o teste SQLite correspondente já exige essa expiração.
- `test_postgres_final_commit_db_down_recovers_missing_audit_link_on_readback`
  espera resultados de ferramenta sem `tool_call_id`, mas a serialização atual
  inclui `tool_call_id: null`.

A execução chegou às asserções de conteúdo após criar os bancos e aplicar as
migrations. O gate interrompeu antes do último bloco Redis; esse bloco foi
executado separadamente e passou com 45 testes. Os logs são `integration.log`
e `integration-redis.log`; o sucesso complementar não altera o código 1 do gate.
Os nove arquivos de fonte e testes envolvidos na análise foram comparados ao
backup anterior: todos idênticos, conforme `verification/triage-source-comparison.json`.

Fontes de produto, APIs, contratos e modelos não foram alterados para mascarar
essas falhas. O smoke amplo do frontend contra sua API isolada passou, mas usa
SQLite e engine falso interno. O novo smoke descrito abaixo verifica
separadamente o fluxo com os serviços persistentes deste computador.

## Smoke das aplicações persistentes

A execução aprovada está em
`verification/local-smoke-2026-10-08T23-55-14-081Z/result.json`, acompanhada de
12 screenshots. O diretório tem permissão 0700 e os arquivos 0600; tokens,
JWTs, senhas e parâmetros de tickets não são persistidos nas evidências.

- Login pela UI, `/auth/me` e recarga mantiveram a sessão do tenant de demonstração.
- Leads, agentes, configuração do agente, histórico e detalhe de chamada,
  campanhas, handoffs, integrações e relatórios carregaram dados do backend.
- A UI enviou uma simulação com `provider_mode=fake` e
  `allow_live_provider=false`; o turno respondeu pelo engine HTTP.
- Uma consulta autenticada independente ao engine confirmou o mesmo turno
  concluído, resposta correspondente e `runtime_mode=fake`.
- O histórico do backend preservou o turno; recarregar a UI recuperou o
  histórico sem outro POST de simulação ou de turno.
- A execução final não registrou erro HTTP nem exceção JavaScript. Google Fonts
  e uma imagem Unsplash foram bloqueados pelo smoke para impedir acesso externo;
  os avisos de console correspondem a esse bloqueio deliberado.

A primeira execução, em `verification/local-smoke-2026-10-08T23-53-52-268Z/`,
autenticou corretamente, mas a importação dinâmica de `Dashboard.tsx` falhou e
a tela exibiu “Page failed to load”. O módulo respondeu HTTP 200 na consulta
seguinte e a segunda execução passou. Somente os diagnósticos do script privado
foram ampliados entre as execuções; nenhuma fonte ou configuração da aplicação
foi alterada. Essa ocorrência inicial permanece registrada como observação
transitória, sem causa confirmada.

O engine mantém as sessões de simulação em memória. Portanto o sucesso acima
não comprova continuação da conversa após reiniciar o engine. Eventos e
persistência dos bancos foram verificados separadamente, conforme abaixo.

## Eventos e persistência após reinício

`verification/local-persistence.json` terminou com `status: passed` e cinco
verificações aprovadas:

- Uma chamada fictícia criada pelo fluxo backend → engine produziu o callback
  automático `call.created` para o backend. Um EventBroker em outro processo
  recebeu o evento via Redis, confirmando a comunicação entre processos.
- Antes do reinício, acesso sem token foi rejeitado, os registros de chamada e
  evento estavam nos dois PostgreSQL, e o histórico textual da simulação estava
  acessível no backend.
- `bash scripts/local-dev.sh restart` reiniciou aplicações e containers.
  Uma chave Redis persistida com AOF sobreviveu ao reinício do container.
- Após o reinício, as mesmas verificações de autenticação e leitura dos
  registros de chamada/evento nos dois bancos e do histórico textual do backend
  passaram novamente.
- A consulta à API confirmou a campanha de demonstração em `paused`, com
  `CAMPAIGN_DIALER_ENABLED=false`; evidência em `verification/local-campaigns.json`.

Essa evidência cobre reinício dos serviços e containers e persistência de dados.
Ela não demonstra recuperação da memória de conversa do engine: as sessões
de simulação em memória não sobrevivem ao reinício, embora o histórico gravado
no backend continue disponível. O sistema operacional não foi reiniciado;
as quatro unidades habilitadas para login e Docker habilitado configuram o
autostart, sem comprovar um ciclo completo de boot/login.

## Pendências identificadas

A instalação não está mais bloqueada por sudo. Todos os alvos pedidos foram
executados, incluindo os complementos necessários após interrupções dos gates.
Permanecem as falhas de backend, frontend, análise estática, OpenCall e expectativas
da integração PostgreSQL descritas acima. Corrigir essas divergências de produto
e testes é trabalho separado; não foi feita alteração de API, contrato ou modelo
para obter uma aprovação artificial.

## Evidências e operação

- Guia: [LOCAL_ENVIRONMENT.md](LOCAL_ENVIRONMENT.md).
- Backup: `/home/matheus/.local/share/voice-agent-dev/backups/20261008T124927Z`.
- Logs e códigos de saída: `/home/matheus/.local/share/voice-agent-dev/verification`.
- Eventos e persistência: `verification/local-persistence.json`, aprovado.
- Instalação e logs de dependências: `/home/matheus/.local/share/voice-agent-dev/setup`.

Instalação, uso local, entrega de eventos e persistência após reinício foram
demonstrados. O ambiente não está totalmente validado porque a suíte completa
ainda apresenta as falhas registradas.
Supabase, integrações externas, áudio e certificação de chamadas continuam
fora desta etapa, conforme o escopo escolhido.
