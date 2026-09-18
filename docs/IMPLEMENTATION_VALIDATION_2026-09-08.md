# Validação de implementação — 2026-09-08

Este relatório consolida a evidência local disponível para a rodada de conclusão do Triple-Hybrid RAG em 2026-09-08. Ele registra o que foi validado, o que continua pendente e quais lacunas de implementação ainda aparecem na matriz gerada. O relatório não promove status no catálogo e não declara os 166 recursos como concluídos.

## Conclusão honesta

O escopo aprovado continua sendo os 166 recursos não excluídos de `docs/FEATURE_LEDGER.md`. Os IDs 74 e 130 permanecem excluídos.

A evidência atual prova que várias superfícies públicas, grupos amplos de testes, operações browser, persistência isolada e integrações específicas funcionaram nos snapshots citados. Ela não prova aceite feature-by-feature dos 166 IDs. A matriz regenerada no freeze final continua registrando `validation_state: pending` para os 166 registros até que cada feature receba aceite nativo por evidência. Isso é esperado: a matriz empacotada é inventário estático/context-free, enquanto provas tenant-specific em PostgreSQL, browser ou wheel precisam ser vinculadas por `feature_acceptance` antes de promoção.

Aceite final por recurso exige binding explícito de capability, tenant, configuração, modelo, corpus, schema revision, code revision, interfaces declaradas, casos válidos e inválidos, tenant A/B, flag desligada, dependência indisponível quando aplicável, persistência/restart quando aplicável e gate/evidência específica. `docs/FEATURE_ACCEPTANCE.md` documenta esse contrato. Um recurso pode estar implementado e continuar gated.

## Snapshot amplo atual

Evidência principal: `.sisyphus/evidence/completion-final-20260908/summary.log`.

- Timestamp do snapshot: `2026-09-08T05:41-03:00`.
- Git HEAD registrado: `42311ba3c9a9ab166ae12f0e9953d915043d1d75`.
- Arquivos Python considerados no hash local: `3917`.
- Hash agregado dos arquivos Python: `c72693583655a50c9fcb87efcda88c2d6f4980e48b2089ae6b2a6a9912495c24`.
- Observação: esse hash é evidência local de snapshot. Para gates e aceite final, usar os bindings nativos de produção `code_revision()` e `schema_revision()`.

Logs do snapshot:

- `.sisyphus/evidence/completion-final-20260908/versions-sourcehash.log`
- `.sisyphus/evidence/completion-final-20260908/all-safe.log`
- `.sisyphus/evidence/completion-final-20260908/dashboard.log`
- `.sisyphus/evidence/completion-final-20260908/security-marker.log`
- `.sisyphus/evidence/completion-final-20260908/ruff-check-src-dashboard-backend.log`
- `.sisyphus/evidence/completion-final-20260908/ruff-format-check-src-dashboard-backend.log`
- `.sisyphus/evidence/completion-final-20260908/mypy-src-dashboard-backend.log`
- `.sisyphus/evidence/completion-final-20260908/openapi-check.log`
- `.sisyphus/evidence/completion-final-20260908/openapi-v1-projection.json`

| Verificação | Resultado | Evidência |
| --- | ---: | --- |
| Grupo `all-safe`, rede bloqueada | `3309 passed`, `30 skipped`, `330 deselected` em `133.37s` | `.sisyphus/evidence/completion-final-20260908/all-safe.log` |
| Grupo `dashboard`, rede bloqueada | `385 passed`, `16 skipped` em `54.58s` | `.sisyphus/evidence/completion-final-20260908/dashboard.log` |
| Segurança explícita `pytest -m security --block-network` | `64 passed`, `2 skipped`, `3604 deselected` em `5.58s` | `.sisyphus/evidence/completion-final-20260908/security-marker.log` |
| Ruff check em `src dashboard/backend` | passou | `.sisyphus/evidence/completion-final-20260908/ruff-check-src-dashboard-backend.log` |
| Ruff format check em `src dashboard/backend` | `311 files already formatted` | `.sisyphus/evidence/completion-final-20260908/ruff-format-check-src-dashboard-backend.log` |
| Mypy em `src dashboard/backend` | `Success: no issues found in 311 source files` | `.sisyphus/evidence/completion-final-20260908/mypy-src-dashboard-backend.log` |
| OpenAPI v1 export/check | `OpenAPI v1 contract check passed` | `.sisyphus/evidence/completion-final-20260908/openapi-check.log` |

O projection OpenAPI exportado tem `251524` bytes e SHA-256 `b987e297c1852db06eecc0b9cc0012476e31589aab241c1d6981e424795f5db1`.

## Migrações, PostgreSQL sintético, RLS e estado durável

As migrações nativas versionadas presentes são `V001` a `V013` em `database/migrations/`. A sequência inclui:

- `V003__tenant_isolation.sql`, com políticas de isolamento por tenant e role runtime sem `BYPASSRLS`.
- `V007__authentication_session_lookup.sql`, mantendo lookup de sessão autenticada separado da proteção de conteúdo.
- `V010__langgraph_checkpoints.sql`, com checkpointing LangGraph em schema explícito e RLS por tenant.
- `V011__identity_administration_role.sql`, separando mutações de identidade da role runtime.
- `V012__retrieval_source_metadata.sql`, para metadados de fonte no caminho de recuperação.
- `V013__rate_limit_buckets.sql`, com buckets duráveis de rate limit tenant-scoped, índices e RLS/`FORCE ROW LEVEL SECURITY`.

A trilha coordenada em `docs/FEATURE_COMPLETION_TRACKING.md` registra checks isolados de PostgreSQL cobrindo histórico/checksum, lock de execução, transação por migração, RLS de runtime, negação cross-tenant, ausência de contexto, reutilização de conexão, rejeição de admin indevido, falha/retomada, concorrência e identificadores textuais legados. O ambiente PostgreSQL usado nessas provas foi sintético e isolado em localhost na porta `55439`; credenciais não são reproduzidas neste relatório.

Caminhos relevantes:

- `database/migrations/`
- `docs/DATABASE_MIGRATIONS.md`
- `tests/test_database_migrations.py`
- `tests/test_migration_runner_live.py`
- `tests/test_evaluation_gate_repository_live.py`
- `tests/test_provenance_live.py`
- `dashboard/backend/tests/test_ingestion_review_queue_api.py`
- `dashboard/backend/tests/test_fact_review_runtime.py`

Essas provas não autorizam tocar o PostgreSQL original, rodar migração destrutiva ou declarar instalação empacotada final.

## Frontend e dashboard

A validação Python final cobriu `dashboard/backend` pelo grupo `dashboard`, Ruff e mypy. A lane frontend também tem artefatos verificáveis fora do checkout, já existentes em `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs`:

| Verificação frontend | Resultado observado | Evidência |
| --- | ---: | --- |
| `npm run lint -- --max-warnings=0` | passou, sem saída de erro | `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/frontend-v11-lint-final2.log` |
| `npm run test` | `11` arquivos, `126` testes passados | `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/frontend-v11-unit-final2.log` |
| `npm run build` | passou com Vite, `1128` módulos transformados | `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/frontend-v11-build-final2.log` |
| Playwright E2E não-live | `83 passed`, `1 skipped` | `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/frontend-v11-e2e-non-live-final.log` |

Esses logs substituem os artefatos frontend mais antigos registrados durante a rodada. As provas browser live específicas de Ops/Vault e Analytics continuam registradas nas seções próprias, porque usam backend/frontend reais e dados sintéticos controlados.

## Browser Ops/Vault/MCP/TLS/rate

A prova browser v9 foi executada depois do sinal de backend v9 em `8019` e frontend em `5183`, sem CPU/inferência e sem imprimir credenciais.

Artefatos:

- `.sisyphus/evidence/tool-ops-v9/run-ops-vault-mcp-tls-rate-proof.mjs`
- `.sisyphus/evidence/tool-ops-v9/ops-vault-mcp-tls-rate-events.json`
- `.sisyphus/evidence/tool-ops-v9/ops-vault-mcp-tls-rate-final.png`
- `.sisyphus/evidence/tool-ops-v9/run.log`
- `.sisyphus/evidence/tool-ops-v9/README.md`

Resultado v9:

- Login retornou `200`.
- Página `Operations & Governance` abriu.
- MCP, TLS e rate-limit retornaram `200` para tenant A e tenant B.
- MCP reportou `read_only: true`, `tool_count: 11` e `mutable_tools: []`.
- Rate-limit reportou counters duráveis e escopo `tenant_subject_session_endpoint_ip`.
- Vault governance usou `snapshot_export` com frontmatter válido `tenant_id, source`.
- O checkbox de materialização existiu, foi marcado e permaneceu marcado.
- O relatório fresco foi selecionado por timestamp e retornou `outcome: pass`, `status: pass`, `passed: true`.
- A resposta provou materialização por `materialized.created: true` no run fresco e por `materialized.written: true` no reload.
- O relatório fresco e o reload não continham `missing_agent_schema`.
- Tenant B retornou lista vazia para o histórico de vault do tenant A.

Hashes v9:

- `ops-vault-mcp-tls-rate-events.json`: `26422` bytes, SHA-256 `8f2d8089af93874901a93ba60a2b62c7a57ad5cde2292edeeac15d9551f8a64f`.
- `ops-vault-mcp-tls-rate-final.png`: `946416` bytes, SHA-256 `3982a251e6d3cbf123b29bea6b246e567ee398210f4bc32c2e723aa6e2134904`.
- `run-ops-vault-mcp-tls-rate-proof.mjs`: `12492` bytes, SHA-256 `0d4a6d7ca7b1142c384eeca4f216397af782118b9e8a4183b78387b4ca317231`.

A prova v8 anterior permanece útil como evidência de execução/persistência/isolamento e de um caminho inválido/fail report por `missing_agent_schema`, mas a prova positiva de valid-input é a v9.

## Workforce, agentes e checkpointing LangGraph

A evidência de workforce pós-restart foi verificada em `/mnt/nvme1tb/.thr-completion-tmp-20260907/advanced-live-v8/workforce-summary.json`:

- `source_submit: v8` e `source_reopen_resume: v9 PID174997`.
- `job_id: v8-workforce-mtsghoac`.
- `status: completed`.
- `successful_tasks: 1`.
- `llm_calls: 5`.
- `tool_calls: 4`.
- Reabertura após restart retornou `status: 200`, `job_status: completed`, `results_success: true`.
- Resume após restart retornou `status: 200`, `job_status: completed`, `results_success: true`.
- O resumo preserva `occurrence_ids` em resultados de busca híbrida, sem reproduzir texto privado.

Evidências adicionais coordenadas:

- `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/workforce-checkpoint-wiring.log`: `114 passed`, `1 skipped` em `13.18s`.
- `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/workforce-checkpoint-factory-live.log`: `2 passed` em `0.86s`, cobrindo checkpoint factory live nativa em banco de workflow separado.
- `/mnt/nvme1tb/.thr-completion-tmp-20260907/logs/workforce-checkpoint-mypy.log`: mypy passou em `6` fontes.

Essas provas validam wiring/factory/checkpointing e retomada observada após restart para esse fluxo sintético. Elas não promovem automaticamente os IDs de agentes na matriz gerada, que ainda precisa ser regenerada e aceita por capability.

## Integrações opcionais

A evidência deve ser lida por tipo de prova:

1. Testes offline com SDK ausente ou mock transport provam contrato, erro claro e fail-closed sem rede.
2. Testes com SDK instalado mas transporte sintético provam compatibilidade local sem chamar serviço externo.
3. Provas live opt-in com serviço real e dados sintéticos provam a chamada real daquele provider naquele ambiente.

Evidências disponíveis:

- Jina live opt-in: `.sisyphus/evidence/completion-final-20260908/jina-live-summary.json` registra execução passada contra `api.jina.ai` com entradas sintéticas, incluindo uma chamada de embedding para duas strings e uma chamada de rerank para query/documentos sintéticos. Não contém texto privado e não prova aceite global.
- MCP: a prova browser v9 acima valida status HTTP read-only no dashboard; provas unit/contract adicionais estão em `.sisyphus/evidence/task-37-mcp-regression.txt` e `.sisyphus/evidence/task-35-mcp-tool-contract.txt`.
- LangGraph: a prova nativa live coordenada está nos logs de workforce checkpoint listados acima; `V010__langgraph_checkpoints.sql` é a migração explícita correspondente.
- Workforce multimodal/visual provider: coberto por testes offline no grupo `dashboard`; inferência visual live depende de configuração explícita e não foi executada neste snapshot.

Providers opcionais sem credencial, serviço ou prova live específica continuam pendentes para aquela validação. Mock transport não substitui prova real quando o critério da capability exige serviço real.

## Matriz atual de capacidades e aceite pendente

A matriz regenerada no freeze final em `src/triple_hybrid_rag/resources/feature_implementation_matrix.json` registra:

- Registros: `166`.
- Bindings estáticos de interfaces públicas inventariados: `502`.
- Registros com bindings estáticos completos para as interfaces declaradas: `166`.
- Registros com lacuna estática de interface declarada: `0`.
- Registros com aceite validado: `0`.
- Registros pendentes de aceite: `166`.
- Registros com requisito de estado durável/restart: `64`.
- Registros com dependências runtime: `43`.
- Registros com runtime flag: `16`.

Esses números são bindings estáticos de superfície pública, não prova comportamental de cada interface. A distribuição antiga de `implementation_state` foi omitida aqui porque snapshots anteriores ficaram stale durante a rodada. A aceitação continua pendente até que os artefatos reais sejam importados por capability e validados contra os casos exigidos.

## Matriz stale e pendências de coordenação

A lista antiga de próximas fatias foi removida deste relatório porque snapshots anteriores da matriz ficaram obsoletos durante a rodada. Itens como ingestão table-aware, feeds, graph helpers e calibração Brier não devem ser tratados aqui como ausência factual sem um aceite nativo atualizado por capability.

Pendências concretas deste relatório:

- Importar e vincular as provas reais por capability em `feature_acceptance`, sem promoção automática.
- Reexecutar broad/static se houver mudança posterior ao fingerprint final.
- Gate import/publish/readback para IDs 161/165 estava em progresso separado nesta janela e só deve ser citado como aceito se a prova própria publicar e reler com sucesso.

## Analytics API v11

Após o sinal v11 READY, a prova API/browser preparada em `.sisyphus/evidence/tool-analytics-v11/run-analytics-api-acceptance.mjs` foi executada contra frontend `5183` e backend `8019`, sem CPU/inferência e sem provedores externos. Após o backend v12 READY, o modo `read-existing` releu os mesmos run IDs persistidos sem criar novos runs.

Artefatos:

- `.sisyphus/evidence/tool-analytics-v11/run-analytics-api-acceptance.mjs`
- `.sisyphus/evidence/tool-analytics-v11/run.log`
- `.sisyphus/evidence/tool-analytics-v11/analytics-v11-events.json`
- `.sisyphus/evidence/tool-analytics-v11/analytics-v11-state.json`
- `.sisyphus/evidence/tool-analytics-v11/analytics-v11-final.png`
- `.sisyphus/evidence/tool-analytics-v11/README.md`
- `.sisyphus/evidence/tool-analytics-v12-read-existing/read-existing.log`
- `.sisyphus/evidence/tool-analytics-v12-read-existing/analytics-v12-read-existing-events.json`
- `.sisyphus/evidence/tool-analytics-v12-read-existing/analytics-v12-read-existing-final.png`

Resultado:

- Login browser retornou `200`.
- `/v1/analytics/copula` com `tail: both` retornou `200`, `engine: copula`, `status: ok`, `analytics_run.persisted: true`, `analytics_run.status: completed` e resultado local com ramos `upper` e `lower`.
- Copula inválido com paired samples ausentes retornou `422` com `reason: invalid_copula_input`.
- Leitura de `/v1/analytics/runs/{run_id}` para o copula inválido retornou run persistido `failed` e `response: {}`.
- Causal inválido com `nodes: []` retornou `422` com `reason: invalid_causal_input`.
- Leitura de `/v1/analytics/runs/{run_id}` para o causal inválido retornou run persistido `failed` e `response: {}`.
- Tenant B recebeu `404` ao tentar ler os três run IDs do tenant A.
- Leitura nativa direta no PostgreSQL sintético confirmou três rows no tenant A com statuses `completed`, `failed`, `failed`, e zero rows para os mesmos IDs no tenant B.
- Read-existing v12 releu o run válido como `completed`, os dois inválidos como `failed`, e confirmou `404` para tenant B nos três IDs.

Hashes:

- `analytics-v11-events.json`: `16874` bytes, SHA-256 `327fe9532817e14a1231089345cb8dbb12632529dbf401e9b9743a8d9a1ab1dd`.
- `analytics-v11-final.png`: `132889` bytes, SHA-256 `bfe284a051bba89fae01a28282a117d5ebfeeff1f97d0fddc1852dc7190b3421`.
- `run-analytics-api-acceptance.mjs`: `11979` bytes, SHA-256 `f0325207951f5b4c5ab108bf45c3998e4e17ace6da492ed7e695eb245ba43013`.
- `native-pg-read.log`: SHA-256 `2b485d33ffc349a6fd66f19cb64068b85571291f4c4856015cb82145e6620491`.
- `analytics-v12-read-existing-events.json`: `10784` bytes, SHA-256 `a70996099364a22b7b9ca10e09ed2f4d035b83fc86464c9999c05a8497fc9116`.
- `analytics-v12-read-existing-final.png`: `127991` bytes, SHA-256 `bf63f2263bce6fa0318bb718c850cdf7ebf9c2ee7a8d1bf0710631f7a7429d57`.
- `tool-analytics-v12-read-existing/read-existing.log`: `6357` bytes, SHA-256 `27fe3de0f3f16e12de434af4ec0c441b6dd794b061c1080b6f3582164b550263`.


## Admin config e wizard v12

Após o sinal v12 READY, a prova admin-config foi executada contra frontend `5183` e backend `8019`, com fixture admin e fixture member obrigatória. Não houve inferência, chamada de provider ou uso de CPU/modelo.

Artefatos:

- `.sisyphus/evidence/tool-admin-config-v12/run-admin-config-proof.mjs`
- `.sisyphus/evidence/tool-admin-config-v12/logs/run4.log`
- `.sisyphus/evidence/tool-admin-config-v12/admin-config-v12-events.json`
- `.sisyphus/evidence/tool-admin-config-v12/admin-config-v12-state.json`
- `.sisyphus/evidence/tool-admin-config-v12/admin-config-v12-final.png`

Resultado:

- Login admin retornou `200`.
- Tenant sintético dedicado foi criado com `200` e audit original `0`.
- Wizard com tenant estrangeiro foi rejeitado antes de writes com `403`.
- Login member retornou `200`; wizard member foi rejeitado com `403` e `admin_role_required` antes de writes.
- `/v1/admin/models` retornou grupo `llm` para o tenant sintético.
- `/v1/admin/models/llm` salvou os valores atuais `rag_llm_provider` e `rag_ollama_model` com `200`, sem inferência.
- `/api/config` releu esses valores e audit history tenant-scoped.
- `/v1/wizard/deploy` positivo no tenant sintético retornou `200`, `status: applied`, `env_mutated: false` e `external_services_started: false`.
- `/api/config` releu as chaves do wizard e audit history.
- Leitura de tenant B retornou `200` sem vazamento de audit rows do tenant sintético.
- Reset direcionado removeu apenas as chaves de wizard escritas pela prova e, depois, o grupo LLM admin desse tenant.

Observações materiais:

- O primeiro run do runner usava backend absoluto e não enviava cookie; o runner foi corrigido para usar endpoints relativos via mesma origem.
- Um run intermediário mostrou que `openai_model`, `local_vrag_llm_model` e `rag_embed_model` ainda podem ser expostos por rotas admin/wizard mesmo quando a persistência efetiva os rejeita como desconhecidos/imutáveis. A prova aceita acima evitou essas chaves e registrou o limite.

Hashes:

- `admin-config-v12-events.json`: `16732` bytes, SHA-256 `4d5c8a45a69599069d1be36c91d42625a782da7d59dd08e513bc672848c56090`.
- `admin-config-v12-final.png`: `122900` bytes, SHA-256 `f2d0308571bfe0d0c521c2d0aeb445b793e0825367676b266d9194c83ea72978`.
- `admin-config-v12-state.json`: `846` bytes, SHA-256 `7c173b90fcb42b904fad9ac086a188b59d671563c67ce9e48c94a626f1ed3b9a`.
- `logs/run4.log`: `12830` bytes, SHA-256 `a4c52814f37969a45ecb6e91f90bd49b1592346733e0bf91d6c0dd877cff586a`.

## Wheel fora do checkout

A prova de wheel v13 foi executada em `.sisyphus/evidence/wheel-final-v13-20260908` com diretório de prova absoluto para evitar resolução relativa após `cd outside-checkout`. A prova v13 usa o snapshot `code_revision=542f5aa2a222d5d61da5ac7d86e79552bbb35415ba52a890f89525caa04b5c77` e `schema_revision=abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34`. Ela é evidência válida desse snapshot, mas não é conclusão global se um gatefix posterior alterar o código.

Artefatos:

- `.sisyphus/evidence/wheel-final-v13-20260908/logs/source-revisions.log`
- `.sisyphus/evidence/wheel-final-v13-20260908/logs/run-absolute.log`
- `.sisyphus/evidence/wheel-final-v13-20260908/logs/uv-build-wheel.log`
- `.sisyphus/evidence/wheel-final-v13-20260908/logs/pytest-installed-wheel-live.log`
- `.sisyphus/evidence/wheel-final-v13-20260908/logs/installed-wheel-outside-checkout.log`
- `.sisyphus/evidence/wheel-final-v13-20260908/logs/installed-entrypoints.log`
- `.sisyphus/evidence/wheel-final-v13-20260908/dist/triple_hybrid_rag-1.0.0-py3-none-any.whl`

Resultado:

- `uv build --wheel` passou e produziu `triple_hybrid_rag-1.0.0-py3-none-any.whl`.
- `tests/test_installed_wheel_live.py` passou: `2 passed`.
- Execução fora do checkout, sem `PYTHONPATH`, importou `triple_hybrid_rag` a partir de `site-packages`.
- `read_agent_skill()` carregou o skill empacotado.
- `database_resources().joinpath("schema.sql")` existe no wheel.
- `discover_migrations()` retornou `13` migrações.
- `create_app()` serviu `/` com HTTP `200`; `/api/auth/me` retornou `401`; `/openapi.json` contém `/v1/query` e `/api/auth/login`.
- `feature_completion_records()` retornou `166`.
- Entry points instalados batem com o contrato: `thr`, `thr-dashboard`, `thr-mcp`.
- `schema_revision` do wheel v13: `abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34`.
- `code_revision` do wheel v13: `542f5aa2a222d5d61da5ac7d86e79552bbb35415ba52a890f89525caa04b5c77`.

A primeira tentativa com diretório de prova relativo falhou antes da fase fora do checkout porque `uv --with` resolveu o caminho do wheel relativo a `outside-checkout`. A execução válida é `run-absolute.log`.

As provas v11 e v12 anteriores foram preservadas como histórico; a prova v13 é a referência deste snapshot.

## Limites atuais

- Wheel fora do checkout foi executado para o fingerprint v13 `code_revision=542f5aa2a222d5d61da5ac7d86e79552bbb35415ba52a890f89525caa04b5c77` e `schema_revision=abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34`; qualquer gatefix posterior exige novo fingerprint/prova.
- Aceite dos 166 IDs continua pendente em `feature_acceptance`; broad suites verdes não devem virar aceite automático.
- Este relatório não inclui segredos, tokens, texto privado, credenciais ou conteúdo de documentos do usuário.
