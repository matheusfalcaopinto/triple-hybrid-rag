# Ambiente local após migração do OS

> **Atualização de 2026-10-09:** o produto e os dados foram migrados para as VMs.
> Esta instalação foi preservada para rollback; as aplicações locais estão
> paradas, mas o autostart ainda está habilitado e os bancos locais seguem ativos.
> Consulte [Migração para as VMs](SERVER_MIGRATION.md) para operação atual,
> integrações e pendências. O restante deste documento registra a adequação anterior.

Configuração de desenvolvimento preparada em 2026-10-08 para Ubuntu 26.04,
com aplicações no host, dois bancos PostgreSQL novos e Redis em Docker.
Frontend → control plane → OpenCall, com provedores fictícios e sem credenciais
externas na configuração ativa. O runtime Pipecat da raiz fica parado.
Instalação, migrations, seed, smoke e persistência após reinício dos serviços
concluídos; o registro de resultados separa essa validação das suítes com falhas
e das verificações em curso.

## Localização e dependências

- Produto: `/home/matheus/nvme1tb/repos/voice-agent-v5`.
- Engine: `/home/matheus/nvme1tb/repos/hermes-call-engine`.
- uv 0.8.3; raiz Python 3.13.5; backend/engine Python 3.12.11.
- Node 24.21.0 e npm 11.19.0; instalação do frontend feita com `npm ci`.
- Playwright 1.64.0 separado em `/home/matheus/.local/share/voice-agent-dev/browser`.
- Docker Engine 29.9.0, Compose 5.6.0 e Buildx 0.38.0 instalados pelo
  repositório oficial do Docker; GNU Make 4.4.1 instalado com build-essential.
- `util-linux-extra` instalado para fornecer `sg` no Ubuntu desta máquina.
- Python 3.14 do Ubuntu permanece independente dos ambientes do projeto.
- Cada pacote Python usa seu ambiente `.venv` e seu próprio lock. O ambiente
  antigo `venv` não deve ser usado.

As variáveis de verificação, incluindo interpretadores, engine e Chromium,
ficam em `/home/matheus/.config/voice-agent-dev/environment.sh`. O helper as
carrega automaticamente. Para uso manual:

```bash
source /home/matheus/.config/voice-agent-dev/environment.sh
export PATH="$HOME/.local/bin:$PATH"
```

| Variável | Valor configurado |
| --- | --- |
| `VOICE_AGENT_PYTHON` | `/home/matheus/nvme1tb/repos/voice-agent-v5/.venv/bin/python` |
| `BACKEND_PYTHON` | `/home/matheus/nvme1tb/repos/voice-agent-v5/backend/.venv/bin/python` |
| `OPENCALL_ROOT` | `/home/matheus/nvme1tb/repos/hermes-call-engine` |
| `OPENCALL_PYTHON` | `/home/matheus/nvme1tb/repos/hermes-call-engine/.venv/bin/python` |
| `PLAYWRIGHT_MODULE_PATH` | `/home/matheus/.local/share/voice-agent-dev/browser/node_modules/playwright` |
| `CHROME_EXECUTABLE_PATH` | `/home/matheus/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome` |
| `VOICE_AGENT_SETTINGS_ENV_FILE` | `__voice_agent_no_implicit_env_file__` (isola o runtime nos testes) |
| `DOCKER_HOST` | `unix:///var/run/docker.sock` |

Os arquivos de ambiente são separados por aplicação. O backend e o engine
devem ser iniciados em seus próprios diretórios. Os serviços de usuário já
declaram esses diretórios. O arquivo da raiz não configura o backend.

## Infraestrutura e operação

O Compose em `infrastructure/development/compose.yml` usa o projeto
`voice-agent-local`, volumes próprios e portas publicadas apenas em loopback.
As senhas locais são geradas em `infrastructure/development/.env` e combinadas
com as URLs dos dois aplicativos. Não substituir esse arquivo pelo exemplo
vazio depois que os bancos estiverem inicializados.

| Componente | Endereço |
| --- | --- |
| Frontend | http://localhost:5173 |
| Backend | http://127.0.0.1:8000 |
| OpenCall | http://127.0.0.1:18000 |
| PostgreSQL do produto | 127.0.0.1:5432, banco control_plane |
| PostgreSQL do engine | 127.0.0.1:5433, banco hermes_call_engine |
| Redis | 127.0.0.1:6379 |
| Runtime de compatibilidade | Porta 5050 reservada; parado |

Instalação de sistema já concluída nesta máquina. O instalador utilizado fica
preservado para referência:

```bash
sudo bash /home/matheus/.local/share/voice-agent-dev/setup/install-system.sh
```

O script instala Docker Engine/Compose/Buildx pelo repositório oficial,
build-essential e as dependências do Chromium. Adiciona `matheus` ao grupo
Docker. Faça novo login para atualizar os grupos da sessão; o helper também
suporta a transição usando `sg docker` para seus comandos Docker e testes.
Essa transição não atualiza os grupos de um gerenciador systemd de usuário
que já estava aberto.

O contexto Docker foi restaurado para `default`, usando o daemon local.
A configuração antiga `credsStore: desktop`, herdada de Docker Desktop ausente,
foi removida somente após o backup privado
`/home/matheus/.local/share/voice-agent-dev/backups/20261008T124927Z/docker-config-before.json`.

Comandos a partir da raiz do produto:

```bash
bash scripts/local-dev.sh up
bash scripts/local-dev.sh status
bash scripts/local-dev.sh logs backend
bash scripts/local-dev.sh logs engine
bash scripts/local-dev.sh logs worker
bash scripts/local-dev.sh logs frontend
bash scripts/local-dev.sh logs database
bash scripts/local-dev.sh restart
bash scripts/local-dev.sh down
```

Os quatro serviços de aplicação usam unidades `voice-agent-*.service` do
systemd de usuário, com logs no journal. As quatro unidades estão `enabled` e
`active`; o serviço Docker também está habilitado. A inicialização das aplicações
está configurada para os próximos logins. Foi testado o reinício das aplicações
e dos containers com `local-dev.sh restart`; o sistema operacional não foi
reiniciado para validar o ciclo completo de boot e login.

`down` para as aplicações e os
containers, preservando os volumes. Nenhum comando do helper apaga dados.
Os bancos desta máquina já foram migrados e o seed foi verificado; os heads
observados são `4d5e6f7a8b9c` no backend e `20260604_0011` no engine.
Para uma nova instalação, executar migrations e seed antes de `up`.
São operações explícitas e não são repetidas por `up`; `migrate` aguarda a
infraestrutura ficar saudável antes de aplicar as revisões:

```bash
bash scripts/local-dev.sh migrate
bash scripts/local-dev.sh seed
```

Esses dois comandos recusam URLs que não correspondam aos bancos locais
dedicados. O seed é o conjunto sintético existente do projeto; seu comando
de verificação confirma a criação. Login de demonstração:
`admin@demo.opencall.example.com`, senha `DemoVoiceAgent#2026`.
Registros de runtime e mídia desse seed são fixtures, não serviços ou mídia
reais. CRM, campanhas automáticas, WhatsApp e handoff com áudio ficam desligados.

## Verificação

```bash
bash scripts/local-dev.sh images
bash scripts/local-dev.sh verify release-inputs
bash scripts/local-dev.sh verify root
bash scripts/local-dev.sh verify backend
bash scripts/local-dev.sh verify static
bash scripts/local-dev.sh verify frontend
bash scripts/local-dev.sh verify opencall
bash scripts/local-dev.sh verify integration
bash scripts/local-dev.sh verify release-images
```

O helper desativa o carregamento implícito do arquivo de ambiente da raiz
durante os testes e força Redis em memória e engine fictício nos testes
ordinários do backend. Como OpenCall também lê o `.env` do seu diretório, o
helper zera `CONTROL_PLANE_INGEST_URL`, `CONTROL_PLANE_SERVICE_TOKEN`,
`CONTROL_PLANE_TOOL_GATEWAY_BASE_URL` e `CONTROL_PLANE_TOOL_GATEWAY_TOKEN` no
processo de verificação. Isso impede que instâncias de teste herdem callbacks
ou ferramentas apontando para o ambiente de demonstração em execução; os
arquivos de configuração dos serviços permanecem independentes.
As suítes de integração usam bancos e containers próprios,
separados dos bancos de desenvolvimento. Provisionar as imagens indicadas no
workflow antes das suítes que usam `--pull never`.

Logs e códigos de saída desta adequação ficam em
`/home/matheus/.local/share/voice-agent-dev/verification`.
O smoke das aplicações persistentes usa o script privado
`/home/matheus/.local/share/voice-agent-dev/setup/smoke-local.mjs`; ele valida
login, sessão após recarga, nove telas e uma simulação textual com
`provider_mode=fake` e `allow_live_provider=false`. A execução aprovada está em
`verification/local-smoke-2026-10-08T23-55-14-081Z/`, com JSON e 12 screenshots.
O resultado inclui leitura independente do turno no engine HTTP, histórico
persistido no backend e recarga sem reenviar o turno. Esse smoke cria uma
simulação e deve ser executado apenas contra o ambiente local dedicado.

As sessões de simulação do engine são mantidas em memória. O smoke não prova
continuação da conversa depois de reiniciar o engine, nem entrega de eventos
do dispatcher ou persistência no PostgreSQL do engine. A verificação separada
`verification/local-persistence.json` passou: confirmou callback automático
`call.created` do engine para o backend e entrega via Redis a um EventBroker
em outro processo. Após `local-dev.sh restart`, os registros de chamada/evento
nos dois PostgreSQL, o histórico de turno do backend e uma chave Redis com AOF
permaneceram acessíveis, com rejeição de acesso sem token. Essa persistência
não inclui a memória de conversa do engine, que se perde ao reiniciá-lo.
Consulte `LOCAL_ENVIRONMENT_RESULTS.md` para o estado efetivamente verificado.
Leia também [Project verification](PROJECT_VERIFICATION.md): sucesso local
não certifica provedores ou implantação em produção.

## Preservação e limites

Backup anterior às alterações:
`/home/matheus/.local/share/voice-agent-dev/backups/20261008T124927Z`.
Cada repositório tem um arquivo tar conferido e SHA-256, incluindo Git,
fontes, arquivos não rastreados, dados e configurações anteriores. Dependências
e caches regeneráveis não entram no tar. Os ambientes Python antigos estão
preservados separadamente no mesmo backup. O diretório é privado do usuário.

O remoto do produto permanece apontando para `triple-hybrid-rag`; esta
adequação não publica alterações nem modifica remotos. Somente cadastros de
worktrees ausentes podem ser removidos, após o backup.

Supabase completo, Evolution API, ngrok, callbacks Twilio/Meta, LLM/STT/TTS
reais, TURN/WebRTC e Google Calendar são uma etapa posterior. As configurações
antigas estão no backup; não devem ser copiadas sobre o ambiente fictício
sem uma reconfiguração deliberada. O Supabase requer também os arquivos de
apoio e volumes que não estavam presentes nesta cópia. Não há recuperação de
dados antigos nesta instalação, por escolha do usuário.
