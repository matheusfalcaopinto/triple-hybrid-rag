# Evolution API no Ubuntu Desktop

[`evolution.compose.yml`](evolution.compose.yml) define uma stack independente no
Ubuntu Desktop `192.168.20.125`, acesso SSH `matheus-pc`. O produto principal
continua no Ubuntu Server `192.168.20.124`.

São três containers: Evolution API `evoapicloud/evolution-api:v2.3.7`, PostgreSQL 15 e
Redis 7. A imagem da API está fixada pelo digest de manifesto
`sha256:1bd8afc4a6cf48822e6cf02469aeae7bd35a12a6b616eacd1291926307f4d339`,
consultado no registry em 2026-10-08 e disponível para amd64 e arm64.
A referência anterior `atendai/evolution-api:v2.1.1` falhou no download com
`pull access denied`/`repository does not exist`; ela não fornece uma imagem
recuperável para esta instalação. Foi substituída pela
[release estável oficial 2.3.7](https://github.com/evolution-foundation/evolution-api/releases/tag/2.3.7),
cujo [Compose](https://github.com/evolution-foundation/evolution-api/blob/2.3.7/docker-compose.yaml)
usa o registry `evoapicloud`, PostgreSQL 15, Redis e volume de instâncias.
Nenhuma instância WhatsApp é criada ou conectada automaticamente.

As [variáveis da versão 2.3.7](https://github.com/evolution-foundation/evolution-api/blob/2.3.7/.env.example)
mantêm as conexões PostgreSQL e Redis existentes. O entrypoint aplica as migrations
da API ao iniciar. A configuração desativa telemetria, mantém a exclusão lógica
de mensagens desativada (`DATABASE_DELETE_MESSAGE=false`) e persiste as sessões
no PostgreSQL (`CACHE_REDIS_SAVE_INSTANCES=false`), além do volume de instâncias.
O digest e a compatibilidade de configuração não substituem os healthchecks e o
pareamento necessários no servidor.

## Configuração e acesso

Copie [`evolution.env.example`](evolution.env.example) para o arquivo privado
`/srv/voice-agent/secrets/evolution.env` no Desktop. Use diretório `700`, arquivo
`600` e dois segredos novos e independentes. A senha do PostgreSQL deve usar
caracteres seguros em URL, como letras, dígitos, `_` e `-`.

A única porta publicada é `192.168.20.125:8086`, para o gerenciador e a API
autenticada na LAN. PostgreSQL e Redis ficam apenas na rede Docker dessa stack.
Não há encaminhamento de callbacks externos; os webhooks globais estão
desativados. Não configure redirecionamento público dessa porta no roteador.

O gerenciador fica em `http://192.168.20.125:8086/manager`. As chamadas do cliente
usam o header `apikey`, cujo valor deve vir do arquivo privado. A composição evita
expor a chave na resposta de consulta de instâncias. Não registre esse header,
QR codes ou respostas com dados de pareamento nos relatórios.

Nesta versão, uma lista restrita em `CORS_ORIGIN` também rejeitou requisições sem
header `Origin`, incluindo o healthcheck, com erro 500. A configuração validada
usa `EVOLUTION_CORS_ORIGINS=*`; as rotas protegidas continuam exigindo `apikey`
(consulta de instâncias: 200 com chave e 401 sem chave).

## Operação

Na pasta que contém o compose, no Desktop:

```bash
docker compose -f evolution.compose.yml --env-file /srv/voice-agent/secrets/evolution.env config --quiet
docker compose -f evolution.compose.yml --env-file /srv/voice-agent/secrets/evolution.env pull
docker compose -f evolution.compose.yml --env-file /srv/voice-agent/secrets/evolution.env up -d --wait
docker compose -f evolution.compose.yml --env-file /srv/voice-agent/secrets/evolution.env ps
docker compose -f evolution.compose.yml --env-file /srv/voice-agent/secrets/evolution.env logs --tail 100 evolution-api
```

O healthcheck da API consulta `/` sem chave e exige HTTP 200. Ele confirma a
resposta do servidor, não uma sessão WhatsApp conectada. PostgreSQL e Redis têm
probes próprios. Docker deve estar habilitado no boot; os três containers usam
`restart: unless-stopped`.

Os volumes são `voice-agent-evolution_evolution_instances`,
`voice-agent-evolution_evolution_postgres` e
`voice-agent-evolution_evolution_redis`. Como não há dados anteriores de Evolution
identificados para esta migração, a stack começa vazia. Após pareamento, inclua
os três volumes na rotina de backup; use dump consistente do PostgreSQL e janela
de parada para copiar arquivos de instância/Redis. `stop` preserva dados; não use
`down -v` na operação normal. Reiniciar e ler de volta a instância permite conferir
a persistência sem enviar mensagens.

Para finalizar o pareamento, um operador precisa criar a instância pretendida no
gerenciador e ler o QR code com o WhatsApp que será usado. O nome escolhido deve
ser o mesmo configurado no cliente. Não crie outra instância ao recuperar uma
conexão perdida sem antes consultar o estado da primeira.

## Cliente existente no runtime de compatibilidade

O código raiz tem `EvolutionClient`, utilizado pelas ferramentas WhatsApp, com:

```dotenv
EVOLUTION_API_URL=http://192.168.20.125:8086
EVOLUTION_API_KEY=<valor privado igual ao da stack>
EVOLUTION_INSTANCE_NAME=<nome da instância pareada>
EVOLUTION_INSTANCE_TOKEN=<token da instância, se utilizado>
WHATSAPP_BACKEND=evolution
```

Isso configura o cliente, mas não adiciona automaticamente ferramentas ao caminho
frontend → backend → OpenCall. O gateway atual do backend executa seu catálogo de
CRM/produto; não encaminha SMTP, Google Calendar ou Evolution ao runtime raiz.
O `MCPToolsServer` da raiz é um catálogo Python interno, não um endpoint HTTP de
ferramentas oferecido por `voice_agent.app`. Apenas iniciar outro container não
conecta esses catálogos. A integração do produto com essas ferramentas precisa de
trabalho próprio caso se deseje utilizá-las nas chamadas do engine.

## Viabilidade do runtime de compatibilidade em Docker

O Dockerfile da raiz já instala o pacote pelo lock, usa Python 3.13, executa
`voice_agent.app:app` como `appuser` e inclui prompts e arquivos de áudio. É viável
preparar uma imagem e operar esse runtime separadamente, sem alterar as APIs do
produto. Isso não constitui validação das integrações externas.

Uma configuração independente precisaria de:

| Finalidade | Configuração ou volume |
| --- | --- |
| Evitar duplicação de callbacks | `LEGACY_TWILIO_RUNTIME_ENABLED=false`, `WHATSAPP_CALLING_ENABLED=false`; não cadastrar o runtime como callback Twilio/Meta |
| Rede | Sem publicação pública; se necessário para diagnóstico, host `127.0.0.1:5050` → container `8000`; saída para os provedores e para Evolution na LAN |
| Ambiente | Arquivo privado próprio; `VOICE_AGENT_SETTINGS_ENV_FILE=__voice_agent_no_implicit_env_file__` para usar somente variáveis explicitamente fornecidas |
| Logs e arquivos | Diretórios graváveis por `appuser` para `LOG_JSON_FILE`, `RECORDING_PATH` e dados de mídia realmente usados; prompts em `/app/prompts` já acompanham a imagem |
| SMTP | `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, `SMTP_TIMEOUT`; o código usa SMTP com STARTTLS, não SMTP SSL implícito |
| Calendar com conta de serviço | `GOOGLE_CALENDAR_AUTH_MODE=service_account`; montar JSON privado somente leitura e definir `GOOGLE_SERVICE_ACCOUNT_PATH`; compartilhar/calibrar acesso às agendas |
| Calendar com OAuth existente | `GOOGLE_CALENDAR_AUTH_MODE=oauth`; `GOOGLE_CALENDAR_TOKEN_PATH` em volume privado gravável, pois o refresh regrava o token; não usar `oauth_interactive` num servidor sem interface |
| Credenciais OAuth | `GOOGLE_CALENDAR_CREDENTIALS_PATH` aponta ao JSON privado quando necessário; autorização interativa pode ser feita no Desktop, separadamente |
| Organização/CRM | `SUPABASE_URL`, `SERVICE_ROLE_KEY`, `CRM_DEFAULT_ORG_ID`, `GOOGLE_CALENDAR_DEFAULT_ORG_ID` e registros `org_calendar_connections`; validar escopo antes de consultas/mutações |
| Política de ferramentas | `VOICE_AGENT_TOOL_ENV` (ou `APP_ENV`), `VOICE_AGENT_TOOL_TIERS`, `VOICE_AGENT_TOOL_ALLOWLIST`, `VOICE_AGENT_TOOL_DENYLIST` e contexto autorizado de organização/agente; não habilitar o catálogo inteiro apenas pela presença das credenciais |

Os caminhos padrão de tokens Calendar apontam para o pacote instalado. Em imagem
não editável, configure caminhos explícitos para não gravar dentro de
`site-packages`. O JSON de conta de serviço pode ser somente leitura; o token
OAuth precisa permitir escrita ao UID do container. SMTP não exige um servidor
SMTP local: o código conecta ao host configurado e realiza autenticação.

O `/healthz` do runtime só verifica liveness. O `/readyz` existente também exige
configuração de LLM, Cartesia/voz e Supabase, mesmo se a intenção for usar apenas
SMTP/Calendar/Evolution; não é uma probe específica dessas três integrações.
Não marque essas integrações como validadas porque o processo está ativo.

As validações iniciais podem verificar dependências, conectividade e leitura de
estado. Envio de e-mails/mensagens, convites de agenda e chamadas são efeitos
externos e devem usar os destinatários e o escopo definidos para cada teste.
