# Migração para as VMs Ubuntu — 2026-10-09

**Estado: produto e dados migrados, disponíveis na LAN; aceitação final e parte
das integrações ainda pendentes.** A interface, o fluxo textual fictício, as
leituras autenticadas de provedores, o CRM e a alocação TURN têm evidências
separadas. Não foram realizadas chamadas, geração de voz, envio de mensagens,
e-mails ou convites para demonstrar funcionamento de provedores reais.

O reinício completo dos serviços migrados e a desativação da inicialização
automática da origem **não foram executados**: novas conexões SSH passaram a ser
rejeitadas pelo ambiente de execução com `Operation not permitted`. Os últimos
resultados registrados continuam válidos dentro de seu escopo; não constituem
uma confirmação de boot, reinício completo ou operação pública.

## Destinos e topologia confirmados

Os IPs efetivamente encontrados são o inverso da descrição inicial:

| Host | SSH | Recursos observados | Função |
| --- | --- | --- | --- |
| Ubuntu Server `192.168.20.124` | `matheus` | 16 CPUs, 16 GB RAM; root ampliado de 15 para 30 GB | Produto, bancos de controle/engine, Redis, Caddy e Coturn |
| Ubuntu Desktop `192.168.20.125` | `matheus-pc` | 16 CPUs, 16 GB RAM; disco de aproximadamente 63 GB | Supabase CRM, Evolution e navegador |
| Estação original | usuário local `matheus` | Repositórios em `/home/matheus/nvme1tb/repos` | Fontes, evidências e rollback |

As aplicações do produto passaram a executar em Docker. O caminho continua
navegador → Caddy → frontend Nginx → control plane → OpenCall. API e worker
compartilham o PostgreSQL de controle e Redis; OpenCall tem PostgreSQL próprio.
Há um único processo de API, preservando a limitação dos tickets em memória.

O backend acessa Supabase no Desktop por HTTPS com CA interna. Evolution tem
stack própria; não existe ligação automática entre suas ferramentas e o gateway
do backend. O runtime Pipecat da raiz permanece fora do fluxo implantado.

| Serviço | Endereço ou rede | Observação |
| --- | --- | --- |
| Produto HTTPS | `https://192.168.20.124` | Origem recomendada para navegador; requer confiar na CA |
| Produto HTTP | `http://192.168.20.124` | Continua publicado na porta 80 |
| Backend / OpenCall | `control-plane:8000` / `call-engine:8000` | Somente redes Docker |
| Bancos de controle/engine e Redis | Rede `voice-agent-server_default` | Sem portas publicadas no host |
| CRM / Studio | `https://crm.internal:8443` → `192.168.20.125` | Studio exige autenticação; APIs usam chaves próprias |
| Evolution Manager | `http://192.168.20.125:8086/manager` | API administrativa exige `apikey` |
| TURN LAN | `192.168.20.124:3478`, UDP/TCP | Relays UDP `49160–49200`; sem TURN TLS/DTLS |

O Caddy do produto usa `172.30.20.11` na rede de borda e o frontend usa
`172.30.20.10`. O Nginx confia no Caddy para normalizar IP/protocolo, e o backend
continua confiando somente no Nginx. `default_sni` no Caddy permite conexões
HTTPS pelo IP que omitem SNI, mantendo validação do certificado.

## Arquivos, versões e dados

Os dois repositórios ficam lado a lado no Server:

```text
/srv/voice-agent/repos/voice-agent-v5/
/srv/voice-agent/repos/hermes-call-engine/
/srv/voice-agent/secrets/
/srv/voice-agent/backups/
/srv/voice-agent/evidence/
```

O Desktop usa a mesma base `/srv/voice-agent` para sua cópia da infraestrutura,
segredos, backups e evidências. Os arquivos ativos ficam em `secrets/`, com
diretório `700` e arquivos privados `600`: `compose.env`, `backend.env`,
`engine.env`, `edge.env`, `crm.env` e `evolution.env`, conforme o host/serviço.
Senhas, bearer tokens, chaves de provedores, dados de pareamento e credenciais
Google não são reproduzidos neste documento nem devem entrar no Git.

| Componente | Versão ou referência |
| --- | --- |
| Ubuntu nas VMs | 26.04 |
| Docker Engine / Compose / Buildx | 29.9.0 / 5.6.0 / 0.38.0 |
| Backend e engine | Python 3.12, `uv` 0.8.3, imagens base com digest; dependências pelos locks |
| Frontend | Build Node 22; Nginx 1.27, ambos com digest nos Dockerfiles |
| Bancos do produto | `postgres:16-alpine` |
| Redis do produto/Evolution | `redis:7-alpine` |
| Supabase | `self-hosted/v0.8.2`, commit `564eab8ad7840b13324f68b1bfac074ef8d51c21` |
| PostgreSQL do Supabase | `supabase/postgres:17.6.1.136` |
| Caddy / Coturn | 2.10.2 / 4.17.2-r0-alpine |
| Evolution / seu PostgreSQL | 2.3.7 com digest fixado / `postgres:15-alpine` |
| Firefox no Desktop | Snap 149.0.2-1, revisão 8107 |
| Chromium dos smokes | 156.0.8078.4 |

As versões acima distinguem runtime, base de build e ferramenta de teste. O
inventário Supabase completo, incluindo imagens e arquivos de apoio oficiais,
está em [`infrastructure/server/crm`](../../infrastructure/server/crm/README.md).
Analytics/Vector são opcionais no release e não fazem parte da stack iniciada.

Os bancos do produto foram copiados por dumps consistentes, preservando os
registros existentes. A comparação anterior ao smoke não encontrou IDs ausentes:

| Dados | Origem | Server antes do smoke |
| --- | ---: | ---: |
| Usuários / estabelecimentos / agentes / versões | 2 / 1 / 1 / 1 | 2 / 1 / 1 / 1 |
| Leads / campanhas / inscrições | 12 / 1 / 12 | 12 / 1 / 12 |
| Chamadas / eventos do produto | 20 / 76 | 20 / 76 |
| Segmentos de transcrição | 51 | 51 |
| Simulações / turnos duráveis | 2 / 2 | 2 / 2 |
| Chamadas / eventos do engine | 1 / 1 | 1 / 1 |
| Gravações / turnos de conversa do engine | 0 / 0 | 0 / 0 |

O smoke criou uma simulação fictícia adicional no destino; essas contagens são
um retrato anterior ao teste. Sessões de conversa do engine mantidas em memória
não são transferidas por um dump nem sobrevivem ao reinício do processo.

As migrations existentes chegaram a `4d5e6f7a8b9c` no backend e `20260604_0011`
no engine. O Redis de origem tinha zero chaves no corte; o destino começou vazio,
sem necessidade de restaurar o RDB preservado. Aproximadamente 49 MB de arquivos
do runtime de compatibilidade em `data/recordings` foram copiados junto ao
repositório. O diretório de gravações do engine estava vazio.

O acesso de demonstração preservado é `admin@demo.opencall.example.com`, senha
`DemoVoiceAgent#2026`. São os dados sintéticos do seed existente, incluindo a
agente Lia e a campanha pausada.

O Supabase anterior e as sessões antigas de Evolution não tinham volumes
recuperáveis nesta cópia. Foram reconstruídos com bancos novos. O CRM recebeu
o schema existente, suas três migrations e uma organização correspondente ao
binding do produto. Isso permite a integração atual, mas não representa
recuperação de antigos clientes, agendas ou arquivos do CRM. Evolution permanece
com zero instâncias.

## Operação no Server

Use [`manage.sh`](../../infrastructure/server/manage.sh): ele lê por padrão
`/srv/voice-agent/secrets/compose.env` e inclui os overrides CRM e Nginx da borda.
Executar somente o Compose base pode remover a confiança TLS ou a configuração
de proxy aplicada nesta migração.

```bash
cd /srv/voice-agent/repos/voice-agent-v5/infrastructure/server
bash manage.sh config --quiet
bash manage.sh up -d --wait
bash manage.sh ps
bash manage.sh logs --tail 100 control-plane call-engine control-plane-worker frontend
bash manage.sh restart
bash manage.sh stop
```

`restart` não recarrega mudanças de ambiente ou imagem; após essas mudanças,
use `up -d --wait`. `stop` preserva volumes. Não use `down -v`, prune de volumes
ou limpeza ampla do Git. Em sessões antigas sem o grupo Docker atualizado,
`manage.sh` utiliza `sg docker`; um novo login atualiza a associação do usuário.

HTTPS e TURN são uma stack independente:

```bash
edge() { docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml "$@"; }
edge up -d --wait
edge ps
edge logs --tail 100 edge coturn
edge restart
edge stop
```

Para iniciar tudo, suba o produto antes da borda, pois ela usa a rede criada pelo
produto. As aplicações usam `restart: unless-stopped`; isso configura retomada
pelo Docker, mas o ciclo completo de reinício ainda precisa da validação abaixo.

## Operação no Desktop

Na pasta `infrastructure/server`, defina os comandos das stacks independentes:

```bash
cd /srv/voice-agent/repos/voice-agent-v5/infrastructure/server
crm() {
  docker compose --project-name voice-agent-crm --project-directory "$PWD/crm/vendor" \
    --env-file /srv/voice-agent/secrets/crm.env \
    -f "$PWD/crm/vendor/docker-compose.yml" -f "$PWD/crm/compose.override.yml" "$@"
}
evolution() {
  docker compose --env-file /srv/voice-agent/secrets/evolution.env \
    -f evolution.compose.yml "$@"
}
crm up -d --wait
crm ps
crm logs --tail 100
crm restart
crm stop
evolution up -d --wait
evolution ps
evolution logs --tail 100 evolution-api
evolution restart
evolution stop
```

`crm.py` também oferece `config`, `up`, `status`, `logs` e `stop`. Não execute
`prepare` para substituir segredos ativos nem `bootstrap-schema` sobre o CRM já
inicializado. Veja os guias [CRM](../../infrastructure/server/crm/README.md),
[Evolution](../../infrastructure/server/README-EVOLUTION.md) e
[HTTPS/TURN](../../infrastructure/server/README-EDGE.md).

## CA e Firefox do Desktop

As CAs públicas do produto e CRM foram instaladas no trust do Ubuntu Desktop.
`/etc/hosts` tem um bloco gerenciado para `crm.internal → 192.168.20.125`.
`curl` no Desktop, sem `-k` e sem `--cacert`, validou produto HTTP 200 e CRM
HTTP 401 esperado para acesso não autenticado ao Studio.

O Firefox snap tem `Certificates.Install` em
`/etc/firefox/policies/policies.json`, apontando às duas CAs públicas em
`/etc/firefox/certificates/`. Sua interface `etc-firefox` está conectada e a
leitura desses arquivos foi confirmada dentro do snap. Políticas e perfil
preexistentes foram preservados; o navegador do usuário não foi fechado nem
reiniciado. A aplicação da política será conferida no próximo início em
`about:policies`; microfone e áudio ainda precisam de teste no navegador real.

As CAs são distintas. Somente seus certificados públicos foram distribuídos;
as chaves privadas permanecem nos volumes Caddy. O backup anterior à alteração
do Desktop está em `/srv/voice-agent/backups/desktop-trust-20261009T010625Z`.
Na estação original, o armazenamento de confiança do sistema não foi alterado.

## Verificações e integrações

As evidências privadas estão em
`/home/matheus/.local/share/voice-agent-dev/server-migration/`. Os JSON citados
abaixo não contêm segredos; screenshots e arquivos privados ficam fora do Git.

| Verificação | Resultado registrado | Evidência |
| --- | --- | --- |
| Core Docker | API, engine, frontend, dois PostgreSQL e Redis saudáveis; worker em execução | `core-status.json` |
| Backend e engine | `/healthz` e `/readyz`: 200 | `smoke-2026-10-09T01-07-32-087Z/result.json` |
| Migração de dados | Contagens/IDs comparados; histórico durável e chamada fictícia legíveis | Mesmo smoke e arquivos `*-readonly-stats.json` |
| Login e navegação | Login/recarga, dashboard, leads, agentes, histórico, campanhas, integrações e relatórios passaram | Mesmo smoke |
| Simulação textual | UI → backend → engine HTTP, explicitamente fake; leitura independente e recarga sem reenviar turno passaram | Mesmo smoke |
| Handoff | Smoke terminou `failed` por esperar um item sintético já expirado; página/API estavam corretas | `handoff-smoke-triage.json` |
| HTTPS do produto | Certificado/host verificados; `/healthz` e `/`: 200; `/auth/me` sem token: 401 | `edge-tls-verification.json` |
| Confiança no Desktop | Sistema valida as duas origens; política Firefox legível no snap | `desktop-trust-install.json`, `desktop-trust-verification.json` |
| TURN UDP/TCP | REST auth e obtenção de candidato relay passaram nos dois transportes | `turn-smoke-2026-10-09T01-08-30-331Z.json` |
| CRM a partir do backend Server | Leitura autenticada HTTPS: 200; organização corresponde ao binding | `crm-provider-check-server-results.json` |
| Evolution | Consulta autenticada: 200; sem chave: 401; zero instâncias | `evolution-verification.json` |

O resultado original do browser smoke continua marcado como falha. A triagem
identificou que o handoff do seed havia expirado e estava `fallback_failed`; a
fila ativa vazia era a resposta correta. A expectativa do script foi corrigida,
mas não houve nova execução. Não foram reativados registros para satisfazer o
teste. O browser smoke ignorou validação TLS; a confiança dos certificados foi
comprovada separadamente por curl/CA, não por esse teste de navegador.

O teste TURN criou apenas ofertas locais e candidatos relay. Não transmitiu
oferta a outro peer, não acessou microfone, não fez chamadas e não provou áudio
bidirecional. O Caddy foi reiniciado isoladamente para corrigir SNI; isso não
equivale ao reinício completo das stacks.

| Integração | O que foi confirmado | O que ainda falta |
| --- | --- | --- |
| OpenAI | API de modelos: 200 na origem e no container Server; modelo configurado listado | Inferência e comportamento real do agente |
| Cartesia | Vozes: 200; voz configurada encontrada na origem e Server | STT/TTS e áudio reais |
| Twilio | Conta ativa, número existente pertencente à conta e capaz de voz; leitura API: 200 | Vincular agente/roteamento inbound e validar chamada; callback antigo não foi alterado |
| Google Calendar | Refresh/autenticação e listagem somente leitura na origem passaram, com zero agendas | Compartilhar/configurar agendas; dependência `google_auth` indisponível no container verificado; adapter do backend ausente |
| SMTP | STARTTLS, autenticação 235 e logout passaram na origem e Server, sem envio | Adapter no fluxo do backend e teste com destinatário definido |
| Evolution / WhatsApp | API pronta e autenticada, zero instâncias, nenhuma mensagem enviada | Criar instância e parear QR; adapter no fluxo do backend |
| Meta WhatsApp Calling | Valores encontrados continuam placeholders | Credenciais efetivas, número/app, callback e validação própria |
| Supabase CRM | Stack reconstruída, schema/migrations, organização e leitura via adapter HTTPS | Dados históricos ausentes; validação de escrita e isolamento conforme ferramentas liberadas |

As provas de autenticação dos provedores estão em `provider-check-results.json`
e `provider-check-server-results.json`. Google no Server foi registrado como
`skipped`, não como aprovado; um HTTP 404 do endpoint sem autenticação só
comprovou alcance de rede. Calendar, Evolution/WhatsApp e SMTP têm clientes no
runtime de compatibilidade, mas não adapters operacionais no gateway atual do
backend. Restaurar credenciais ou subir um container não implementa essa ponte.

O engine está configurado com Pipecat para integrações reais, mas os testes de
produto escolheram modo fictício explicitamente. Campanhas automáticas,
pareamento e chamadas externas não foram disparados como parte da aceitação.
Um túnel HTTP não substitui roteamento de mídia: TURN foi validado apenas na LAN,
sem afirmar encaminhamento NAT ou disponibilidade para clientes públicos.
O SDK ngrok registrou a inicialização de um túnel nos logs do engine. Seu
endereço é efêmero e pode mudar após reinício; recebimento de chamadas Twilio
por esse túnel não foi validado e o callback do número permanece inalterado.

As falhas das suítes anteriores continuam registradas em
[`LOCAL_ENVIRONMENT_RESULTS.md`](LOCAL_ENVIRONMENT_RESULTS.md). A migração não
reclassifica backend, frontend, mypy ou OpenCall como suites totalmente verdes.
Consulte também [`PROJECT_VERIFICATION.md`](PROJECT_VERIFICATION.md).

## Persistência após reinício — pendente

**Não executado por bloqueio de novas conexões SSH na sessão.** Quando o acesso
estiver disponível, copie os arquivos operacionais novos a partir da raiz do
repositório na estação:

```bash
rsync -av infrastructure/server/manage.sh infrastructure/server/verify-restart.sh \
  infrastructure/server/verify-persistence.py \
  matheus@192.168.20.124:/srv/voice-agent/repos/voice-agent-v5/infrastructure/server/
```

Depois, no Server, execute o procedimento preparado:

```bash
bash /srv/voice-agent/repos/voice-agent-v5/infrastructure/server/verify-restart.sh
```

O script e `verify-persistence.py` devem verificar estados antes/depois do
reinício do core, callback fictício e Redis. Sua presença no repositório não é
evidência de execução. Registrar aqui, após execução real: data, código de saída,
arquivo de evidência, IDs/contagens preservados, retorno dos serviços, eventos e
resultado Redis. Validar também as stacks CRM/Evolution e suas CAs/volumes após
reinício, além do ciclo de boot das VMs, quando realizado.
AST e Ruff do verificador Python e `bash -n` dos scripts passaram; não houve
execução funcional do procedimento de reinício.

## Backups, origem e rollback

Backups locais anteriores à migração e ao corte ficam, respectivamente, em:

```text
/home/matheus/.local/share/voice-agent-dev/server-migration/before/
/home/matheus/.local/share/voice-agent-dev/server-migration/cutover/
```

Ambos preservam `control-plane.dump`, `engine.dump`, `redis.rdb` e `SHA256SUMS`.
Os seis artefatos foram novamente conferidos com `sha256sum -c SHA256SUMS`
durante a finalização, com todos os hashes aprovados.
O diretório `before/` também guarda os estados Git. A cópia do corte no Server
fica em `/srv/voice-agent/backups/cutover/`. Os backups da primeira adequação do
OS continuam em
`/home/matheus/.local/share/voice-agent-dev/backups/20261008T124927Z`, incluindo
fontes, alterações, arquivos não rastreados e ambientes antigos. Não houve
mudança de remoto nem publicação: `origin` do produto permanece
`triple-hybrid-rag`.

Na origem, as quatro unidades `voice-agent-{backend,engine,worker,frontend}`
estão paradas, mas continuam **enabled**. Os três containers locais de
PostgreSQL/Redis continuam ativos. Não foi executada a desativação definitiva
de autostart; um novo login pode reativar as aplicações locais. A origem fica
preservada como rollback, não como segunda instalação para operar simultaneamente.

Para concluir o corte após a verificação do destino, registrar a desativação
das unidades locais e o estado final dos containers, sem apagar dados. Na
estação original, somente depois dessa verificação:

```bash
systemctl --user disable --now voice-agent-backend.service voice-agent-engine.service \
  voice-agent-worker.service voice-agent-frontend.service
cd /home/matheus/nvme1tb/repos/voice-agent-v5
bash scripts/local-dev.sh down
```

Esses comandos finais ainda não foram executados. Para retornar à origem
deliberadamente:

1. Interromper entradas e parar os escritores do produto no Server; confirmar
   que não há chamadas ou jobs ativos antes da troca.
2. Criar novos dumps consistentes do destino, cópia Redis e backup de gravações.
   O snapshot de corte não contém escritas posteriores, incluindo o smoke.
3. Decidir qual conjunto de dados deve ser retomado; não sobrescrever bancos
   antigos ou novos sem preservar ambos e conferir os hashes.
4. Com o destino sem escritores ativos, iniciar a instalação original por
   `bash scripts/local-dev.sh up` na estação. Seu ambiente preservado usa
   provedores fictícios; retornar à origem não reativa integrações reais.
5. Verificar login, históricos, eventos e apenas então redirecionar os clientes.
   Supabase/Evolution do Desktop têm dados próprios e não são restaurados por
   um dump do control plane. O callback Twilio não foi alterado por esta migração.

Backups posteriores devem incluir os bancos `postgres` e `_supabase`, roles e
storage do CRM; banco/Redis/sessões do Evolution; gravações; segredos e volumes
das CAs. Esses dados não são cobertos integralmente pelos dumps iniciais do
produto. Não apague a origem antes de concluir aceitação e política de retenção.

Alguns arquivos locais de documentação/operação, incluindo os ajustes finais de
Evolution e os scripts de verificação de reinício, foram preparados após o
bloqueio de rede e ainda precisam ser sincronizados com as VMs. Use a cópia
atual do repositório como referência desses próximos passos.
