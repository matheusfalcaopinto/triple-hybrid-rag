# Operação nas VMs Ubuntu

O produto está no **Ubuntu Server `192.168.20.124`**, SSH `matheus`. Supabase CRM,
Evolution e o navegador ficam no **Ubuntu Desktop `192.168.20.125`**, SSH
`matheus-pc`. Essa distribuição acomoda as stacks no espaço disponível das VMs.

O registro consolidado e os limites de aceitação estão em
[`SERVER_MIGRATION.md`](../../docs/development/SERVER_MIGRATION.md). O produto e
os dados foram migrados, mas o reinício completo, o corte final da origem e
algumas integrações permanecem pendentes. Não interprete este guia de operação
como evidência de que todas as etapas foram validadas.

## Arquivos e segredos

```text
/srv/voice-agent/repos/voice-agent-v5/
/srv/voice-agent/repos/hermes-call-engine/
/srv/voice-agent/secrets/compose.env
/srv/voice-agent/secrets/backend.env
/srv/voice-agent/secrets/engine.env
/srv/voice-agent/secrets/edge.env
/srv/voice-agent/backups/
/srv/voice-agent/evidence/
```

No Desktop, `crm.env` e `evolution.env` também ficam em `secrets/`. Mantenha
esse diretório com modo `700`, arquivos privados `600` e todas as credenciais
fora do Git. O exemplo de inputs Compose é [`.env.example`](.env.example).
Não imprima `docker compose config` completo: ele inclui valores privados;
use `config --quiet`.

## Produto no Server

Use `manage.sh` a partir desta pasta. O helper inclui o Compose principal e os
overrides CRM e Nginx necessários à implantação. Por padrão lê
`/srv/voice-agent/secrets/compose.env`; `VOICE_AGENT_SERVER_ENV` permite indicar
outro arquivo explicitamente. O frontend usa a mesma origem para `/api/v1` e
encaminha HTTP, SSE e WebSocket ao backend. Não copie a configuração Vite de
localhost para a imagem servida às VMs.

```bash
cd /srv/voice-agent/repos/voice-agent-v5/infrastructure/server
bash manage.sh config --quiet
bash manage.sh up -d --wait
bash manage.sh ps
bash manage.sh logs --tail 100 control-plane call-engine control-plane-worker frontend
bash manage.sh restart
bash manage.sh stop
```

Para alterar imagens ou variáveis, use `up -d --wait` após a atualização:
`restart` apenas reinicia os containers existentes. `stop` preserva todos os
volumes. Não use `down -v` na operação normal.

API e worker usam o mesmo banco/Redis; engine usa outro PostgreSQL. Bancos e
Redis não publicam portas no host. Há apenas um processo de API porque tickets
ficam em memória. O worker não tem probe HTTP. A borda usa Nginx `.10` e Caddy
`.11` na rede `172.30.20.0/24`; o backend confia somente no Nginx.

As imagens de backend/engine usam Python 3.12 e uv 0.8.3 com locks e bases
fixadas por digest. O engine usa [engine.Dockerfile](engine.Dockerfile), contexto
no repositório irmão e extras Pipecat, ngrok e WebRTC. FFmpeg e Silero VAD
funcionam em CPU; não há GPU nas VMs. Gravações têm volume próprio. O runtime
Pipecat da raiz não é um serviço desta composição.

Migrations são operações explícitas. Depois de backup e restauração em uma
nova instalação, os comandos correspondentes são:

```bash
bash manage.sh --profile maintenance run --rm control-plane-migrate
bash manage.sh --profile maintenance run --rm call-engine-migrate
```

Não restaure dumps sobre o destino ativo para repetir a instalação. Preserve os
bancos originais e novos e consulte o procedimento de rollback no relatório.

## Stacks adicionais

- [HTTPS e TURN LAN](README-EDGE.md): `edge.compose.yml`, projeto
  `voice-agent-edge`, Caddy na porta 443 e TURN em 3478 UDP/TCP. Certificados
  internos precisam ser confiáveis no navegador; isso não estabelece acesso público.
- [Supabase CRM](crm/README.md): arquivos oficiais reconstruídos, banco próprio,
  TLS em `crm.internal:8443`, CA compartilhada com API/worker e Desktop.
- [Evolution](README-EVOLUTION.md): stack e sessões próprias na `.125:8086`;
  pareamento WhatsApp pendente. Não implementa automaticamente um adapter no backend.

Essas stacks têm comandos próprios e não são iniciadas ou paradas por
`manage.sh`. Configuração do agente, callbacks públicos, provedores, políticas
TURN e ferramentas devem corresponder ao serviço efetivamente disponível.
Credenciais validadas não comprovam chamadas, áudio ou envio de mensagens.

## Validação pendente do reinício

Os scripts [verify-restart.sh](verify-restart.sh) e
[verify-persistence.py](verify-persistence.py) foram preparados para execução no
Server. Criam uma chamada fictícia identificada, verificam callback/Redis,
reiniciam os sete containers do core e comparam dados/estados. Não testam
provedores reais nem boot do OS.

```bash
bash /srv/voice-agent/repos/voice-agent-v5/infrastructure/server/verify-restart.sh
```

Eles ainda precisam ser copiados para o destino e executados: a sessão ficou
impedida de estabelecer novas conexões SSH. Validações de sintaxe/estáticas
passaram, mas não substituem esse teste funcional. O relatório consolidado
mantém o resultado de persistência pós-reinício explicitamente pendente.
