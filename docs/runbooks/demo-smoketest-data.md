# Demo Smoketest Data

Este pacote cria uma base sintetica, controlada e idempotente para demonstrar o
voice-agent-v5 sem depender de cadastros manuais.

## O que e criado

- Tenant control-plane: `demo_est_aurora`
- Usuario admin: `admin@demo.opencall.example.com`
- Usuario operador: `operador@demo.opencall.example.com`
- Senha local de demo: `DemoVoiceAgent#2026`
- Agente publicado: `demo_agent_lia`
- Versao ativa: `demo_agent_lia_v1`
- Runtime local marcado como pronto, numeros PSTN e WhatsApp sinteticos
- 12 leads, 1 campanha pausada, enrollments, attempts e historico de chamadas
- 18 chamadas reportaveis com eventos, gravacoes, sumarios e logs de tools
- 2 handoffs, sendo 1 `queued` e 1 `claimed`
- 2 permissoes WhatsApp outbound concedidas
- Binding CRM ativo para org Supabase `11111111-1111-4111-8111-111111111111`
- Chave de API placeholder desabilitada, sem segredo real

## Seed do control-plane

No backend, rode contra um banco ja migrado:

```bash
cd backend
uv run python scripts/seed_demo.py
```

O comando usa a mesma configuracao do backend. Para apontar explicitamente para
um banco:

```bash
cd backend
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/control_plane \
  uv run python scripts/seed_demo.py
```

Para verificar sem modificar:

```bash
cd backend
uv run python scripts/verify_demo.py
```

## Seed do CRM/Supabase

Depois de aplicar `database/schema.sql` e as migrations, rode:

```bash
psql "$SUPABASE_DB_URL" -f database/demo_smoketest_seed.sql
```

O SQL nao cria `profiles` nem usuarios em `auth.users`. O fluxo de tools usa
service-role no control-plane e seleciona o tenant via
`establishment_crm_bindings.external_account_id`, portanto o usuario Supabase
nao e requisito para a demo controlada.

## Configuracao recomendada

Use esses flags no ambiente local/staging da demo:

```bash
APP_ENV=development
CALL_ENGINE_MODE=fake
POST_CALL_MODE=fake
CRM_TOOLS_READ_ENABLED=true
CRM_TOOLS_WRITE_ENABLED=true
OPERATOR_HANDOFF_ENABLED=true
WHATSAPP_PERMISSION_REQUESTS_ENABLED=true
CAMPAIGN_DIALER_ENABLED=false
```

Mantenha `CAMPAIGN_DIALER_ENABLED=false` durante apresentacoes para evitar
discagem acidental. A campanha seeded fica `paused` e serve para demonstrar UI,
fila, relatorios e readiness do dealer.

## Cenarios de smoke

1. Login no frontend com `admin@demo.opencall.example.com` e `DemoVoiceAgent#2026`.
2. Abrir agente Lia e confirmar versao publicada/ativa.
3. Ver leads e campanha pausada com historico.
4. Ver dashboard/relatorios com distribuicao por `twilio`, `fake` e `meta`.
5. Abrir fila de handoff e confirmar um item `queued` e outro `claimed`.
6. Simular chamada em modo fake/live-controlado usando o agente ativo.
7. Executar tools de CRM contra telefones seeded, por exemplo `+15552100001`.

## Limites

- Todos os dados sao sinteticos e nao contem PII real.
- A chave de API criada pelo seed e intencionalmente desabilitada.
- O runtime seeded aparece pronto para demo de plataforma, mas nao substitui o
  health check real do OpenCall quando a chamada de voz for demonstrada ao vivo.
- WhatsApp Calling real ainda depende de credenciais Meta, permissao do usuario
  e provider live; o seed cria apenas o estado interno necessario para smoke.
