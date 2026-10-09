-- Controlled demo/smoke-test CRM dataset for the Supabase schema.
-- Run with a service-role connection after database/schema.sql and migrations.
-- The control-plane demo binding points to org id 11111111-1111-4111-8111-111111111111.

begin;

insert into organizations (id, name, slug, plan_tier, settings)
values (
  '11111111-1111-4111-8111-111111111111',
  'Aurora Energia Solar',
  'aurora-demo',
  'pro',
  '{"demo": true, "locale": "pt-BR", "timezone": "America/Sao_Paulo"}'::jsonb
)
on conflict (slug) do update set
  name = excluded.name,
  plan_tier = excluded.plan_tier,
  settings = excluded.settings;

insert into agents (
  id,
  org_id,
  name,
  phone_number,
  voice_id,
  llm_config,
  tools_config,
  is_active
)
values (
  '22222222-2222-4222-8222-222222222222',
  '11111111-1111-4111-8111-111111111111',
  'Lia - Qualificacao Solar',
  '+15550101010',
  'demo-voice-pt-br',
  '{"provider": "openai", "model": "gpt-4.1-mini", "temperature": 0.35}'::jsonb,
  '{"crm": true, "calendar": true, "handoff": true, "demo": true}'::jsonb,
  true
)
on conflict (phone_number) do update set
  name = excluded.name,
  voice_id = excluded.voice_id,
  llm_config = excluded.llm_config,
  tools_config = excluded.tools_config,
  is_active = excluded.is_active;

insert into customers (
  id,
  org_id,
  phone,
  name,
  email,
  company,
  role,
  status,
  lead_source,
  assigned_to,
  preferred_language,
  timezone,
  has_whatsapp,
  whatsapp_number,
  google_calendar_email,
  notes
)
values
  (
    '33333333-0001-4333-8333-333333333333',
    '11111111-1111-4111-8111-111111111111',
    '+15552100001',
    'Ana Ribeiro',
    'ana@cliente-demo.local',
    'Residencial Ana Ribeiro',
    'Proprietaria',
    'qualified',
    'demo_smoketest',
    'Rafael Operador',
    'pt-BR',
    'America/Sao_Paulo',
    true,
    '+15552100001',
    'ana@cliente-demo.local',
    'Conta media de R$ 680; interessada em financiamento.'
  ),
  (
    '33333333-0002-4333-8333-333333333333',
    '11111111-1111-4111-8111-111111111111',
    '+15552100002',
    'Bruno Carvalho',
    'bruno@cliente-demo.local',
    'Carvalho Comercio',
    'Socio',
    'contacted',
    'demo_smoketest',
    'Marina Demo',
    'pt-BR',
    'America/Sao_Paulo',
    true,
    '+15552100002',
    'bruno@cliente-demo.local',
    'Quer comparar retorno em 24 e 36 meses.'
  ),
  (
    '33333333-0003-4333-8333-333333333333',
    '11111111-1111-4111-8111-111111111111',
    '+15552100009',
    'Isabela Costa',
    'isabela@cliente-demo.local',
    'Residencial Isabela Costa',
    'Proprietaria',
    'new',
    'demo_smoketest',
    'Rafael Operador',
    'pt-BR',
    'America/Sao_Paulo',
    true,
    '+15552100009',
    'isabela@cliente-demo.local',
    'Prefere receber proposta por WhatsApp apos a ligacao.'
  )
on conflict (org_id, phone) do update set
  name = excluded.name,
  email = excluded.email,
  company = excluded.company,
  role = excluded.role,
  status = excluded.status,
  lead_source = excluded.lead_source,
  assigned_to = excluded.assigned_to,
  preferred_language = excluded.preferred_language,
  timezone = excluded.timezone,
  has_whatsapp = excluded.has_whatsapp,
  whatsapp_number = excluded.whatsapp_number,
  google_calendar_email = excluded.google_calendar_email,
  notes = excluded.notes,
  updated_at = timezone('utc'::text, now());

insert into calls (
  id,
  org_id,
  agent_id,
  customer_id,
  call_date,
  duration_seconds,
  call_type,
  outcome,
  transcript,
  summary,
  sentiment,
  next_action,
  next_action_date,
  metadata
)
values
  (
    '44444444-0001-4444-8444-444444444444',
    '11111111-1111-4111-8111-111111111111',
    '22222222-2222-4222-8222-222222222222',
    '33333333-0001-4333-8333-333333333333',
    timezone('utc'::text, now()) - interval '2 days',
    184,
    'outbound_pstn',
    'qualified',
    'Agente confirmou interesse, validou conta de energia e registrou preferencia por financiamento.',
    'Cliente qualificada para simulacao solar e follow-up comercial.',
    'positive',
    'Enviar simulacao e agendar conversa com consultor.',
    timezone('utc'::text, now()) + interval '1 day',
    '{"demo": true, "campaign": "solar_qualification"}'::jsonb
  ),
  (
    '44444444-0002-4444-8444-444444444444',
    '11111111-1111-4111-8111-111111111111',
    '22222222-2222-4222-8222-222222222222',
    '33333333-0002-4333-8333-333333333333',
    timezone('utc'::text, now()) - interval '1 day',
    143,
    'outbound_pstn',
    'handoff_requested',
    'Cliente pediu explicacao humana sobre payback e garantias.',
    'Handoff recomendado para especialista comercial.',
    'neutral',
    'Operador deve retornar com proposta em dois cenarios.',
    timezone('utc'::text, now()) + interval '2 days',
    '{"demo": true, "handoff": true}'::jsonb
  )
on conflict (id) do update set
  call_date = excluded.call_date,
  duration_seconds = excluded.duration_seconds,
  call_type = excluded.call_type,
  outcome = excluded.outcome,
  transcript = excluded.transcript,
  summary = excluded.summary,
  sentiment = excluded.sentiment,
  next_action = excluded.next_action,
  next_action_date = excluded.next_action_date,
  metadata = excluded.metadata;

insert into customer_facts (
  id,
  org_id,
  customer_id,
  fact_type,
  content,
  idempotency_key,
  confidence,
  learned_from_call
)
values
  (
    '55555555-0001-4555-8555-555555555555',
    '11111111-1111-4111-8111-111111111111',
    '33333333-0001-4333-8333-333333333333',
    'monthly_energy_bill',
    'Conta media aproximada de R$ 680 por mes.',
    'demo:fact:ana:bill',
    0.98,
    '44444444-0001-4444-8444-444444444444'
  ),
  (
    '55555555-0002-4555-8555-555555555555',
    '11111111-1111-4111-8111-111111111111',
    '33333333-0002-4333-8333-333333333333',
    'buying_objection',
    'Quer entender payback antes de falar de proposta.',
    'demo:fact:bruno:payback',
    0.95,
    '44444444-0002-4444-8444-444444444444'
  )
on conflict (id) do update set
  fact_type = excluded.fact_type,
  content = excluded.content,
  idempotency_key = excluded.idempotency_key,
  confidence = excluded.confidence,
  learned_from_call = excluded.learned_from_call;

insert into action_items (
  id,
  org_id,
  customer_id,
  created_in_call,
  task_type,
  description,
  due_date,
  status,
  priority,
  assigned_to,
  idempotency_key
)
values
  (
    '66666666-0001-4666-8666-666666666666',
    '11111111-1111-4111-8111-111111111111',
    '33333333-0001-4333-8333-333333333333',
    '44444444-0001-4444-8444-444444444444',
    'follow_up',
    'Enviar simulacao solar para Ana Ribeiro.',
    timezone('utc'::text, now()) + interval '1 day',
    'pending',
    'high',
    'Rafael Operador',
    'demo:task:ana:simulation'
  ),
  (
    '66666666-0002-4666-8666-666666666666',
    '11111111-1111-4111-8111-111111111111',
    '33333333-0002-4333-8333-333333333333',
    '44444444-0002-4444-8444-444444444444',
    'handoff',
    'Retornar para Bruno com cenario de payback.',
    timezone('utc'::text, now()) + interval '2 days',
    'pending',
    'medium',
    'Marina Demo',
    'demo:task:bruno:payback'
  )
on conflict (id) do update set
  task_type = excluded.task_type,
  description = excluded.description,
  due_date = excluded.due_date,
  status = excluded.status,
  priority = excluded.priority,
  assigned_to = excluded.assigned_to,
  idempotency_key = excluded.idempotency_key;

insert into call_scripts (
  id,
  org_id,
  name,
  call_type,
  industry,
  greeting,
  qualification_questions,
  objection_handlers,
  call_goals,
  closing_statements,
  active
)
values (
  '77777777-0001-4777-8777-777777777777',
  '11111111-1111-4111-8111-111111111111',
  'solar_qualification',
  'outbound',
  'energia_solar',
  'Ola, eu sou a Lia da Aurora Energia Solar. Posso te fazer duas perguntas rapidas?',
  '["Qual sua media de conta de energia?", "O imovel e proprio?", "Voce prefere proposta por WhatsApp ou email?"]'::jsonb,
  '{"preco": "Explique economia mensal e financiamento.", "tempo": "Ofereca envio de simulacao resumida.", "humano": "Acione handoff para especialista."}'::jsonb,
  '["confirmar interesse", "qualificar perfil", "registrar proximo passo", "acionar handoff quando necessario"]'::jsonb,
  'Vou registrar essas informacoes e deixar o proximo passo combinado.',
  true
)
on conflict (id) do update set
  name = excluded.name,
  call_type = excluded.call_type,
  industry = excluded.industry,
  greeting = excluded.greeting,
  qualification_questions = excluded.qualification_questions,
  objection_handlers = excluded.objection_handlers,
  call_goals = excluded.call_goals,
  closing_statements = excluded.closing_statements,
  active = excluded.active;

insert into knowledge_base (
  id,
  org_id,
  agent_id,
  category,
  title,
  content,
  keywords,
  source_document
)
values
  (
    '88888888-0001-4888-8888-888888888888',
    '11111111-1111-4111-8111-111111111111',
    '22222222-2222-4222-8222-222222222222',
    'objection',
    'Payback e financiamento',
    'Quando o cliente perguntar sobre payback, explique que a simulacao considera conta media, area disponivel e modalidade de financiamento. Se pedir valores finais, acione handoff humano.',
    'payback,financiamento,retorno,solar',
    'demo_smoketest_seed'
  ),
  (
    '88888888-0002-4888-8888-888888888888',
    '11111111-1111-4111-8111-111111111111',
    '22222222-2222-4222-8222-222222222222',
    'policy',
    'Handoff para especialista',
    'Acione handoff quando o cliente pedir humano, proposta comercial final, negociacao de financiamento, desconto ou falar em cancelamento.',
    'handoff,humano,especialista,proposta',
    'demo_smoketest_seed'
  )
on conflict (id) do update set
  category = excluded.category,
  title = excluded.title,
  content = excluded.content,
  keywords = excluded.keywords,
  source_document = excluded.source_document,
  updated_at = timezone('utc'::text, now());

insert into org_calendar_connections (
  id,
  org_id,
  attendee_name,
  attendee_email,
  calendar_id,
  is_default,
  calendar_type,
  working_hours
)
values (
  '99999999-0001-4999-8999-999999999999',
  '11111111-1111-4111-8111-111111111111',
  'Rafael Operador',
  'rafael.operador@aurora-demo.local',
  null,
  true,
  'worker',
  '{"monday":{"start":"09:00","end":"18:00"},"tuesday":{"start":"09:00","end":"18:00"},"wednesday":{"start":"09:00","end":"18:00"},"thursday":{"start":"09:00","end":"18:00"},"friday":{"start":"09:00","end":"18:00"}}'::jsonb
)
on conflict (org_id, attendee_email) do update set
  attendee_name = excluded.attendee_name,
  calendar_id = excluded.calendar_id,
  is_default = excluded.is_default,
  calendar_type = excluded.calendar_type,
  working_hours = excluded.working_hours;

commit;
