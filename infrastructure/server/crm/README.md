# Supabase CRM no Ubuntu Desktop

Esta stack usa o Ubuntu Desktop `192.168.20.125` para separar o armazenamento do
CRM do produto no Ubuntu Server `192.168.20.124`. Ela reconstrói uma instalação
Supabase com banco novo. Não restaura organizações, clientes, arquivos ou sessões
do Supabase antigo, cujos volumes não estavam disponíveis na origem.

O diretório `vendor/` contém os arquivos oficiais de Supabase
[`self-hosted/v0.8.2`](https://github.com/supabase/supabase/tree/564eab8ad7840b13324f68b1bfac074ef8d51c21/docker),
commit `564eab8ad7840b13324f68b1bfac074ef8d51c21`. Os SHA256 estão em
[`upstream-lock.json`](upstream-lock.json). `crm.py` confere todos antes de operar.
Os arquivos upstream não foram alterados; ajustes ficam nos overrides.

A composição inclui PostgreSQL 17, Auth, PostgREST, Realtime, Storage, imgproxy,
Studio, Edge Functions, Supavisor e gateway Envoy. Analytics/Vector são opcionais
no upstream e não são iniciados por este comando. O arquivo oficial adicional
`vendor/docker-compose.logs.yml` foi preservado para uma configuração futura de
retenção e coleta. Não confunda o serviço de logs Vector com o RAG removido do
produto.

O [dimensionamento oficial](https://supabase.com/docs/guides/self-hosting/docker#system-requirements)
indica pelo menos 40 GB SSD e recomenda 80 GB ou mais para Supabase completo.
A VM Desktop tem aproximadamente 63 GB de disco, mas é preciso considerar Evolution,
backups, imagens e crescimento dos bancos; verifique espaço antes e após pulls.
O root de 30 GB da VM Server não comporta esse mínimo.

## Implantação

Copie o diretório completo do repositório para manter disponíveis
`database/schema.sql` e as migrations. No Desktop, execute como usuário com
acesso ao Docker. O arquivo real fica fora do Git e recebe modo `600`.

```bash
cd /srv/voice-agent/repos/voice-agent-v5
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env prepare
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env config
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env pull
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env up
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env bootstrap-schema
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env export-ca
python3 infrastructure/server/crm/crm.py --env-file /srv/voice-agent/secrets/crm.env status
```

`prepare` não sobrescreve configurações existentes nem reutiliza as chaves de
exemplo do upstream. Gera senha do PostgreSQL, JWTs HS256 de `anon` e
`service_role`, senha do Studio e chaves de criptografia novas. Este release
oficial ainda suporta as chaves HS256 utilizadas pelo adapter do produto.
As chaves expiram dez anos após a geração; registre sua rotação operacional.
Não use `config` sem `--quiet`, nem imprima o ambiente: conteria credenciais.

`bootstrap-schema` executa, em uma transação com lock:

1. Verificação do usuário/banco `postgres`, schema `auth.users` e ausência das
   onze tabelas CRM de aplicação. Recusa um banco já inicializado.
2. `database/schema.sql` integral, preservando RLS e funções existentes.
3. As migrations existentes de 2026-01-07, 2026-08-24 e 2026-09-07, nessa ordem.
4. Grants do `service_role`, registro dos hashes em
   `voice_agent_ops.schema_migrations` e reload do cache PostgREST.

Não rode esse bootstrap em um CRM restaurado: uma migração incremental exige
inventário e backup próprios. O comando não possui opção para apagar tabelas ou
volumes. Os bancos de controle/engine não pertencem a esta composição.

## HTTPS e conexão com o produto

Somente `192.168.20.125:8443` é publicado. PostgreSQL, pooler, Studio e gateway
permanecem na rede da stack. O gateway protege o Studio com a senha própria em
`DASHBOARD_PASSWORD`; as APIs usam as chaves Supabase. Não há socket Docker
montado na configuração principal.

O [Caddy emite uma CA interna](https://caddyserver.com/docs/automatic-https#local-https)
e um certificado para `crm.internal`. `export-ca` extrai apenas o certificado
público da CA e o concatena ao bundle de CAs públicas do Ubuntu. Os arquivos
gerados ficam em `/srv/voice-agent/secrets/crm-tls/`; a chave privada continua no
volume `voice-agent-crm_crm_caddy_data`. Faça backup desse volume sem expor a chave.

Copie `crm-ca-bundle.pem` para `/srv/voice-agent/secrets/` no Server e
mantenha modo `644` no arquivo para leitura pelo usuário não-root do backend.
O diretório privado no host pode continuar `700`. Acrescente a `compose.env` do
Server:

```dotenv
CRM_HOST_IP=192.168.20.125
CRM_CA_BUNDLE_FILE=/srv/voice-agent/secrets/crm-ca-bundle.pem
```

Copie o valor de `SERVICE_ROLE_KEY` de `crm.env` para
`SUPABASE_SERVICE_ROLE_KEY` em `backend.env`, sem mostrá-lo no terminal e sem
colocá-lo no frontend. Use o override ao operar a stack do produto:

```bash
cd /srv/voice-agent/repos/voice-agent-v5/infrastructure/server
bash manage.sh config --quiet
bash manage.sh up -d --wait
```

O override configura em API e worker `SUPABASE_URL=https://crm.internal:8443`,
`extra_hosts` para `.125` e `SSL_CERT_FILE` apontando ao bundle. HTTPX usa esse
arquivo, preservando verificação de certificado e de hostname. O validator do
adapter aceita esse hostname HTTPS; não foi modificado para aceitar IP privado
literal ou desabilitar TLS. Não configure proxy HTTP para esse hostname interno.

Para abrir Studio num navegador, resolva `crm.internal` para `192.168.20.125`
no DNS local ou hosts do cliente e importe `crm-root-ca.crt` na sua confiança.
Isso não cria um domínio público para Twilio/Meta. O CRM interno não precisa
receber callbacks de telefonia.

## Dados, ativação e evidências

Antes de liberar ferramentas de escrita, recrie ou importe as organizações CRM
com os UUIDs de `establishment_crm_bindings.external_account_id` no banco do
produto. A organização do seed sintético é
`11111111-1111-4111-8111-111111111111`. Sem a organização correspondente, os
inserts em `customers` falham por integridade referencial. Não existe sincronismo
automático entre `leads` do produto e `customers` do Supabase.

Habilite no backend `CRM_TOOLS_READ_ENABLED`/`CRM_TOOLS_WRITE_ENABLED` e a
allowlist de ferramentas compatível no agente/engine somente com esse vínculo
preparado. Teste a leitura e uma escrita sintética identificada pelo adapter
real, através do gateway, incluindo repetição idempotente e isolamento de org.
Os testes devem registrar status/IDs, sem imprimir tokens ou dados pessoais.

Auth está instalado, mas login de usuários do produto continua no control plane.
Signup Supabase por email/telefone fica desabilitado enquanto não houver SMTP,
SMS ou OAuth configurados. Isso evita apresentar os placeholders do upstream
como integrações reais. Studio não recebe chave de OpenAI do produto.

Registre `status`, revisões/hashes SQL, leitura autenticada via TLS a partir de
API e worker, rejeição de chave inválida, persistência após reinício e uso de
disco. Somente criar estes arquivos não comprova implantação ou funcionamento.
Use `stop` para parar preservando volumes; nunca `down -v` em operação normal.
Backups devem cobrir PostgreSQL `postgres` e `_supabase`, roles, storage,
`db-config`, certificados Caddy e `crm.env`, com acesso restrito.
