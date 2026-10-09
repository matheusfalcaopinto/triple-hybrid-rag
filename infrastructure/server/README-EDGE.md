# HTTPS e TURN na LAN

Esta composição independente acrescenta HTTPS ao produto em
`https://192.168.20.124` e TURN em `192.168.20.124:3478`. Não modifica os bancos
nem a composição principal. A rede `voice-agent-server_control-plane-edge`
deve existir e conter o frontend em `172.30.20.10`; o Caddy usa `172.30.20.11`.

O [Caddy 2.10.2](https://caddyserver.com/docs/automatic-https#local-https) usa uma
CA interna persistente, com certificado incluindo o IP da VM. O navegador que
usar microfone precisa confiar nessa CA. Apenas abrir a página ignorando um
erro de certificado não valida um contexto seguro para mídia.
`default_sni` seleciona esse certificado também para clientes que omitem SNI
ao conectar diretamente pelo IP, como curl.

O [Coturn 4.17.2](https://github.com/coturn/coturn/blob/4.17.2/docker/coturn/README.md)
usa rede host, com listener e relay vinculados exclusivamente ao IP LAN da VM.
O intervalo de relay UDP é `49160–49200`; clientes TURN podem conectar por UDP
ou TCP em `3478`. TLS/DTLS de TURN e relays TCP RFC6062 não estão configurados.
Mídia WebRTC continua protegida pelo DTLS/SRTP da sessão. Não há `external-ip`
público inventado nem redirecionamento NAT implícito.

## Arquivos privados e ativação

Copie `edge.env.example` para `/srv/voice-agent/secrets/edge.env` com modo `600`.
Gere `TURN_SHARED_SECRET` próprio, aleatório, de pelo menos 32 bytes. Não use
senha SSH nem segredo JWT do produto. O mesmo valor precisa estar no ambiente
do Coturn e nos arquivos privados `backend.env` e `engine.env`.

Copie também para backend e engine:

```dotenv
TURN_URLS=turn:192.168.20.124:3478?transport=udp,turn:192.168.20.124:3478?transport=tcp
TURN_CREDENTIAL_TTL_SECONDS=300
```

No engine, configure `TURN_USERNAME_SCOPE=voice-agent-lan` e, quando a alocação
estiver validada, `WEBRTC_SERVER_ICE_REQUIRED=true`. As credenciais entregues
aos clientes são temporárias; o segredo de assinatura permanece nos serviços.
Coturn recebe o segredo pelo ambiente e argumento de processo dentro do
container, conforme o padrão existente da stack staging. Usuários com acesso
administrativo a Docker podem lê-lo. Não imprima `docker compose config` ou
`docker inspect` completos em relatórios.

Acrescente `https://192.168.20.124` a `CORS_ORIGINS` no backend, mantendo a origem
HTTP enquanto ela for usada. Configure
`CONTROL_PLANE_PUBLIC_BASE_URL=https://192.168.20.124`. Essa URL pertence ao
produto; o `PUBLIC_BASE_URL` público do engine para callbacks Twilio/Meta continua
sendo uma configuração separada.

Ative o override Nginx no produto ao lado dos overrides CRM já utilizados:

```bash
cd /srv/voice-agent/repos/voice-agent-v5/infrastructure/server
bash manage.sh config --quiet
bash manage.sh up -d --wait
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml config --quiet
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml pull
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml up -d --wait
```

`EdgeNginx.conf` mantém rotas, SSE e WebSocket do frontend. Confia no IP de Caddy
`172.30.20.11` para obter IP real e protocolo HTTPS; encaminha ao backend uma
cadeia de IP normalizada. Assim, `FORWARDED_ALLOW_IPS` do backend continua
confiando somente no Nginx `172.30.20.10`. Sem esse ajuste, o Nginx original
sobrescreveria HTTPS por HTTP e os clientes apareceriam com o IP do Caddy.
Se mudar o IP de Caddy, ajuste `EDGE_PROXY_IP` e as duas referências no arquivo
Nginx juntos. Não use `FORWARDED_ALLOW_IPS=*`.

O endpoint HTTP antigo na porta 80 permanece acessível; esta stack não toma essa
porta nem configura redirecionamento. Pode-se removê-lo posteriormente, depois
de validar os clientes HTTPS.

## Confiança no certificado

Depois de o Caddy iniciar, exporte somente a CA pública:

```bash
mkdir -p /srv/voice-agent/secrets/edge-tls
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml exec -T edge cat /data/caddy/pki/authorities/local/root.crt > /srv/voice-agent/secrets/edge-tls/root.crt
```

Copie esse certificado para o computador que abre o navegador. No Ubuntu Desktop
`.125`, instale-o na confiança do sistema e reinicie o navegador:

```bash
sudo install -m 0644 /caminho/recebido/root.crt /usr/local/share/ca-certificates/voice-agent-edge.crt
sudo update-ca-certificates
```

No Firefox snap, configure a política oficial
[`Certificates.Install`](https://support.mozilla.org/pt-BR/kb/configurar-autoridades-certificadoras-firefox)
em `/etc/firefox/policies/policies.json`, acrescentando os caminhos dos
certificados sem sobrescrever as políticas existentes. A interface
`firefox:etc-firefox` deve estar conectada. Mantenha cópias públicas das CAs em
`/etc/firefox/certificates/`, que é legível pelo confinamento do snap:

```json
{
  "policies": {
    "Certificates": {
      "Install": [
        "/etc/firefox/certificates/voice-agent-edge.crt",
        "/etc/firefox/certificates/voice-agent-crm.crt"
      ]
    }
  }
}
```

A política é carregada no próximo início do Firefox; não feche a sessão do
usuário automaticamente. Depois, confirme em `about:policies` e teste a origem
HTTPS no navegador. Confirme emissor e fingerprint antes de confiar na CA.
Não copie `/data/caddy/.../root.key`, nem distribua a chave privada.
A CA do produto é diferente da CA do CRM em `.125`.
Faça backup restrito dos volumes `voice-agent-edge_edge_caddy_data` e
`voice-agent-edge_edge_caddy_config` para preservar confiança após recuperação.

## Verificação e limites

Antes de iniciar, confirme que o IP LAN pertence à VM e que `443/tcp`,
`3478/tcp`, `3478/udp` e `49160–49200/udp` estão livres. Se houver firewall,
libere essas portas somente para a LAN e para as redes Docker usadas pelo
engine. Não publique o backend diretamente para contornar o proxy.

Registre estas verificações após o deploy:

1. HTTPS validado usando a CA exportada, login/recarga e API pelo mesmo domínio.
2. IP do cliente e protocolo HTTPS observados pelo backend atrás de Caddy/Nginx.
3. Navegador confiando no certificado, `window.isSecureContext === true` e
   solicitação de microfone disponível. Permissão e dispositivo precisam da
   interação/ambiente real do usuário.
4. STUN acessível e uma alocação TURN autenticada por UDP e TCP com credenciais
   temporárias. Um teste STUN isolado não comprova autenticação ou relay.
5. Sessão WebRTC com candidato `relay` selecionado e áudio nas duas direções,
   além da chamada direta quando disponível. Use somente uma sessão de teste
   autorizada; não dispare campanhas para verificar infraestrutura.
6. Reinício dos serviços preservando a CA e disponibilidade das rotas.

A existência da composição e `config --quiet` não comprovam mídia funcional.
Esta implantação atende a LAN. Para clientes externos será necessário um
endereço público real, NAT/firewall apropriados e validação do caminho de mídia.
Um túnel HTTP de callbacks não encaminha automaticamente as portas UDP de TURN.

Para consulta e parada sem apagar certificados:

```bash
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml ps
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml logs --tail 100
docker compose --env-file /srv/voice-agent/secrets/edge.env -f edge.compose.yml stop
```
