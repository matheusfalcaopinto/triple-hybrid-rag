# Modo Fast da OpenAI no runtime de voz

O runtime Pipecat usado por `scripts/run_local.py` aceita `LLM_SERVICE_TIER` no
`.env`. A mesma opção vale para `scripts/pipecat_chat.py` e `scripts/call_text_suite.py`.
Esta integração não altera o motor separado Hermes/OpenCall.

## Configuração

Mantenha a chave existente e configure:

```dotenv
LLM_MODEL=gpt-6-luna
LLM_BASE_URL=https://api.openai.com/v1
LLM_THINKING_ENABLED=false
LLM_MAX_OUTPUT_TOKENS=4096
LLM_SERVICE_TIER=fast
```

Não use `gpt-6-luna-fast` como modelo: a API rejeitou esse identificador no teste
de acesso de 28/09/2026. O modo Fast funcionou com `gpt-6-luna` e
`service_tier="fast"`; veja o [registro sanitizado](../reports/openai-gpt-6-luna-fast-access-2026-09-28.json).

| Valor | Efeito |
|---|---|
| `auto` ou variável ausente | Omite o parâmetro, preservando a configuração do projeto/provedor. Não garante processamento Standard se o projeto estiver configurado para Fast. |
| `default` | Envia `service_tier="default"`, solicitando processamento Standard. |
| `fast` | Envia `service_tier="fast"`, solicitando processamento Fast. |

`default` e `fast` exigem o endpoint direto `https://api.openai.com/v1` nesta
integração. Um endpoint diferente gera erro explícito na montagem das opções;
`auto` mantém a compatibilidade com outros provedores. Valores inválidos são
rejeitados pela configuração. Não há troca automática de modelo ou tier em caso de erro.

Após editar o arquivo, reinicie o runtime quando não houver ligação ativa:
as configurações são carregadas na inicialização. Se usar `--demo-env`, altere
o arquivo selecionado por essa opção. `setup_ngrok` e `make_call` não precisam
de alterações para selecionar o tier.

## Caminho da configuração

`LLM_SERVICE_TIER` → `Settings.llm_service_tier` → `completion_options()` →
`_build_llm_settings().extra` → parâmetro de topo no JSON de Chat Completions.

O Pipecat mantém streaming, ferramentas, o limite de tokens e
`reasoning_effort="none"`. Todas as requisições do serviço, inclusive a continuação
após ferramentas, recebem a mesma configuração. O harness textual usa o mesmo
helper, e os snapshots das suítes registram o tier solicitado.

Ao montar a pipeline, o log `LLM configured` inclui
`service_tier_requested=fast`. Esse log comprova a opção solicitada; o campo
`service_tier` retornado pela OpenAI informa o processamento efetivamente usado.
A integração não adiciona captura desse campo de resposta à telemetria de chamadas.

## Custo, expectativa e verificação

Segundo a [tabela oficial](https://developers.openai.com/api/docs/pricing), o
GPT-6 Luna em Fast custa 2× o preço por token de Standard. O
[guia oficial](https://developers.openai.com/api/docs/guides/fast-mode) descreve
que algumas requisições podem ser processadas como `default` sob certas condições
de carga. Solicitar Fast não garante uma redução fixa de latência.

Fast atua no processamento LLM. Ele não reduz diretamente o tempo de VAD,
fechamento de turno, STT, ferramentas externas, TTS ou transporte telefônico.
O teste de acesso anterior confirma disponibilidade, não um ganho medido em chamadas.

Para comparar, faça chamadas com `default` e depois `fast`, mantendo prompt,
modelo, voz, perfil de latência e frases iguais. Observe tempo até começar a
resposta, funcionamento de ferramentas, continuação após ferramentas e interrupções.
Use o [guia manual de latência](LATENCY_MANUAL_TEST_GUIDE.md) para os cenários.
Para voltar explicitamente ao processamento Standard, use `LLM_SERVICE_TIER=default`
e reinicie. Remover a variável volta à configuração do projeto/provedor.

A implementação não modifica o `.env` local, não reinicia processos e não realiza
ligações. Os testes automatizados usam transporte HTTP simulado e verificam o JSON
efetivo do SDK, incluindo streaming com ferramentas, sem consumir a API.
