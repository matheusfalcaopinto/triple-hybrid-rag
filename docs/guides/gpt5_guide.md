# Guia do LLM no Runtime Local

Este documento descreve apenas o que o codigo local do voice-agent usa hoje no
caminho Pipecat. Ele nao e uma recomendacao externa de modelos, precos ou APIs.

## Variaveis canonicas

Use estes nomes em novos perfis:

```bash
LLM_API_KEY=...
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_MAX_OUTPUT_TOKENS=256
LLM_THINKING_ENABLED=false
```

`LLM_THINKING_ENABLED` e o controle comum de raciocinio, aceito na configuracao
independentemente do modelo selecionado. A traducao para a API depende do
provedor: hoje o pipeline implementa essa traducao para DeepSeek. Nos demais
provedores, registra um aviso de que o controle nao foi aplicado e conserva o
comportamento da API. O log `thinking_requested` indica a preferencia configurada,
nao uma confirmacao de raciocinio ativado ou desativado no provedor.

Para chamadas de voz com ferramentas, a configuracao de demo continua rejeitando
thinking habilitado em DeepSeek. O nome generico nao implica que toda API permita
desligar raciocinio: os valores suportados variam conforme o modelo, como explica
a [documentacao oficial da OpenAI](https://developers.openai.com/api/docs/guides/reasoning).

Os nomes antigos continuam como aliases de compatibilidade, mas nao devem ser
copiados para novos perfis:

```bash
# OPENAI_API_KEY=...
# OPENAI_BASE_URL=...
# OPENAI_MODEL=...
# OPENAI_MAX_OUTPUT_TOKENS=...
# LLM_DEEPSEEK_THINKING_ENABLED=false
# DEEPSEEK_THINKING_ENABLED=false
```

## O que o codigo faz

O runtime cria um `OpenAILLMService` do Pipecat em `src/voice_agent/bot.py` com:

- chave de API vinda de `LLM_API_KEY`;
- endpoint vinda de `LLM_BASE_URL`;
- modelo vindo de `LLM_MODEL`;
- limite de saida vindo de `LLM_MAX_OUTPUT_TOKENS`;
- chamadas de ferramenta registradas no mesmo servico LLM.

Para endpoints DeepSeek, `_build_llm_settings()` usa `max_tokens` e inclui
`extra_body={"thinking": {"type": "enabled"}}` ou `"disabled"`, conforme o valor
selecionado. Para os demais
modelos/endpoints, o mesmo helper usa `max_completion_tokens`.

## O que nao existe como controle atual

Estas variaveis apareciam em notas antigas, mas nao sao superficie de
configuracao ativa do runtime local:

```bash
# OPENAI_VERBOSITY=low
# OPENAI_REASONING_EFFORT=low
# OPENAI_USE_RESPONSES=true
```

Nao use essas chaves para tentar reduzir latencia ou trocar API. A estabilidade
da chamada deve ser validada pelos logs, eventos de chamada, transcricao e audio
gravado, nao por uma flag que o runtime nao le.

## Verificacao local

Para ver o que o perfil carregado selecionou, use o mesmo ambiente que iniciaria
a chamada:

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from pathlib import Path
from scripts.manual_call_config import load_project_env

load_project_env(Path.cwd())
from voice_agent.config import Settings
settings = Settings(_env_file=None)

print('LLM model:', settings.openai_model)
print('Max output tokens:', settings.openai_max_output_tokens)
print('LLM thinking solicitado:', settings.llm_thinking_enabled)
PY
```

Nos scripts manuais, o arquivo selecionado prevalece sobre variaveis herdadas do
processo, mesmo quando usam outro alias. Dentro da mesma fonte, o nome canonico
prevalece; um valor vazio explicito continua vazio. Quem instancia `Settings`
diretamente conserva a prioridade: argumentos Python, ambiente, arquivo e padroes.

Para o perfil isolado de chamada manual:

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --demo-env demo.env.local --check-config
```

Esse checker valida a configuracao offline. Ele nao confirma acesso ao provedor,
permissao do modelo, qualidade de resposta ou latencia em chamada real.
