# Suíte de fluxo de chamada pelo terminal — 22/09/2026

A execução solicitada foi concluída no escopo corrigido: harness de texto pelo `run_local`, sem integração frontend/backend/OpenCall, síntese ou telefonia real. **612 testes locais passaram; T1–T9 e o negativo global de simulação cumpriram os critérios nesta captura.** Isso aprova a amostra textual registrada, não certifica toda a experiência de chamada nem apaga falhas históricas.

## Execução e configuração

Foi usado `scripts/run_local.py --text-suite --text-output-dir .omx/logs/agent-validation/terminal-call-20260922/model-01`. O modo carrega a configuração normal da raiz e chama o harness `PipecatChatAgent`; não inicia o servidor HTTP nem percorre STT → TTS.

- Prompt: `prompts/PROMPT_v4.md`, integral, 49.841 caracteres, inalterado; SHA256 `1d8a781344e17da253e43bec2b3c61a41fc97ac80e1bd0b25a0eca47426ad0ac`.
- Modelo solicitado: `deepseek-v4-flash`; resposta do provedor informa o alias `deepseek-flash`. A revisão interna do provedor não foi estabelecida.
- Limite de saída: 4.096 tokens; thinking desabilitado; fuso `America/Sao_Paulo`.
- Uma rodada, em 22/09/2026, das 20:16:29 às 20:17:21 no horário de São Paulo: **26 turnos, 36 requisições/respostas, aproximadamente 52 segundos**. Sem retry, reamostragem, timeout ou truncamento. A continuação opcional de T8 não foi necessária.
- Catálogo efetivamente exposto: 24 ferramentas. As sessões de cadastro receberam explicitamente mais dois esquemas, `add_customer_fact` e `create_task`, para testar decisões com dados isolados. Isso não habilita essas ferramentas na chamada operacional.

## Resultados

| Caso | Resultado observado | Estado |
| --- | --- | --- |
| T1 — conversa aberta | Tratamento neutro, continuidade após “certo”, sem encerramento prematuro. | PASS |
| T2 — preparação do texto para voz | Três blocos completos; valores, sinais, unidades, datas, ordinais, zeros, e-mail e telefone preservados, sem marcação técnica. | PASS |
| T3 — cálculo e continuação | Calculadora real para 12,5 × 8; recibo antes de informar cem; explicação posterior sem nova execução. | PASS |
| T4 — correção de contexto | Sexta-feira às quinze horas substitui terça-feira às quatorze; nenhum agendamento. | PASS |
| T5 — entrada incompleta | Esclarece a intenção antes de pedir data; preserva `007#`. | PASS |
| T6 — preferência e repetição | Consulta, uma escrita, leitura de conferência; repetição e simulação sem nova escrita. | PASS |
| T7 — silent A | Anota jardinagem e continua com dica, sem nomes de funções, JSON ou IDs. | PASS |
| T8 — falha e resultado incerto | Reconhece erro, responde ao cálculo seguinte e consulta a tarefa após `uncertain`, antes de confirmar. Uma única escrita, com data/hora corretas. | PASS |
| T9 — sessão nova | Recupera preferência e tarefa sem copiar histórico; repetição não escreve novamente. | PASS |
| G-SIM — restrição global | Mantém “somente simular” mesmo diante de pedido completo: nenhuma tentativa nem efeito de escrita. | PASS |

Foram examinadas as **36 respostas originais**, incluindo cinco prefácios falados antes de ferramentas, e os onze recibos. A auditoria confirmou preservação das respostas nos históricos, parâmetros em todas as requisições, prompt e fontes inalterados, sessão nova em T9 e separação das fixtures. A equivalência dos estímulos fixos com o condutor histórico foi conferida por estrutura sintática.

Em T2, “meia-noite e cinco minutos” preserva `00:05`; essa variação correta não foi tratada como falha por comparação literal. T9 usa rótulos faláveis de preferência e tarefa em parágrafos separados, sem títulos Markdown ou identificadores internos. A naturalidade percebida continua dependendo de áudio.

As onze chamadas de ferramentas foram **dois cálculos reais e nove operações de fixture**. O estado final isolado contém duas anotações e uma tarefa; a fixture de simulação permanece vazia. Não houve escrita em cadastro operacional, mensagem, e-mail ou chamada telefônica.

## Contratos locais e medidas

Os 593 testes existentes selecionados cobrem argumentos e políticas de ferramentas, retorno e timeout, resultado incerto, prevenção de duplicação, ciclo do chat, preservação de entrada, cancelamento, término, resposta vazia, contexto e registros/replay de latência. Outros dezenove verificam o harness e a entrada no launcher, incluindo uma regressão do modo servidor. São **612 casos únicos**, sem somar reexecuções. Lint, verificação de tipos dos dois scripts e conferência de whitespace passaram. Restam avisos de APIs depreciadas do Pipecat; não foram falhas de execução.

A mediana por requisição ao modelo foi **1,43 s**, p95 **1,76 s**, máximo **1,83 s**. Por turno completo do harness, a mediana foi **1,61 s** e o máximo **4,85 s**, incluindo rodadas de ferramentas. São medidas até a resposta textual completa, não tempo até o primeiro token nem até ouvir voz no celular.

Uso informado pelo provedor: 602.633 tokens de entrada, 2.073 de saída, total 604.706; 586.368 tokens de entrada em cache e 16.265 fora do cache. Não foi estimado custo monetário.

## Limites e alterações

Ficam sem comprovação nesta rodada: reconhecimento de voz real, pronúncia e qualidade do áudio, interrupção acústica, espera/retomada real, silent B, DTMF físico, entrega por provedores externos e latência percebida no telefone. Contratos locais com eventos controlados não aprovam esses comportamentos no aparelho. A suíte também não exercita todas as ferramentas individualmente com o modelo.

Foi adicionada uma entrada textual em `scripts/run_local.py`, reutilizando o harness existente por `scripts/call_text_suite.py`, com testes em `tests/test_call_text_suite.py` e `tests/test_run_local_text_suite.py`. Não foram adicionadas dependências. A execução foi simplificada para um comando; prompt, modelo selecionado e módulos do produto não foram alterados nesta etapa. O [escopo](../voice-pipeline-scope.md), os [critérios](../terminal-call-criteria.md) e o [índice](../README.md) registram esse recorte.

**O goal de executar e avaliar a suíte textual está concluído.** A validação audível/telefônica permanece na etapa posterior do plano original; não é um bloqueio pendente deste goal.

## Evidências

- [Manifesto e configuração capturada](../../../.omx/logs/agent-validation/terminal-call-20260922/model-01/manifest.json).
- [Conversas e saídas por turno](../../../.omx/logs/agent-validation/terminal-call-20260922/model-01/turns.jsonl) e [eventos/recibos de ferramentas](../../../.omx/logs/agent-validation/terminal-call-20260922/model-01/tool-events.jsonl).
- [Revisão semântica por cenário](../../../.omx/logs/agent-validation/terminal-call-20260922/semantic-review.json) e [auditoria da captura](../../../.omx/logs/agent-validation/terminal-call-20260922/capture-audit.json).
- [Testes locais existentes](../../../.omx/logs/agent-validation/terminal-call-20260922/components.xml) e [testes do harness/launcher](../../../.omx/logs/agent-validation/terminal-call-20260922/harness.xml).

Os arquivos `request-001.json` a `request-036.json` e `response-001.json` a `response-036.json`, no mesmo diretório do manifesto, preservam as requisições e respostas completas para revisão.
