# Visualizador de latência das respostas

O runtime Pipecat usado por `scripts/run_local.py` acompanha a resposta desde o
fim de fala detectado até o primeiro bloco PCM com amostras não zeradas entregue à
saída local. O painel usa os eventos reais da chamada e apresenta barras por
etapa, além de informações sobre a resposta e seu encerramento.

## Ativar no terminal

O visualizador é habilitado por padrão. Para tornar a configuração explícita,
adicione ao `.env` da raiz:

```dotenv
ENABLE_LATENCY_VIZ=true
LOG_LEVEL=INFO
LOG_FORMAT=text
CALL_EVENTS_DIR=logs/calls
PIPECAT_ENABLE_METRICS=true
PIPECAT_ENABLE_USAGE_METRICS=true
LATENCY_METRICS_JSONL=logs/pipecat_latency.jsonl
```

Inicie o runtime com o mesmo comando, ambiente e prompt usados na chamada. Por
exemplo, quando a configuração de Twilio manual já estiver pronta:

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --port 5050 --prompt PROMPT_v3.md
```

Os argumentos `--latency-viz` e `--no-latency-viz` permitem ligar ou desligar o
painel somente naquele processo, sem editar o `.env`:

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --latency-viz
.venv/bin/python scripts/run_local.py --manual-twilio --no-latency-viz
```

A mudança da configuração só passa a valer em um novo processo. Encerre as
chamadas em andamento antes de reiniciar. O painel aparece em nível `INFO`;
`LOG_LEVEL=WARNING` o oculta. `LOG_FORMAT=json` preserva os registros, mas mostra
as quebras de linha do painel dentro da mensagem JSON. Use `text` para ler as
barras no terminal.

`ENABLE_LATENCY_VIZ=false` desliga a apresentação no console. Os eventos da
chamada e os relatórios estruturados continuam disponíveis para análise.

## Interpretar as medidas

As barras representam intervalos observados entre marcos da resposta. A latência
até o primeiro áudio é a diferença entre o instante inicial e o instante do
primeiro bloco PCM com amostras não zeradas enviado pela saída local. Ela **não é calculada
somando as durações independentes dos serviços**.

| Marco | O que informa |
| --- | --- |
| Fim de fala estimado | Instante do evento de fim de fala do VAD menos a margem `stop_secs`; é uma estimativa do detector. |
| Transcrição final | Quando a transcrição ficou disponível no pipeline. |
| Turno liberado | Quando a estratégia de turno liberou a resposta. Pode acontecer depois da transcrição. |
| Início do LLM e primeiro conteúdo | Espera até iniciar o modelo e receber seu primeiro conteúdo textual. |
| Pedido TTS observado | Quando o observador recebeu a notificação de solicitação ao TTS; o agendamento do callback também pode contribuir para o intervalo. |
| Primeiro áudio gerado | Quando o TTS entregou o primeiro bloco PCM com amostras não zeradas ao pipeline. |
| Primeiro áudio enviado | Quando a saída local encaminhou o primeiro bloco PCM com amostras não zeradas. É o limite final da medida local. |

Uma resposta pode atravessar várias execuções do LLM e ferramentas. As durações
dessas operações ajudam a explicar a espera, mas podem ocorrer em paralelo com
a geração e o envio de áudio. Por isso, não devem ser somadas ao total novamente.
O intervalo do TTS acompanha a primeira notificação do pedido até o fim de
geração observado daquele contexto, quando disponível. Ele também pode se
sobrepor ao LLM e à saída de áudio; inclui o limite de precisão do callback.
Se o registro termina antes de observar o resultado de uma operação, o painel
identifica o fim da observação. Isso não comprova que uma ferramenta externa foi
cancelada ou que concluiu seu processamento.

O início do som e a duração completa da fala são medidas diferentes: uma frase
pode começar rapidamente e continuar sendo sintetizada e enviada por vários
segundos. Interrupções e respostas encerradas sem áudio também precisam ser
interpretadas como resultados próprios, sem transformar ausência de áudio em
latência zero.

O painel é emitido no primeiro áudio e atualizado quando a resposta termina ou
é interrompida. A contagem de blocos enviados, a duração estimada de PCM e a maior
lacuna entre blocos ajudam a investigar falhas de continuidade. Essa lacuna
desconta a duração estimada do bloco anterior do intervalo entre envios. Ela não
é uma medida da pausa ouvida no telefone, porque os buffers posteriores não são
observados. Quando um turno já teve uma fala intermediária, o painel informa o
tempo do primeiro retorno e o da continuação.

Saudações, falas diretas e mensagens de inatividade podem começar sem uma nova
fala do usuário. Nesses casos, a origem da medida é o evento que solicita aquela
fala; não há latência de STT ou de decisão de turno a atribuir a ela. Campos que
não puderam ser observados permanecem ausentes.

O painel não mede o transporte posterior ao envio local, o buffer da operadora,
a rede até o telefone nem o instante em que o usuário ouviu o áudio. O evento
`BotStartedSpeakingFrame` também não comprova reprodução no aparelho. A expressão
“primeiro áudio enviado” deve ser entendida como uma fronteira local de medição.
PCM não zerado também pode conter ruído e não identifica com exatidão o início
perceptível de uma palavra. A medição usa o instante observado do bloco inteiro,
sem localizar a primeira amostra não zerada dentro dele. Todos esses instantes
usam o relógio monotônico local.

## Registros e reprodução offline

Os eventos e relatórios `response_latency` ficam em
`logs/calls/<call_sid>.jsonl`, ou no diretório definido em `CALL_EVENTS_DIR`.
O arquivo `logs/pipecat_latency.jsonl` contém as métricas do observador Pipecat e
seus limites de interpretação; ele não substitui a sequência de eventos da
chamada.

Para reconstruir o painel de uma chamada sem abrir conexões, carregar provedores
ou iniciar uma ligação:

```bash
.venv/bin/python scripts/replay_latency.py logs/calls/CAexemplo.jsonl
```

É possível combinar arquivos ou obter somente os relatórios em JSONL:

```bash
.venv/bin/python scripts/replay_latency.py logs/calls/*.jsonl
.venv/bin/python scripts/replay_latency.py --json logs/calls/CAexemplo.jsonl > /tmp/latency-report.jsonl
```

A reprodução dá preferência às fases de cada fala já gravadas em relatórios
`response_latency` válidos. Isso preserva duração, quantidade e lacunas de blocos:
os eventos de cada bloco de áudio são acompanhados em memória durante a chamada,
e suas estatísticas são persistidas no relatório, sem gravar uma linha por bloco.
Falas e fases sem relatório válido são reconstruídas a partir dos eventos de
origem. As fases salvas não são duplicadas, e uma fala com relatório final salvo
usa esse resultado. Todos os eventos de origem continuam sendo percorridos para
preservar a cronologia do turno.

Se o processo cair depois de uma resposta concluída ou depois de salvar apenas o
primeiro áudio, as falas pendentes aparecem como **FIM DO REGISTRO**. As estatísticas
de blocos que não chegaram a ser persistidas permanecem indisponíveis; o relatório
parcial do primeiro áudio não é convertido em duração total da resposta.

O utilitário faz duas passagens pelos arquivos para identificar relatórios e
emitir os resultados sem carregar todo o log em memória. Ele agrupa por chamada,
não altera os arquivos e não imprime transcrições, argumentos ou resultados de
ferramentas. Os relatórios salvos são validados e a saída `--json` contém somente
os campos conhecidos de latência, inclusive nas estruturas de áudio, etapas e
operações. Linhas e relatórios inválidos são ignorados com um resumo em `stderr`;
falhas de leitura retornam código de saída diferente de zero. Forneça os arquivos
de uma mesma chamada em ordem cronológica; prefira registros de chamadas já
encerradas para uma reprodução estável.

Logs antigos podem não conter `speech_id`, marcos de conclusão ou eventos de
ferramentas. A reprodução avisa quando a correlação do áudio é aproximada. Ela
não recupera medições que não foram registradas na época, nem permite comparar
esses casos como se tivessem a mesma cobertura dos novos registros.

## Escopo

A integração cobre o pipeline Pipecat deste repositório. O engine Hermes/OpenCall
é um processo separado e precisa de sua própria instrumentação. Os hooks antigos
do visualizador continuam disponíveis para compatibilidade, mas o novo painel do
runtime usa os eventos correlacionados da chamada.
